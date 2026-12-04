import _pickle
import logging
import os
import time
import threading
import traceback
import torch
from multiprocessing.connection import Listener, Client

from transformers import (
    LogitsProcessorList, ClassifierFreeGuidanceLogitsProcessor,
    StoppingCriteria, StoppingCriteriaList, TemperatureLogitsWarper,
    TopKLogitsWarper, TopPLogitsWarper,
)
from transformers.generation.streamers import BaseStreamer

from ..event import EventType, ContextType
from .logit_processors import ConditionalTemperatureLogitsWarper, get_beat_type_tokens, \
    get_mania_type_tokens, get_scroll_speed_tokens, TimeshiftBias, LookbackBiasLogitsWarper, \
    MonotonicTimeShiftLogitsProcessor
from .cache_utils import get_cache
from .fim_stream import FIMStreamLogitsProcessor
from ..model import Mapperatorinator
from ..model.modeling_mapperatorinator import FIM_REFERENCE_AUDIO_TOKENS
from ..tokenizer import Tokenizer

# The default address used for IPC
SOCKET_PATH = r'\\.\pipe\Mapperatorinator'

MILISECONDS_PER_SECOND = 1000
MILISECONDS_PER_STEP = 10

RETRY_SIGNAL = "RETRY_SIGNAL"


class _TokenCallbackStreamer(BaseStreamer):
    """Forward generated token IDs while ignoring decoder prompts."""

    def __init__(self, callback, prompt_length: int):
        self.callback = callback
        self.prompt_length = int(prompt_length)
        self.logger = logging.getLogger(__name__)

    def put(self, value):
        token_ids = torch.as_tensor(value).detach().cpu()
        # GenerationMixin first sends the full decoder prefix. It may do so
        # again when Whisper retries a segment with a fallback temperature.
        if token_ids.ndim >= 2 and token_ids.shape[-1] == self.prompt_length:
            return
        for token_id in token_ids.reshape(-1).tolist():
            if self.callback is None:
                break
            try:
                self.callback(int(token_id))
            except Exception:
                self.logger.exception("Token observer failed; continuing generation without live updates")
                self.callback = None

    def end(self):
        # Whisper can call end once per fallback attempt. The outer FIM chunk
        # owns preview finalization, so this streamer intentionally stays open.
        return None


class _CancellationStoppingCriteria(StoppingCriteria):
    """Stop autoregressive generation after the current token when requested."""

    def __init__(self, cancellation_event):
        self.cancellation_event = cancellation_event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full(
            (input_ids.shape[0],), self.cancellation_event.is_set(),
            dtype=torch.bool, device=input_ids.device,
        )


def get_eos_token_id(tokenizer, lookback_time: float = 0, lookahead_time: float = 0, context_type: ContextType = None,
                     time_stop_start=None):
    if getattr(tokenizer, 'fim_protocol_version', 0) >= 6:
        return [tokenizer.end_hole_id]
    eos_token_id = [tokenizer.eos_id]
    if context_type is not None and context_type in tokenizer.context_eos:
        eos_token_id.append(tokenizer.context_eos[context_type])
    if lookback_time > 0:
        eos_token_id.extend(range(tokenizer.event_start[EventType.TIME_SHIFT], tokenizer.event_start[EventType.TIME_SHIFT] + int(lookback_time / MILISECONDS_PER_STEP)))
    if lookahead_time > 0:
        start = tokenizer.event_end[EventType.TIME_SHIFT] - int(lookahead_time / MILISECONDS_PER_STEP) if time_stop_start is None else time_stop_start
        eos_token_id.extend(range(start, tokenizer.event_end[EventType.TIME_SHIFT]))
    return eos_token_id


@torch.no_grad()
def model_generate(model, tokenizer, model_kwargs, generate_kwargs, token_callback=None,
                   cancellation_event=None, extra_logits_processors=None, head_pattern_processor=None,
                   policy_trace=None, first_onset=None):
    # To device
    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}
    model_kwargs = {k: v.to(model.dtype) if k != "inputs" and isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v for k, v in model_kwargs.items()}
    encoder_outputs = model_kwargs.get('encoder_outputs')
    if 'inputs' in model_kwargs:
        batch_size = model_kwargs['inputs'].shape[0]
    elif encoder_outputs is not None:
        encoder_states = (encoder_outputs.last_hidden_state if hasattr(encoder_outputs, 'last_hidden_state')
                          else encoder_outputs[0])
        batch_size = encoder_states.shape[0]
    else:
        batch_size = model_kwargs['decoder_input_ids'].shape[0]
    # print(f"[Model Generate] Batch size: {batch_size}, Model device: {model.device}")

    precision = generate_kwargs.pop('precision', 'fp32')
    cfg_scale = generate_kwargs.pop('cfg_scale', 1.0)
    timeshift_bias = generate_kwargs.pop('timeshift_bias', 0)
    types_first = generate_kwargs.pop('types_first', False)
    temperature = generate_kwargs.pop('temperature', 1.0)
    timing_temperature = generate_kwargs.pop('timing_temperature', temperature)
    mania_column_temperature = generate_kwargs.pop('mania_column_temperature', temperature)
    taiko_hit_temperature = generate_kwargs.pop('taiko_hit_temperature', temperature)
    lookback_time = generate_kwargs.pop('lookback_time', 0.0)
    lookahead_time = generate_kwargs.pop('lookahead_time', 0.0)
    context_type = generate_kwargs.pop('context_type', None)
    fim_duration = generate_kwargs.pop('fim_chunk_duration_ms', None)
    time_stop_start = generate_kwargs.pop('time_stop_start', None)
    fim_stream_hole = generate_kwargs.pop('fim_stream_hole', None)
    fim_stream_history_tokens = generate_kwargs.pop('fim_stream_history_tokens', ())
    fim_stream_contract_version = generate_kwargs.pop('fim_stream_contract_version', 1)
    if context_type is not None:
        context_type = ContextType(context_type)  # Convert to ContextType enum

    # Create the logits processors
    logits_processor_list = LogitsProcessorList()
    if cfg_scale > 1.0:
        logits_processor_list.append(ClassifierFreeGuidanceLogitsProcessor(cfg_scale))

    if fim_stream_hole is not None:
        if getattr(tokenizer, 'fim_protocol_version', 0) < 6:
            raise ValueError('Continuous hole streaming requires FIM protocol 6 or later')
        decoder_input_ids = model_kwargs.get('decoder_input_ids')
        if decoder_input_ids is None or batch_size != 1:
            raise ValueError('Continuous FIM streaming requires one decoder prompt')
        logits_processor_list.append(
            FIMStreamLogitsProcessor(
                tokenizer, tuple(fim_stream_hole), decoder_input_ids.shape[-1],
                initial_history_tokens=fim_stream_history_tokens,
                contract_version=fim_stream_contract_version,
            ),
        )
    else:
        logits_processor_list.append(MonotonicTimeShiftLogitsProcessor(tokenizer))
    if fim_duration is not None:
        from .logit_processors import FIMChunkLogitsProcessor
        logits_processor_list.append(FIMChunkLogitsProcessor(tokenizer, fim_duration))
    if extra_logits_processors:
        logits_processor_list.extend(extra_logits_processors)
    if first_onset is not None:
        if types_first or context_type != ContextType.MAP or batch_size != 1 or policy_trace is not None:
            raise ValueError("First-onset locking requires a single native time-first MAP sequence")
        stop = get_eos_token_id(tokenizer, lookback_time, lookahead_time, context_type, time_stop_start)
        logits_processor_list.append(first_onset.processor(tokenizer, stop, model_kwargs["decoder_input_ids"].shape[-1]))

    if timeshift_bias != 0:
        logits_processor_list.append(
            TimeshiftBias(
                timeshift_bias,
                tokenizer.event_start[EventType.TIME_SHIFT],
                tokenizer.event_end[EventType.TIME_SHIFT]
            )
        )
    if types_first:
        logits_processor_list.append(ConditionalTemperatureLogitsWarper(
            temperature,
            timing_temperature,
            mania_column_temperature,
            taiko_hit_temperature,
            types_first,
            get_beat_type_tokens(tokenizer),
            get_mania_type_tokens(tokenizer),
            get_scroll_speed_tokens(tokenizer),
        ))
    else:
        logits_processor_list.append(TemperatureLogitsWarper(temperature))
    if lookback_time > 0:
        logits_processor_list.append(LookbackBiasLogitsWarper(lookback_time, tokenizer, types_first, model.device))
    if head_pattern_processor is not None:
        if not generate_kwargs.get('do_sample') or generate_kwargs.get('num_beams', 1) != 1:
            raise ValueError('Head pattern requires the P5 single-sequence sampling path')
        top_k = generate_kwargs.get('top_k', model.generation_config.top_k)
        top_p = generate_kwargs.get('top_p', model.generation_config.top_p)
        if top_k:
            logits_processor_list.append(TopKLogitsWarper(top_k))
        if top_p is not None and top_p < 1:
            logits_processor_list.append(TopPLogitsWarper(top_p))
        logits_processor_list.append(head_pattern_processor)
        generate_kwargs.update(top_k=0, top_p=1.)

    # Prepare cache
    reference_audio = model_kwargs.get('reference_audio')
    encoder_extra_tokens = 0
    if reference_audio is not None:
        if reference_audio.ndim != 3:
            raise ValueError('reference_audio must have shape (batch, references, samples)')
        encoder_extra_tokens = reference_audio.shape[1] * FIM_REFERENCE_AUDIO_TOKENS
    native_states = model_kwargs.get('native_context_states')
    if native_states is not None:
        encoder_extra_tokens += native_states.shape[1]
    if encoder_outputs is not None:
        encoder_states = (encoder_outputs.last_hidden_state if hasattr(encoder_outputs, 'last_hidden_state')
                          else encoder_outputs[0])
        encoder_extra_tokens = max(
            encoder_extra_tokens,
            encoder_states.shape[1] - model.config.max_source_positions,
        )
    cache = get_cache(
        model, batch_size, generate_kwargs.get('num_beams', 1), cfg_scale,
        encoder_extra_tokens=encoder_extra_tokens,
    )

    if token_callback is not None:
        if batch_size != 1:
            raise ValueError("Token streaming currently requires batch_size=1")
        decoder_input_ids = model_kwargs.get('decoder_input_ids')
        if decoder_input_ids is None:
            raise ValueError("Token streaming requires decoder_input_ids to identify the prompt")
        generate_kwargs['streamer'] = _TokenCallbackStreamer(
            token_callback, decoder_input_ids.shape[-1],
        )

    if cancellation_event is not None:
        stopping_criteria = generate_kwargs.pop('stopping_criteria', None)
        if stopping_criteria is None:
            stopping_criteria = StoppingCriteriaList()
        elif not isinstance(stopping_criteria, StoppingCriteriaList):
            stopping_criteria = StoppingCriteriaList(list(stopping_criteria))
        stopping_criteria.append(_CancellationStoppingCriteria(cancellation_event))
        generate_kwargs['stopping_criteria'] = stopping_criteria

    if policy_trace is not None:
        if (cfg_scale != 1 or temperature != 1
                or (types_first and any(t != 1 for t in (timing_temperature,mania_column_temperature,
                                                         taiko_hit_temperature))) or head_pattern_processor is not None
                or extra_logits_processors or fim_stream_hole is not None
                or (lookback_time and types_first) or generate_kwargs.get("num_beams",1) != 1
                or not generate_kwargs.get("do_sample") or batch_size != 1):
            raise ValueError("Policy trace requires single-beam unit-temperature sampling with hard masks")
        generate_kwargs.update(return_dict_in_generate=True, output_scores=True)
    # Perform batched generation
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=precision == 'amp'):
        result = model.generate(
            **model_kwargs,
            **generate_kwargs,
            use_cache=True,
            past_key_values=cache,
            logits_processor=logits_processor_list,
            eos_token_id=get_eos_token_id(tokenizer, lookback_time=lookback_time, lookahead_time=lookahead_time, context_type=context_type,
                                         time_stop_start=time_stop_start),
        )
    if policy_trace is not None:
        policy_trace(model_kwargs, result.sequences, result.scores)
        result = result.sequences
    result = result.cpu()

    return result


@torch.no_grad()
def model_forward(model, model_kwargs, generate_kwargs):
    # To device
    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}
    model_kwargs = {k: v.to(model.dtype) if k != "inputs" and isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v for k, v in model_kwargs.items()}
    model_kwargs["frames"] = model_kwargs.pop('inputs', None)  # Rename for compatibility
    precision = generate_kwargs.pop('precision', 'fp32')
    cfg_scale = generate_kwargs.pop('cfg_scale', 1.0)

    # Prepare inputs for the model
    model_kwargs = model.prepare_inputs_for_generation(**model_kwargs)

    # Create the logits processors
    logits_processor_list = LogitsProcessorList()
    if cfg_scale > 1.0:
        logits_processor_list.append(ClassifierFreeGuidanceLogitsProcessor(cfg_scale))

    # Perform forward pass
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=precision == 'amp'):
        logits = model.forward(**model_kwargs).logits.to(torch.float32)

    logits = logits_processor_list(model_kwargs["decoder_input_ids"], logits).cpu()
    return logits


if os.name == "nt":
    import msvcrt

    def portable_lock(fp):
        fp.seek(0)
        msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)

    def portable_unlock(fp):
        fp.seek(0)
        msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def portable_lock(fp):
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)

    def portable_unlock(fp):
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


class Locker:
    def __enter__(self):
        self.fp = open("./lockfile.lck", 'w+')
        portable_lock(self.fp)

    def __exit__(self, _type, value, tb):
        portable_unlock(self.fp)
        self.fp.close()



class InferenceServer:
    def __init__(
            self,
            model,
            tokenizer,
            max_batch_size=8,
            batch_timeout=0.2,
            idle_timeout=20,
            socket_path=SOCKET_PATH
    ):
        """
        Initializes the inference server.
        :param model: The model to use for inference.
        :param tokenizer: The tokenizer to use for processing inputs.
        :param max_batch_size: Maximum batch size for processing requests.
        :param batch_timeout: Time in seconds to wait for more requests before processing a batch.
        :param idle_timeout: Time in seconds to wait before shutting down due to no clients.
        :param socket_path: The address used for IPC.
        """
        self.model: Mapperatorinator = model
        self.tokenizer: Tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout
        self.idle_timeout = idle_timeout
        self.socket_path = socket_path
        self.grouped_requests = {}  # holds pending requests
        self.lock = threading.Lock()
        self.shutdown_flag = threading.Event()
        self.listener = None
        self.connections = 0

    def start(self):
        # Remove stale socket
        try:
            os.unlink(self.socket_path)
        except (FileNotFoundError, OSError):
            pass

        # Start IPC listener
        self.listener = Listener(self.socket_path)
        threading.Thread(target=self._listener_thread, daemon=True).start()
        # Start batcher thread
        threading.Thread(target=self._batch_thread, daemon=True).start()
        # Start idle monitor
        threading.Thread(target=self._idle_monitor, daemon=True).start()

    def _listener_thread(self):
        while not self.shutdown_flag.is_set():
            try:
                conn = self.listener.accept()
                # Handle each client in its own thread
                threading.Thread(target=self._client_handler, args=(conn,), daemon=True).start()
            except (OSError, EOFError) as e:
                print(f"[Listener] Error in accept: {e}")
                time.sleep(1)  # Wait before retrying

    def _client_handler(self, conn):
        with self.lock:
            self.connections += 1
        try:
            with conn:
                while True:
                    try:
                        model_kwargs, generate_kwargs = conn.recv()
                    except _pickle.UnpicklingError:
                        print("UnpicklingError detected! Requesting a retry from the client.")
                        # Tell the client to try again
                        conn.send(RETRY_SIGNAL)
                        # Loop back to conn.recv() to wait for the resent data
                        continue
                    except (EOFError, OSError):
                        break

                    generate_kwargs_set = frozenset(generate_kwargs.items())

                    # Prepare a response event
                    response_event = threading.Event()
                    batch_size = model_kwargs['inputs'].shape[0]
                    record = {'model_kwargs': model_kwargs, 'total_work': batch_size, 'work_done': 0, 'conn': conn, 'event': response_event, 'result': None}

                    # Enqueue request
                    with self.lock:
                        if generate_kwargs_set in self.grouped_requests:
                            self.grouped_requests[generate_kwargs_set].append(record)
                        else:
                            self.grouped_requests[generate_kwargs_set] = [record]

                    # Wait until batch thread processes it
                    response_event.wait()

                    # Send back result
                    try:
                        conn.send(record['result'])
                    except BrokenPipeError:
                        # Client disconnected
                        break
        finally:  # Ensure we always close the connection
            with self.lock:
                self.connections -= 1

    def _batch_thread(self):
        while not self.shutdown_flag.is_set():
            time.sleep(self.batch_timeout)
            with self.lock:
                if not self.grouped_requests:
                    continue
                generate_kwargs_set: frozenset = list(self.grouped_requests.keys())[0]
                requests: list = self.grouped_requests[generate_kwargs_set]

                generate_kwargs: dict = dict(generate_kwargs_set)
                cfg_scale = generate_kwargs.get('cfg_scale', 1.0)
                num_beams = generate_kwargs.get('num_beams', 1)
                batch_multiplier = 2 * num_beams if cfg_scale > 1 else num_beams

                # Grab full or partial requests until BATCH_SIZE is reached or requests is empty
                batch_requests = []
                remaining_batch_size = self.max_batch_size // batch_multiplier
                while remaining_batch_size > 0 and len(requests) > 0:
                    request = requests.pop(0)
                    req_kwargs = request['model_kwargs']
                    req_total_work = request['total_work']
                    req_work_done = request['work_done']
                    req_remaining_work = req_total_work - req_work_done
                    work = min(req_remaining_work, remaining_batch_size)
                    batch_requests.append((self._cut_model_kwargs(req_kwargs, req_work_done, work), request, work))
                    remaining_batch_size -= work
                    if req_remaining_work > work:
                        # If there is still work left, re-add the record to the queue
                        requests.insert(0, request)

                if not self.grouped_requests[generate_kwargs_set]:
                    del self.grouped_requests[generate_kwargs_set]

            try:
                # Collate inputs
                keys = [k for k in batch_requests[0][0].keys() if batch_requests[0][0][k] is not None]
                model_kwargs = {}
                paddings = [0 for _ in range(len(batch_requests))]  # For padding left
                for k in keys:
                    kwargses = [b[0][k] for b in batch_requests]
                    # Pad left if necessary
                    if kwargses[0].dim() > 1:
                        max_len = max(tensor.size(-1) for tensor in kwargses)
                        if k == 'decoder_input_ids':
                            paddings = [max_len - tensor.size(-1) for tensor in kwargses]
                        kwargses = [torch.nn.functional.pad(tensor, (max_len - tensor.size(-1), 0)) for tensor in kwargses]
                    model_kwargs[k] = torch.cat(kwargses, dim=0)

                outputs = model_generate(self.model, self.tokenizer, model_kwargs, generate_kwargs)

                # Split and dispatch results
                batch_i = 0
                for i, (_, request, work_done) in enumerate(batch_requests):
                    padding = paddings[i]
                    out = outputs[batch_i:batch_i + work_done, padding:]  # Remove padding from the left
                    batch_i += work_done
                    request['result'] = out if request['result'] is None else torch.cat((request['result'], out), dim=0)
                    request['work_done'] += work_done
                    if request['work_done'] >= request['total_work']:
                        # All work done for this record, signal completion
                        request['event'].set()
            except Exception as e:
                print(f"[Batch Thread] Error processing batch: {e}")
                traceback.print_exc()
                # Signal all requests in this batch to retry
                for _, request, _ in batch_requests:
                    request['result'] = RETRY_SIGNAL
                    request['event'].set()  # Signal completion
            finally:
                torch.cuda.empty_cache()  # Clear any cached memory, otherwise will definitely run out of memory if multiple batch sizes are used

    def _cut_model_kwargs(self, model_kwargs, start, length):
        """Cuts the model_kwargs tensors to the specified range."""
        return {k: v[start:start + length] if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}

    def _idle_monitor(self):
        last_activity = time.time()
        while not self.shutdown_flag.is_set():
            time.sleep(self.idle_timeout / 2)
            with self.lock:
                if self.connections > 0:
                    last_activity = time.time()
            if time.time() - last_activity > self.idle_timeout:
                # No requests for a while: shutdown
                self.shutdown_flag.set()
                try:
                    self.listener.close()
                    os.unlink(self.socket_path)
                except Exception:
                    pass


class InferenceClient:
    def __init__(
            self,
            model_loader,
            tokenizer_loader,
            max_batch_size=8,
            batch_timeout=0.2,
            idle_timeout=20,
            socket_path=SOCKET_PATH,
    ):
        """
        Initializes the inference client. Automatically starts the inference server if it is not running.
        :param model_loader: Function to load the model.
        :param tokenizer_loader: Function to load the tokenizer.
        :param max_batch_size: Maximum batch size for processing requests.
        :param batch_timeout: Time in seconds to wait for more requests before processing a batch.
        :param idle_timeout: Time in seconds to wait before shutting down due to no clients.
        :param socket_path: The address used for IPC.
        """
        self.model_loader = model_loader
        self.tokenizer_loader = tokenizer_loader
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout
        self.idle_timeout = idle_timeout
        self.socket_path = socket_path
        self.conn = None

    def __enter__(self):
        self._reconnect()
        return self

    def _reconnect(self):
        with Locker():
            try:
                self.conn = Client(self.socket_path)
            except FileNotFoundError:
                # No server: start one
                threading.Thread(target=self._start_server, args=(self.model_loader, self.tokenizer_loader), daemon=False).start()
                # Wait for server socket to appear
                while not os.path.exists(self.socket_path):
                    time.sleep(0.1)
                self.conn = Client(self.socket_path)

    def __exit__(self, exception_type, exception_value, exception_traceback):
        if self.conn:
            self.conn.close()

    def _start_server(self, model_loader, tokenizer_loader):
        # Load model inside server process
        model = model_loader()
        tokenizer = tokenizer_loader()
        server = InferenceServer(
            model,
            tokenizer,
            max_batch_size=self.max_batch_size,
            batch_timeout=self.batch_timeout,
            idle_timeout=self.idle_timeout,
            socket_path=self.socket_path
        )
        server.start()
        # Block until shutdown
        while not server.shutdown_flag.is_set():
            time.sleep(1)

    def generate(self, model_kwargs, generate_kwargs, max_retries=3):
        attempts = 0
        while attempts < max_retries:
            # Send request and wait for response
            try:
                self.conn.send((model_kwargs, generate_kwargs))
                result = self.conn.recv()
            except (EOFError, OSError):
                print("Connection error, attempting to reconnect...")
                self._reconnect()
                attempts += 1
                continue

            if result == RETRY_SIGNAL:
                print("Retrying request due to Error.")
                attempts += 1
                continue
            else:
                return result

        raise RuntimeError(f"Failed to get a valid response after {max_retries} attempts.")

    def ensure_server(self):
        """Ensure the background inference server is running.

        This is useful when an external owner (e.g., a web UI) wants to start the
        server once and keep it alive independently of any per-job client
        connections.
        """
        with Locker():
            if not os.path.exists(self.socket_path):
                # Start server in a dedicated (non-daemon) thread.
                threading.Thread(
                    target=self._start_server,
                    args=(self.model_loader, self.tokenizer_loader),
                    daemon=False,
                ).start()

        # Wait for server socket to appear.
        while not os.path.exists(self.socket_path):
            time.sleep(0.1)


if __name__ == "__main__":
    ckpt_path_str = "OliBomby/Mapperatorinator-v32"

    # Example usage
    def model_loader():
        model = Mapperatorinator.from_pretrained(ckpt_path_str)
        model.generation_config.disable_compile = True
        model.eval()
        model.to('cuda')
        return model

    def tokenizer_loader():
        return Tokenizer.from_pretrained(ckpt_path_str)

    client = InferenceClient(model_loader, tokenizer_loader)
    tokenizer = Tokenizer.from_pretrained(ckpt_path_str)

    # Example model_kwargs and generate_kwargs
    model_kwargs = {
        'inputs': torch.rand((1, 524160)),  # Example input
        'difficulty': torch.tensor([7.]),
        'mapper_idx': torch.tensor([-1]),
        'song_position': torch.tensor([[0., .112]]),
    }
    generate_kwargs = {
        'num_beams': 1,
        'max_length': 2048,
        'do_sample': True,
        'cfg_scale': 1.0,
        'top_p': 0.9,
        'top_k': 0,
        'pad_token_id': tokenizer.pad_id,
        'timeshift_bias': 0,
        'types_first': False,
        'temperature': 0.9,
        'timing_temperature': 0.0,
        'mania_column_temperature': 0.7,
        'taiko_hit_temperature': 0.7,
        'lookback_time': 0,
        'lookahead_time': 3000,
    }

    result = client.generate(model_kwargs, generate_kwargs)
    events = [tokenizer.decode(t) if t > 10 else t for t in result[0].numpy()]
    print(events)  # Process the result as needed
