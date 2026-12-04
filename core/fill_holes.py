#!/usr/bin/env python
"""Independent CLI for mania 4K hole-filling (route C suffix conditioning).

Loads a fine-tuned checkpoint and fills every hole in a half-finished beatmap
in a single run, without going through the hydra CLI entrypoint in
``inference.py``.

Examples:
    # Auto-detect holes and fill them all:
    python fill_holes.py \\
        --beatmap "D:/workdir/mapperator_mania4k/data/2314605/Kobaryo - Radical Jinja (OxalicAcid) [Suiten Ippeki].osu" \\
        --checkpoint "logs/2026-08-24/15-05-23/checkpoints/checkpoint_4"

    # Fill explicit holes:
    python fill_holes.py --beatmap X.osu --holes "[[60000,120000],[200000,260000]]"
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import excepthook  # noqa: F401  (friendly ModuleNotFoundError messages)

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CHECKPOINT = str(
    REPO_ROOT / "logs" / "fim_paired_audio_p5_20260928_075039_872" / "checkpoints" / "checkpoint_2"
)
LOW_COMPUTE_PRECISIONS = ("fp8", "fp4", "fp4_graph")


def _chdir_repo() -> None:
    """Ensure relative paths (configs/..., osu_diffusion/...) resolve from the repo root."""
    os.chdir(REPO_ROOT)


def load_fill_model(
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str = "auto",
        precision: str = "fp32",
        attn_implementation: str = "auto",
        seed: int | None = None,
        decoder_lora_scale: float = 1.,
):
    if decoder_lora_scale != 1 and not (Path(checkpoint)/'p6_manifest.json').is_file():
        raise ValueError("此模型不支持解码器 LoRA 倍率")
    from local_pair_checkpoint import BASE as pair_base,MARKER,read_package
    if (Path(checkpoint)/MARKER).is_file():
        if precision not in ('fp32','amp'):
            raise ValueError('局部配对检查点支持 FP32 或 AMP。')
        from osuT5.osuT5.inference.local_pair_runtime import LocalPairRuntime
        manifest=read_package(checkpoint,verify_base=True)
        cfg,model,tok=_load_fill_model(str(pair_base),device,precision,attn_implementation,seed)
        model.local_pair_runtime=LocalPairRuntime(model,tok,Path(checkpoint)/manifest.get('weights_file','reader.pt'),manifest['revision'],manifest.get('strength',1.))
        return cfg,model,tok
    if precision == "fp4_graph":
        if not (Path(checkpoint)/"p6_manifest.json").is_file():
            raise ValueError("混合 FP4 仅适用于 P6")
        from osuT5.osuT5.native_completion.reference_compute import pack_fp4_encoder
        import torch
        args,model,tokenizer = _load_fill_model(checkpoint,device,"amp",attn_implementation,seed,decoder_lora_scale)
        pack_fp4_encoder(model,model.get_encoder(include_style=False))
        # This cache entry is dedicated to mixed FP4. Retain BF16 decoder GEMMs
        # without recasting frozen decoder weights for every generated token.
        for layer in model.get_decoder().layers.modules():
            if isinstance(layer,torch.nn.Linear):
                layer.to(dtype=torch.bfloat16)
        model.inference_compute_precision = precision
        return args,model,tokenizer
    if precision in LOW_COMPUTE_PRECISIONS:
        from osuT5.osuT5.inference.low_precision import enable_low_precision

        args, model, tokenizer = _load_fill_model(checkpoint, device, "amp", attn_implementation, seed, decoder_lora_scale)
        enable_low_precision(model, precision)
        return args, model, tokenizer
    return _load_fill_model(checkpoint, device, precision, attn_implementation, seed, decoder_lora_scale)


def _load_fill_model(checkpoint, device, precision, attn_implementation, seed, decoder_lora_scale=1.):
    """Load the mania 4K infill model and its tokenizer.

    Returns:
        (args: InferenceConfig, model: Mapperatorinator, tokenizer: Tokenizer)
    """
    from hydra import initialize_config_dir, compose
    from omegaconf import OmegaConf
    if (Path(checkpoint) / 'p6_manifest.json').is_file():
        from osuT5.osuT5.native_completion.checkpoint import load_component
        import torch
        target = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        args, model, tokenizer, _ = load_component(checkpoint, device=target, seed=42 if seed is None else seed,
                                                  decoder_lora_scale=decoder_lora_scale)
        args.precision = precision
        return args, model, tokenizer
    if (Path(checkpoint)/'base_manifest.json').is_file():
        from osuT5.osuT5.utils.paired_context_checkpoint import load_paired_adapter_checkpoint
        return load_paired_adapter_checkpoint(checkpoint,device=device,precision=precision,
            attn_implementation=attn_implementation,seed=seed)

    from inference import (
        compile_device_and_seed,
        setup_inference_environment,
        load_model_with_server,
    )

    _chdir_repo()

    # Compose the v32_suffix inference config so that `args.train` carries the
    # suffix-conditioning structure (suffix_cond_dim=4, gamemodes=[3], ...).
    # FIM checkpoints (detected by a marker file written by the FIM training)
    # use the v32_fim config instead (fim_mode vocab + geometry).
    config_name = "v32_suffix"
    ckpt_marker = Path(checkpoint) / "fim_model.marker"
    if ckpt_marker.exists():
        config_name = "v32_fim"
    with initialize_config_dir(
            version_base="1.1",
            config_dir=str(REPO_ROOT / "configs" / "inference"),
    ):
        cfg = compose(config_name=config_name)
    checkpoint_style_settings = None
    checkpoint_anchor_settings = None
    if config_name == "v32_fim":
        from osuT5.osuT5.dataset.fim_utils import read_fim_metadata
        checkpoint_metadata = read_fim_metadata(checkpoint)
        checkpoint_data = dict(checkpoint_metadata.get("data", {}))
        checkpoint_style_settings = checkpoint_data.pop("style_context_config", None)
        checkpoint_anchor_settings = checkpoint_data.pop('anchor_context_config',None)
        checkpoint_metadata.data = checkpoint_data
        cfg.train = OmegaConf.merge(cfg.train, checkpoint_metadata)
    args = OmegaConf.to_object(cfg)

    # Mania 4K infilling-specific overrides.
    args.model_path = str(checkpoint)
    args.device = device
    args.precision = precision
    args.attn_implementation = attn_implementation
    args.use_server = False  # load the model in-process (no named-pipe server)
    args.gamemode = 3
    args.keycount = 4
    if seed is not None:
        args.seed = seed
    if checkpoint_style_settings is not None:
        args.train.data.style_context_config = OmegaConf.to_container(
            checkpoint_style_settings, resolve=True,
        ) if OmegaConf.is_config(checkpoint_style_settings) else dict(checkpoint_style_settings)
    if checkpoint_anchor_settings is not None:
        args.train.data.anchor_context_config=OmegaConf.to_container(checkpoint_anchor_settings,resolve=True) if OmegaConf.is_config(checkpoint_anchor_settings) else dict(checkpoint_anchor_settings)

    compile_device_and_seed(args, verbose=True)
    setup_inference_environment(args.seed)

    model, tokenizer = load_model_with_server(
        args.model_path,
        args.train,
        args.device,
        max_batch_size=args.max_batch_size,
        use_server=False,
        precision=args.precision,
        attn_implementation=args.attn_implementation,
        lora_path=args.lora_path,
        gamemode=args.gamemode,
        auto_select_gamemode_model=args.auto_select_gamemode_model,
    )
    return args, model, tokenizer


def fill_beatmap_holes(
        args,
        model,
        tokenizer,
        beatmap_path: str,
        audio_path: str | None = None,
        output_file: str | None = None,
        holes: list[list[int]] | None = None,
        gap_threshold: int = 1500,
        seed: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        logger=None,
        progress_callback=None,
        cancellation_event=None,
        generation_mode: str = "saved",
        reference_cache: bool = True,
        precision: str | None = None,
        generated_as_original: bool = False,
        refinement_context=None,
        style_references=None,
        style_reference_mix: float = .5,
        text_condition=None,
        edit_method: str | None = None,
        edit_instruction: str | None = None,
):
    """Fill every hole in a half-finished mania 4K beatmap in one run.

    Args:
        holes: Explicit [[start_ms, end_ms], ...] list. When None, holes are
            auto-detected from note-free gaps longer than `gap_threshold` ms.
        output_file: Destination .osu path. When None, the generated (uuid-named)
            file produced by the postprocessor is returned as-is.
        temperature: Sampling temperature. When None, defaults to 1.0 (NOT the
            inference config's 0.9) — measured to give ~0.9 fill density vs
            ~0.3 at temp 0.9 on large holes.

    Returns:
        (filled_path: str | None, holes_list: list[list[int]])

    When supplied, `progress_callback` receives per-token FIM progress and
    complete note preview deltas along with chunk and finalization updates.
    """
    if not isinstance(generated_as_original, bool):
        raise ValueError('generated_as_original must be a boolean')
    compute_precision = getattr(model, "inference_compute_precision", None)
    if precision in LOW_COMPUTE_PRECISIONS and precision != compute_precision:
        raise ValueError(f"模型没有按 {precision.upper()} 加载，请重新加载检查点。")
    if compute_precision in LOW_COMPUTE_PRECISIONS:
        if precision not in (None, "amp", compute_precision):
            raise ValueError("切换低精度计算模式需要重新加载检查点。")
        precision = "amp"
    if edit_method is None:
        edit_method = 'instruction' if edit_instruction is not None else 'regenerate'
    if edit_method not in ('regenerate','lighten_triples','instruction'):
        raise ValueError('未知的选区编辑方式。')
    if edit_instruction is not None and edit_method!='instruction':
        raise ValueError('本次编辑要求需要使用文字编辑模式。')
    if edit_method!='regenerate' and not hasattr(model,'p6_references'):
        raise ValueError('选区编辑需要配套的 P6 编码器。')
    if hasattr(model, 'p6_references'):
        from osuT5.osuT5.native_completion.runtime import fill_native_holes
        if generated_as_original or style_references or text_condition is not None:
            raise ValueError('P6 uses original-chart references and does not support these optional controls yet.')
        if audio_path is None:
            from malody_export import resolve_audio
            audio_path = resolve_audio(beatmap_path)
        if not audio_path:
            raise ValueError('P6 requires source audio')
        destination = output_file or str(Path(beatmap_path).with_name(Path(beatmap_path).stem + '_p6_filled.osu'))
        if precision is not None:
            args.precision = precision
        if edit_method!='regenerate':
            from webui_refinement import build_refinement_plan, normalize_regions
            if edit_method=='instruction':
                from osuT5.osuT5.native_completion.instruction_editor import edit_selection
                edit_options = {'instruction': edit_instruction}
            else:
                from osuT5.osuT5.native_completion.chord_editor import edit_selection
                edit_options = {}
            if not holes:
                raise ValueError('请先选择要编辑的区域。')
            plan = refinement_context or build_refinement_plan(beatmap_path,holes,max(b for _,b in holes))
            if normalize_regions(holes,max(b for _,b in holes))!=plan.regions:
                raise ValueError('选区与当前编辑版本不一致。')
            if Path(beatmap_path).resolve()!=Path(plan.source_path).resolve():
                raise ValueError('选区编辑必须读取当前选区的完整旧稿。')
            if compute_precision in LOW_COMPUTE_PRECISIONS:
                raise ValueError('选区编辑头使用原精度编码器。')
            report = edit_selection(args,model,plan,audio_path,destination,
                seed=42 if seed is None else seed,temperature=1. if temperature is None else temperature,
                top_p=.95 if top_p is None else top_p,cancel=cancellation_event,progress=progress_callback,**edit_options)
            args.fim_refinement_report = report
            return str(destination), report['regions']
        return fill_native_holes(
            args, model, tokenizer, beatmap_path, audio_path, destination, holes,
            seed=42 if seed is None else seed, temperature=1. if temperature is None else temperature,
            top_p=.95 if top_p is None else top_p, gap_threshold=gap_threshold,
            repair_tail=True,
            progress=progress_callback, cancel=cancellation_event, refinement_context=refinement_context,
        )
    saved_mode = getattr(getattr(getattr(args, 'train', None), 'data', None), 'fim_generation_mode', 'saved')
    effective_mode = saved_mode if generation_mode == 'saved' else generation_mode
    if generated_as_original and (effective_mode != 'p10_row' or hasattr(model, 'paired_context_encoder')
                                 or hasattr(model, 'native_chart_input')):
        raise ValueError('Generated-as-original requires an original P10 row model without the full-reference adapter')
    # A cached model's args are reused across requests; always reset this flag.
    args.fim_generated_as_original = generated_as_original
    from style_references import normalize_style_references
    references, reference_mix = normalize_style_references(style_references,style_reference_mix)
    if references and not hasattr(model,'style_context_encoder'):
        raise ValueError('额外风格参考需要P5内部风格头检查点。')
    args.fim_style_references = references
    args.fim_style_reference_mix = reference_mix
    from accelerate.utils import set_seed

    from inference import (
        compile_args,
        get_config,
        generate_all_holes,
        detect_holes,
        load_audio_file,
        MILISECONDS_PER_SECOND,
        get_default_logger,
    )

    _chdir_repo()

    # Density sweet spot: config default temp (0.9) under-generates badly on
    # large holes (31% density measured); 1.0 restores ~91%.
    if temperature is None:
        temperature = 1.0

    beatmap_path = str(Path(beatmap_path).resolve())
    if audio_path:
        audio_path = str(Path(audio_path).resolve())

    # --- reset any stale per-run fields on the shared args object ---
    args.beatmap_path = beatmap_path
    if audio_path:
        args.audio_path = audio_path
    args.fill_all_holes = True
    args.fill_to_beatmap = True
    args.start_time = None
    args.end_time = None
    args.hole_gap_threshold = gap_threshold
    if generation_mode not in ("saved", "p5_sliced", "p10_row"):
        raise ValueError(f"Unsupported FIM generation mode: {generation_mode}")
    args.fim_generation_mode = generation_mode
    if not isinstance(reference_cache, bool):
        raise ValueError('reference_cache must be a boolean')
    args.fim_reference_cache = reference_cache
    if precision is not None:
        if precision not in ('fp32', 'amp'):
            raise ValueError('Runtime inference precision must be fp32 or amp')
        args.precision = precision
    if seed is not None:
        args.seed = seed
    if temperature is not None:
        args.temperature = temperature
    if top_p is not None:
        args.top_p = top_p

    # Output directory: the postprocessor writes a uuid-named .osu into it.
    if output_file:
        output_file = str(Path(output_file).resolve())
        args.output_path = str(Path(output_file).parent)
    else:
        args.output_path = str(Path(beatmap_path).parent)

    if seed is not None:
        set_seed(seed)

    # Resolve the hole list up-front (explicit or auto-detected) so we can both
    # return it and hand it to generate_all_holes without double-detection.
    if holes:
        # Accept either [[start, end], ...] or a flat [start, end] (single hole).
        if isinstance(holes[0], (int, float)):
            holes_list = [[int(holes[0]), int(holes[1])]]
        else:
            holes_list = [[int(a), int(b)] for a, b in holes]
    else:
        audio = load_audio_file(
            args.audio_path,
            args.train.data.sample_rate,
            normalize=args.train.data.normalize_audio,
            cache_write=False,
        )
        song_length_ms = len(audio) / args.train.data.sample_rate * MILISECONDS_PER_SECOND
        holes_list = detect_holes(beatmap_path, gap_threshold, song_length_ms)
    args.holes = holes_list

    if not holes_list:
        if logger is not None:
            logger.info("No holes detected. Nothing to fill.")
        return None, []

    compile_args(args, verbose=False)
    generation_config, beatmap_config = get_config(args)

    logger = logger or get_default_logger()
    current_beatmap, final_path, _ = generate_all_holes(
        args,
        generation_config=generation_config,
        beatmap_config=beatmap_config,
        model=model,
        tokenizer=tokenizer,
        logger=logger,
        progress_callback=progress_callback,
        cancellation_event=cancellation_event,
        refinement_context=refinement_context,
        text_condition=text_condition,
    )

    filled_path = final_path or current_beatmap
    if filled_path:
        filled_path = str(filled_path)
        # Move the uuid-named result to the requested destination (if any).
        if output_file and Path(filled_path) != Path(output_file):
            os.replace(filled_path, output_file)
            filled_path = output_file

    return filled_path, holes_list


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fill every hole in a half-finished mania 4K beatmap (route C suffix conditioning)."
    )
    ap.add_argument("--beatmap", required=True, help="Half-finished .osu/.osz/.mcz/.zip file")
    ap.add_argument("--audio", default=None, help="Audio file (default: auto from archive / .osu header)")
    ap.add_argument("--checkpoint", help="Local checkpoint directory")
    ap.add_argument('--edit-method',choices=('regenerate','lighten_triples','instruction'))
    ap.add_argument('--instruction',help='Free-form edit request for the selected regions')
    ap.add_argument("--output", default=None, help="Output .osu path (default: <beatmap>_filled_<ts>.osu)")
    ap.add_argument("--diagnostics", default=None, help="Write structured FIM chunk diagnostics as JSON")
    ap.add_argument("--holes", default=None, help='Explicit holes as JSON, e.g. "[[60000,120000]]"')
    ap.add_argument("--gap-threshold", type=int, default=1500, help="Min note-free gap (ms) to treat as a hole")
    ap.add_argument("--device", default="auto", help="cpu/cuda/auto")
    ap.add_argument("--precision", default="fp32", help="fp32/amp/fp8/fp4/fp4_graph (P6 hybrid)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--generation-mode", choices=("saved", "p5_sliced", "p10_row"), default="saved",
                    help="Use saved behavior, original P5 slices, or the opt-in P10 one-row rolling pilot")
    ap.add_argument('--no-reference-cache', action='store_true', help='Disable the P10 observed-audio cache for comparison')
    ap.add_argument('--generated-as-original', action='store_true',
                    help='Experimental original-P10 inference: promote committed output into observed PRE context')
    ap.add_argument("--anchor-range-mode", choices=("legacy", "bounded"), default=None,
                    help="FIM anchor ranges: default uses checkpoint metadata; bounded is experimental")
    ap.add_argument("--export-mcz", action="store_true", help="Also package the filled map as .mcz (Malody)")
    ap.add_argument("--export-osz", action="store_true", help="Also package the filled map as .osz (osu!)")
    args = ap.parse_args()
    args.edit_method = args.edit_method or ('instruction' if args.instruction is not None else 'regenerate')
    if args.checkpoint is None:
        if args.edit_method!='regenerate':
            from osuT5.osuT5.native_completion.chord_editor import DEFAULT_BASE
            args.checkpoint = str(DEFAULT_BASE)
        else:
            args.checkpoint = DEFAULT_CHECKPOINT

    holes = json.loads(args.holes) if args.holes else None

    # Normalize any input (.osu/.osz/.mcz/.zip) to an osu + audio pair.
    import beatmap_io

    extracted = beatmap_io.extract_beatmap(args.beatmap, audio_override=args.audio)
    beatmap_input = extracted["osu_path"]
    audio_input = args.audio or extracted["audio_path"]
    if not audio_input:
        print("WARNING: audio not found; the fill will fail unless audio is provided.", flush=True)

    if args.output is None:
        p = Path(beatmap_input)
        args.output = str(p.with_name(p.stem + f"_filled_{int(time.time())}.osu"))

    print(f"Loading model from {args.checkpoint} ...", flush=True)
    cfg, model, tokenizer = load_fill_model(
        args.checkpoint,
        device=args.device,
        precision=args.precision,
        seed=args.seed,
    )
    if args.anchor_range_mode is not None:
        if not cfg.train.data.fim_mode:
            raise ValueError('--anchor-range-mode requires a FIM checkpoint')
        cfg.train.data.fim_anchor_range_mode = args.anchor_range_mode

    print("Filling holes ...", flush=True)
    filled_path, holes_list = fill_beatmap_holes(
        cfg,
        model,
        tokenizer,
        beatmap_path=beatmap_input,
        audio_path=audio_input,
        output_file=args.output,
        holes=holes,
        gap_threshold=args.gap_threshold,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        generation_mode=args.generation_mode,
        reference_cache=not args.no_reference_cache,
        generated_as_original=args.generated_as_original,
        edit_method=args.edit_method,
        edit_instruction=args.instruction,
    )

    print(f"Holes ({len(holes_list)}): {holes_list}", flush=True)
    print(f"Filled beatmap: {filled_path}", flush=True)
    if args.diagnostics:
        Path(args.diagnostics).write_text(json.dumps(getattr(cfg, "fim_diagnostics", []), indent=2), encoding="utf-8")

    # Optional packaging (mcz / osz).
    if filled_path and (args.export_mcz or args.export_osz):
        import malody_export

        audio = audio_input or malody_export.resolve_audio(filled_path)
        if not audio:
            print("WARNING: audio file not found; skipping packaging.", flush=True)
        else:
            base = Path(filled_path).with_suffix("")
            if args.export_mcz:
                mcz = malody_export.package_mcz(filled_path, audio, base.with_suffix(".mcz"))
                print(f"Packaged mcz: {mcz}", flush=True)
            if args.export_osz:
                osz = malody_export.package_osz(filled_path, audio, base.with_suffix(".osz"))
                print(f"Packaged osz: {osz}", flush=True)


if __name__ == "__main__":
    main()
