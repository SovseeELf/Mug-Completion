"""Cooperative stop requests bound to one live training process and run."""
import json
import os
from pathlib import Path

import psutil
import yaml
from conditioning_prep.atomic_files import atomic_json as atomic_write_json


def identity(run, pid=None):
    process=psutil.Process(pid or os.getpid())
    return dict(pid=process.pid,created=process.create_time(),run=str(Path(run).resolve()))


def register(run, pid):
    value=identity(run,pid)
    atomic_write_json(Path(run)/'training_process.json',value)
    return value


def request_stop(run,pid):
    run=Path(run).resolve()
    current=identity(run,pid)
    registered=json.loads((run/'training_process.json').read_text(encoding='utf-8'))
    if current!=registered:
        raise ValueError('Training stop process identity differs from this run')
    atomic_write_json(run/'stop_request.json',current)
    return current


def stop_requested(run):
    path=Path(run)/'stop_request.json'
    if not path.exists():return False
    value=json.loads(path.read_text(encoding='utf-8'))
    return value==identity(run)


def acknowledge(run,step,checkpoint):
    checkpoint=Path(checkpoint).resolve()
    required=('pytorch_model.bin','optimizer.bin','scheduler.bin','custom_checkpoint_0.pkl',
              'random_states_0.pkl','fim_train_config.yaml','fim_model.marker')
    if not all((checkpoint/name).is_file() and (checkpoint/name).stat().st_size for name in required):
        raise ValueError('Stop checkpoint is incomplete')
    config=yaml.safe_load((checkpoint/'fim_train_config.yaml').read_text(encoding='utf-8'))
    if isinstance(config,dict) and config.get('data',{}).get('fim_stateful_sampling'):
        cursor=checkpoint/'custom_checkpoint_1.pkl'
        if not cursor.is_file() or not cursor.stat().st_size:raise ValueError('Stop checkpoint has no committed data cursor')
    if json.loads((checkpoint/'fim_model.marker').read_text(encoding='utf-8'))['step']!=step:
        raise ValueError('Stop checkpoint step differs from completed optimizer update')
    result=dict(identity(run),step=step,checkpoint=str(checkpoint),status='saved')
    atomic_write_json(Path(run)/'stop_ack.json',result)
    return result
