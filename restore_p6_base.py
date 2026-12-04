"""Restore only the pinned official files required by an existing P6 checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from conditioning_prep.atomic_files import atomic_json
from v32_text_control_runtime import SOURCE, SOURCE_FILES, PINNED_REVISION, EXPECTED_MODEL_SHA256


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def restore(checkpoint):
    meta = json.loads((Path(checkpoint)/'p6_manifest.json').read_text(encoding='utf8'))
    expected = meta['source_identity']
    if expected['model.safetensors'] != EXPECTED_MODEL_SHA256 or set(expected) != set(SOURCE_FILES):
        raise ValueError('Checkpoint does not identify the supported pinned source')
    SOURCE.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    for name in SOURCE_FILES:
        path = SOURCE/name
        if path.exists():
            if sha(path) != expected[name]:
                raise ValueError(f'Existing source differs: {path}; no file was overwritten')
            print(json.dumps(dict(file=name,status='verified_existing')),flush=True)
            continue
        temporary = path.with_name(path.name+'.download')
        endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
        url = f'{endpoint}/OliBomby/Mapperatorinator-v32/resolve/{PINNED_REVISION}/gamemode%3D3/{name}'
        for attempt in range(4):
            try:
                offset = temporary.stat().st_size if temporary.exists() else 0
                headers = {'Range':f'bytes={offset}-'} if offset else {}
                req = urllib.request.Request(url,headers=headers)
                with urllib.request.urlopen(req,timeout=60) as response:
                    append = bool(offset and response.status == 206)
                    content_range = response.headers.get('Content-Range','')
                    if append and not content_range.startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected download resume range')
                    written = offset if append else 0
                    next_report = 0
                    with temporary.open('ab' if append else 'wb') as out:
                        while block := response.read(2*1024*1024):
                            out.write(block)
                            written += len(block)
                            if time.monotonic() >= next_report:
                                print(json.dumps(dict(file=name,downloaded_mib=round(written/2**20,1),
                                    elapsed_seconds=round(time.monotonic()-started,1))),flush=True)
                                next_report = time.monotonic()+5
                if sha(temporary) != expected[name]:
                    raise ValueError(f'SHA256 differs for downloaded {name}')
                temporary.replace(path)
                print(json.dumps(dict(file=name,status='verified',sha256=expected[name])),flush=True)
                break
            except (OSError,TimeoutError) as error:
                if attempt == 3:
                    raise
                print(json.dumps(dict(file=name,retry=attempt+1,error=str(error))),flush=True)
                time.sleep(3)
    identity = {name:sha(SOURCE/name) for name in SOURCE_FILES}
    assert identity == expected
    atomic_json(SOURCE.parent/'RESTORED_IDENTITY.json',dict(revision=PINNED_REVISION,
        source_identity=identity,verified_against=str(Path(checkpoint).resolve()),
        purpose='Persistent dependency for P6 checkpoints; do not treat as disposable Hub cache.'))
    print(json.dumps(dict(status='complete',source=str(SOURCE),identity=identity)),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--checkpoint',type=Path,required=True)
    restore(cli.parse_args().checkpoint)
