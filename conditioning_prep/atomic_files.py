"""Atomic JSON writes tolerant of temporary Windows sharing violations."""
import json
import os
from pathlib import Path
import time
import uuid


def atomic_json(path,value,*,timeout=10.0,retry_delay=.05):
    path=Path(path)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    deadline=time.monotonic()+timeout
    delay=retry_delay
    while True:
        try:
            os.replace(temporary,path)
            return
        except PermissionError:
            if time.monotonic()>=deadline:raise
            time.sleep(min(delay,max(0,deadline-time.monotonic())))
            delay=min(.25,delay*1.5)
