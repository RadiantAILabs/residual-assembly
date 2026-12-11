import hashlib
import json
import os
import tempfile
from pathlib import Path
from .common import need

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def sha_text(text):
    return sha(text.encode())

def load(path):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)

def save(path, value):
    data = canonical(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                need(path.read_bytes() == data, "different data at immutable runtime path: " + path.name)
        finally:
            tmp.unlink()

def stage(root, name, request, produce):
    path = root / (name + ".json")
    if not path.exists():
        save(path, dict(request=request, value=produce()))
    rec = load(path)
    need(rec["request"] == request, "stage belongs to different inputs")
    return rec["value"], sha(path.read_bytes())
