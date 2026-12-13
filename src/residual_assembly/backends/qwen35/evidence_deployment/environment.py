"""Pinned numerical deployment and content-addressed native call boundary."""
import fcntl
import importlib.metadata
import platform
import os
from pathlib import Path
import socket
import sys
import time
from functools import cached_property

runtime_root = os.environ.get("RA_EVIDENCE_RUNTIME")
if not runtime_root:
    raise ValueError("Set RA_EVIDENCE_RUNTIME to the registered runtime directory")
HISTORICAL = Path(runtime_root).resolve(strict=True)
experiment = HISTORICAL / "experiment"
if not (experiment / "settings.py").is_file():
    raise ValueError("RA_EVIDENCE_RUNTIME must contain experiment/settings.py")
sys.path.append(str(experiment))
from settings import (BOUND, COMBINED, ENV, LOCK, MODEL, PYTHON, QUOTE, MEMBER,
                      digest, encode, key, put, read, sha, available)

if Path(sys.modules["settings"].__file__).resolve() != experiment / "settings.py":
    raise ValueError("Loaded settings belong to a different evidence deployment")

BASE_FREEZE = "4bde0801486de0c51ffa2a60f8a7475c5d9be29bcdd512563448fe79db5125d6"
LANES = ("primary", "zero", "zero-copy-2", "zero-copy-3", "zero-copy-4")
ZERO_COST = dict(body_forwards=0, processed_token_positions=0)

def same(actual, expected, label):
    if actual != expected:
        raise ValueError(f"mismatch at {label}")

def headroom():
    free = available()
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    for parent in (group, *group.parents):
        if parent == Path("/sys/fs"):
            break
        limit = parent / "memory.max"
        if limit.is_file() and limit.read_text().strip() != "max":
            free = min(free, (int(limit.read_text()) - int((parent / "memory.current").read_text())) // 1024)
    return free

def validate_fd(fd):
    same(socket.gethostname().split(".")[0], os.environ["RA_EVIDENCE_HOST"], "numerical host")
    same(Path(sys.executable), PYTHON, "registered interpreter")
    same(os.path.samestat(os.fstat(fd), LOCK.stat()), True, "model lock inode")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

def numerical_threads(stage):
    import torch
    expected = ENV.copy()
    count = 1 if stage == "operand" else 2
    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        expected[env] = str(count)
    same({k: os.environ.get(k) for k in expected}, expected, "numerical environment")
    torch.set_num_threads(count)
    torch.set_num_interop_threads(1)

def verify_deployment(weights):
    same(digest(HISTORICAL/"output/freeze.json"),BASE_FREEZE,"original freeze")
    base = read(HISTORICAL/"output/freeze.json")
    same(platform.python_version(),base["python"],"python")
    same(Path(sys.executable),PYTHON,"registered interpreter")
    same(digest(PYTHON),base["binary"],"interpreter binary")
    same(base["env"],ENV,"inference environment")
    for name,item in base["libraries"].items():
        dist=importlib.metadata.distribution(name)
        same([dist.version,sha(dist.read_text("RECORD").encode())],
             [item["version"],item["installation_record_sha256"]],name)
    for name,h in base["files"].items():
        same(digest(Path(name)),h,"released dependency " + name)
    if weights:
        for name,h in base["weights"].items():
            same(digest(MODEL/name),h,name)
    return base

class NativeCalls:
    def __init__(self, config, *, native_writer=False):
        self.root = Path(config["cache"])
        self.index = config.get("historical", {})
        self.replay = config.get("replay", False)
        self.calls = []
        self.branch = None
        if native_writer and not self.replay:
            import torch
            self.branch = dict(provider="native_writer", threads=torch.get_num_threads())

    @cached_property
    def body(self):
        if self.replay:
            raise RuntimeError("replay requested a model load")
        if headroom() < 11 * 1024**2:
            raise MemoryError("insufficient model headroom")
        from unittest.mock import patch
        import worker
        same(Path(worker.__file__).resolve(), experiment / "worker.py", "model loader release")
        # The old loader journals to its own output directory. The enclosing
        # stage owns the new journal and tracks load time and RSS.
        with patch.object(worker, "journal", lambda *args, **kwargs: None):
            return worker.load_body()

    def run_live(self, kind, job, model, run):
        """A synchronous native branch never reads or populates an immutable joint job."""
        if self.replay:
            raise RuntimeError("immutable replay requested live receiver work")
        import torch
        cost = ZERO_COST.copy()
        started = time.monotonic()

        def count_body(module, args, kwargs):
            ids = args[0] if args else kwargs.get("input_ids")
            embeds = kwargs.get("inputs_embeds")
            cost["body_forwards"] += 1
            if ids is not None:
                cost["processed_token_positions"] += ids.numel()
            elif embeds is not None:
                cost["processed_token_positions"] += embeds.shape[0] * embeds.shape[1]

        with model.model.register_forward_pre_hook(count_body, with_kwargs=True):
            value = run()
        receipt = dict(kind=kind, identity=key([BASE_FREEZE, self.branch, kind, job]), origin="live",
                       cache="bypassed", threads=torch.get_num_threads(),
                       cost=cost, seconds=time.monotonic()-started)
        self.calls.append(receipt)
        return value, receipt

    def run(self, kind, job, generate, counter):
        identity = key([BASE_FREEZE, kind, job])
        rel = f"{kind}/{identity}.json"
        path = self.root / rel
        read_only = self.replay
        if self.branch:
            # Existing numerical jobs are immutable inputs to the native branch.
            # A cold scalar from the caller's thread pool has its own cache key.
            read_only = rel in self.index or path.is_file()
            if not read_only:
                identity = key([BASE_FREEZE, self.branch, kind, job])
                path = self.root / "native-writer" / kind / f"{identity}.json"
        if not read_only:
            path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with (path.with_suffix(".lock").open("ab") if not read_only else open(os.devnull, "rb")) as lock:
            if not read_only:
                fcntl.flock(lock, fcntl.LOCK_EX)
            cost = ZERO_COST.copy()
            if rel in self.index:
                item = self.index[rel]
                selected = Path(item["path"])
                same(digest(selected), item["sha256"], "authenticated historical cache")
                origin = item["study"]
            elif path.is_file():
                selected = path
                origin = "candidate cache"
            else:
                if read_only:
                    raise ValueError("missing exact native job " + rel)
                before = counter()
                data = generate()
                cost = {k: v - before[k] for k, v in counter().items()}
                put(path, dict(identity=identity, data=data, data_sha256=key(data), cost=cost,
                               seconds=time.monotonic()-started))
                selected = path
                origin = "live"
            record = read(selected)
            same(record["identity"], identity, "cache key")
            same(key(record["data"]), record["data_sha256"], "native call payload")
            receipt = dict(kind=kind, identity=identity, path=str(selected), origin=origin,
                           sha256=digest(selected), cost=cost, seconds=time.monotonic()-started)
            self.calls.append(receipt)
            return record["data"], receipt
