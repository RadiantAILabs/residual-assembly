"""Azure deployment port for the compiled semantic evidence program."""
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .environment import (ENV, LOCK, PYTHON, BASE_FREEZE, HISTORICAL, digest,
                          encode, headroom, same, sha, validate_fd, verify_deployment)

class Deployment:
    def __init__(self, fd, config):
        validate_fd(fd)
        same(digest(HISTORICAL / "output/freeze.json"), BASE_FREEZE, "deployment identity")
        self.fd = fd
        self.config = config
        self.stages = {}
        self.methods = {}
        self.operand = self.source = None

    def call(self, stage, fn, data):
        name = fn.__module__ + ":" + fn.__name__
        same(getattr(importlib.import_module(fn.__module__), fn.__name__), fn, "core callable")
        before = time.monotonic()
        env = os.environ | ENV
        if stage == "operand":
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[var] = "1"
        # Old releases use colliding top-level imports. Each stage gets its
        # original import namespace, thread pool and reader state.
        proc = subprocess.run([str(PYTHON), "-B", "-m", __package__ + ".stage", stage, str(self.fd)],
                              env=env, pass_fds=(self.fd,), input=encode(dict(data=data, function=name, config=self.config)),
                              stdout=subprocess.PIPE, check=True)
        record = json.loads(proc.stdout)
        self.methods[stage] = record["methods"]
        self.stages[stage] = dict(**record["cost"], process_seconds=time.monotonic()-before)
        return record["result"]

    def bind(self, request, resolve_subject):
        self.operand = self.call("operand", resolve_subject, request)
        return self.operand

    def select(self, request, operand, decide_status):
        self.source = self.call("source", decide_status, dict(request=request, operand=operand))
        binding = self.source["binding"]
        if "sites" not in binding["diagnostics"]:
            return dict(reason=binding["diagnostics"]["reason"])
        same(binding["public"], request, "selected source request")
        document_hash=sha(request["document"].encode())
        same([binding["doc_id"], binding["document_sha256"]], [request["doc_id"], document_hash],
             "source observation identity")
        return dict(public=binding["public"], entity=binding["entity"], doc_id=binding["doc_id"],
                    document_sha256=binding["document_sha256"],
                    ordered_roles=binding["ordered_roles"], selections=[d for d in binding["decisions"] if d["selected"]],
                    encoding=self.source["encoding"])

    def write(self, request, ordered_spans, reconcile_field):
        return self.call("writer", reconcile_field, dict(request=request, refs=ordered_spans))

def factory():
    """CLI factory. Generic requests use a private cold cache in this process."""
    if headroom() < 11 * 1024**2:
        raise MemoryError("insufficient model headroom")
    guard = LOCK.open("rb")
    fcntl.flock(guard, fcntl.LOCK_EX)
    verify_deployment(True)
    cache = tempfile.TemporaryDirectory(prefix="ra-evidence-")
    deployment = Deployment(guard.fileno(), dict(cache=cache.name))
    deployment._resources = guard, cache
    return deployment
