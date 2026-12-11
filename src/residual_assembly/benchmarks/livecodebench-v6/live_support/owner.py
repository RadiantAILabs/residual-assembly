"""Offline public-only transport. No network, container control or candidate evaluation."""
import json
import os
import subprocess
import tempfile
from pathlib import Path
from .common import digest, need
from .store import canonical, load, save, sha_text

# Effective public guest isolation settings verified by the upstream owner.
PROFILE = dict(image="sha256:0e2133d3c24273f0d0de31dc38809feb0d4952e2b75d1530d1ef8a141cde4f1f",
               revision="28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24", network="none", readonly=True,
               cap_drop=["ALL"], cap_add=[], no_new_privileges=True, user="65534:65534", pids=48,
               memory=2**31, memory_swap=2**31, nano_cpus=10**9, privileged=False, devices=[],
               mounts=["/grade:ro","/deps:ro"], tmpfs="/tmp:rw,noexec,nosuid,nodev,size=128m",
               public_examples_only=True, seconds_per_example=6, transport_timeout=600,
               containment_probe=True, host_namespaces=False,
               owner_code_sha256="6ea58449981776d72f3b3e41deb10a830438d2849c8c3cc47bc7e6295936074a",
               public_guest_sha256="28ff20c1cd959813713cbe0f78337c518b12d5d31ae5d7837f154721535dc12d",
               location_guest_sha256="33dc5dc55d3cccf05b8f5134bde461223c3981dd16ac9f3da9dda67ff5304a8b")

class Waiting(Exception):
    pass

def signed(packet):
    """Verify the peer's body/signature ABI with a configured Ed25519 public key."""
    need(type(packet) is dict and set(packet) == {"body","signature"}, "signed owner envelope required")
    keyfile = os.environ.get("RA_LIVECODE_OWNER_KEY")
    need(keyfile, "configure RA_LIVECODE_OWNER_KEY with the owner's existing verification key")
    key = bytes.fromhex(Path(keyfile).read_text().strip())
    sig = bytes.fromhex(packet["signature"])
    need(len(key)==32 and len(sig)==64, "invalid Ed25519 verification material")
    data = canonical(packet["body"])
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base/"public.der").write_bytes(bytes.fromhex("302a300506032b6570032100")+key)
            (base/"sig").write_bytes(sig)
            (base/"body").write_bytes(data)
            result = subprocess.run(["openssl","pkeyutl","-verify","-pubin","-keyform","DER","-inkey",
                                     str(base/"public.der"),"-rawin","-in",str(base/"body"),
                                     "-sigfile",str(base/"sig")],capture_output=True)
            need(result.returncode==0, "publisher signature mismatch")
    else:
        from cryptography.exceptions import InvalidSignature
        try:
            Ed25519PublicKey.from_public_bytes(key).verify(sig,data)
        except InvalidSignature as e:
            raise ValueError("publisher signature mismatch") from e
    return packet["body"]

def approved(prompt):
    path = os.environ.get("RA_LIVECODE_ALLOWLIST")
    need(path, "configure RA_LIVECODE_ALLOWLIST with the operator's reviewed prompt hashes")
    allowed = set(Path(path).read_text().splitlines())
    need(sha_text(prompt) in allowed, "prompt outside operator's public math allowlist")
    return allowed

class Owner:
    def __init__(self, root, receipts, row, examples, abi):
        self.root = root
        self.receipts = receipts
        self.row = row
        self.examples = examples
        self.method = abi["fn_name"]
        self.returns = {}
        self.observed = {}
        self.location = None

    def source(self, raw):
        from upstream.project import public_run, unwrap_public
        from residual_assembly.policies.livecode_public import public_result
        from residual_assembly.policies.livecode_trust import extract
        code = extract(raw)
        src = dict(answer=sha_text(raw), code=sha_text(code), run=None)
        if not code:
            return src
        query = dict(code=code,fn_name=self.method,examples=self.examples)
        query["blind_id"] = digest(query)
        wire = json.dumps(query)
        need(len(wire.encode()) <= 524288 and len(code.encode()) <= 131072, "publisher request limit")
        binding = dict(scope="livecode-public-example-v1",case=digest(self.row),prompt=sha_text(self.row["prompt"]),
                       answer=src["answer"], code=src["code"], wire_sha256=sha_text(wire), profile=PROFILE)
        job = digest(binding)
        output = self.root/"requests"/(job+".json")
        save(output, dict(binding=binding, stdin=wire))
        path = self.receipts/(job+".json") if self.receipts else None
        if path is None or not path.is_file():
            raise Waiting("Publisher request ready at "+str(output))
        body = signed(load(path))
        need(set(body)=={"binding","return"} and body["binding"]==binding, "foreign owner return")
        blob = body["return"]
        need(type(blob) is str, "expected original returned UTF-8 JSON string")
        rec = json.loads(blob)
        manifest, observed = unwrap_public(rec)
        need(rec["request_sha256"]==query["blind_id"], "owner request mismatch")
        addr = sha_text(blob)
        src["run"] = public_run(raw,code,self.method,self.examples,observed,addr,manifest)
        p = dict(suite=digest(self.examples),abi=digest(self.method),examples=list(map(digest,self.examples)))
        public_result(p,src)
        self.observed[src["answer"]] = observed
        self.returns[addr] = blob
        return src

    def issuer(self):
        return dict(method=self.method,examples=self.examples,returns=self.returns,location=self.location)
