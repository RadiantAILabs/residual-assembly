"""Local safetensors-only text model, pinned text configuration and vocabulary."""
import hashlib
import os
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import MODEL, REVISION, EOS, digest, need

HERE = Path(__file__).resolve().parent
VERSIONS = {"torch": "2.10.0+cu126", "transformers": "5.21.0", "tokenizers": "0.23.3"}

def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def producer_sha():
    return digest({file.name:sha_file(file) for file in sorted(HERE.glob("*.py"))})

def verify(path):
    manifest = HERE / "checkpoint.sha256"
    need(sha_file(manifest) == MODEL, "packaged model manifest changed")
    need((path / "REVISION").read_text().strip() == REVISION, "checkpoint revision mismatch")
    names = []
    for line in manifest.read_text().splitlines():
        pin, name = line.split()
        need(sha_file(path / name) == pin, "checkpoint file mismatch: " + name)
        names.append(name)
    need(sha_file(HERE / "chat_template.jinja") == sha_file(path / "chat_template.jinja"), "chat template mismatch")
    return names

class Engine:
    def __init__(self, path, attention="sdpa", device="cpu"):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        need(all(version(k) == v for k,v in VERSIONS.items()), "install the pinned live inference packages")
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM
        torch.set_num_threads(2)
        need(device in {"cpu","cuda"}, "model device")
        if device == "cuda":
            need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 runtime required")
        self.device = device
        self.runtime = dict(device=device, hardware=torch.cuda.get_device_name(0) if device=="cuda" else "CPU", dtype="bfloat16", attention=attention, python=sys.version.split()[0],
                            **VERSIONS, revision=REVISION, model=MODEL, producer_sha256=producer_sha(), threads=torch.get_num_threads())
        names = verify(path)
        # Give automatic loaders only the files named by the scientific manifest.
        with TemporaryDirectory() as tmp:
            for name in names:
                (Path(tmp)/name).symlink_to((path/name).resolve(strict=True))
            self.tok = AutoTokenizer.from_pretrained(tmp, local_files_only=True, trust_remote_code=False)
            self.model, info = Qwen3_5ForCausalLM.from_pretrained(
                tmp, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, attn_implementation=attention, output_loading_info=True)
        need(not any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")), "incomplete text weights")
        self.model.eval().requires_grad_(False).to(device)
        eos = self.model.config.eos_token_id
        need(set(eos if isinstance(eos,list) else [eos]) | {self.tok.eos_token_id} == EOS, "checkpoint EOS")
