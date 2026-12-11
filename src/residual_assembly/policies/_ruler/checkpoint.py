"""Identity shared by the two distinct posttrained execution modes."""
import hashlib
from pathlib import Path

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MANIFEST = 'a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd'
FILES = """26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61  model.safetensors-00001-of-00002.safetensors
cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188  model.safetensors-00002-of-00002.safetensors
cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d  model.safetensors.index.json
ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670  config.json
a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715  chat_template.jinja
a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d  merges.txt
5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42  tokenizer.json
316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8  tokenizer_config.json
ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003  vocab.json
"""


def verify(path, *, tokenizer_only=False):
    path = Path(path)
    if (path / "REVISION").read_text().strip() != REVISION:
        raise ValueError("Wrong Qwen checkpoint revision")
    for line in FILES.splitlines():
        expected, name = line.split()
        if tokenizer_only and name.startswith("model."):
            continue
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Qwen checkpoint checksum mismatch for {name}")
