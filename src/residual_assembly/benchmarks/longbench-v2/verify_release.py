#!/usr/bin/env python3
"""Verify the lane signature and the hashes of the bundle and installed LongBench policy files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archived_inventory(receipt, public, archive_inventory):
    """Authenticate the original inventory, before the source-extension migration."""
    signed = json.loads(receipt.read_bytes())
    payload = signed["payload"]
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode()
    with tempfile.TemporaryDirectory() as dirname:
        temp = Path(dirname)
        (temp / "sig").write_bytes(bytes.fromhex(signed["ed25519"]))
        (temp / "message").write_bytes(encoded)
        subprocess.run(["openssl","pkeyutl","-verify","-rawin","-pubin","-inkey",str(public),
                        "-sigfile",str(temp / "sig"),"-in",str(temp / "message")],
                       capture_output=True, check=True)
    if digest(archive_inventory) != payload["sha256sum_file"]:
        raise ValueError("archival inventory hash mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", type=Path, help="directory containing the LongBench core module")
    parser.add_argument("--key-sha256", help="trusted SHA-256 of the public PEM file")
    parser.add_argument("--signed-summary", type=Path, help="original signed archival receipt")
    args = parser.parse_args()
    receipts = HERE / "receipts"
    public = receipts / "qa-public.pem"
    fingerprint = digest(public)
    if args.key_sha256 and fingerprint != args.key_sha256:
        raise ValueError("signer fingerprint mismatch")
    if args.key_sha256 and not args.signed_summary:
        parser.error("--key-sha256 requires --signed-summary for archival verification")
    if args.signed_summary:
        verify_archived_inventory(args.signed_summary, public, receipts / "archive.sha256")
        print("Authenticated the historical inventory signature.")
    policies = args.policies or HERE.parent / "core/src/residual_assembly/policies"
    if not policies.is_dir() and not args.policies:
        from residual_assembly.policies import longbench
        policies = Path(longbench.__file__).parent
    inventory = receipts / "SHA256SUMS"
    count = 0
    for line in inventory.read_text().splitlines():
        expected, name = line.split("  ", 1)
        prefix, relative = name.split("/", 1)
        if prefix not in {"suite", "policies"} or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("invalid inventory entry")
        base = HERE if prefix == "suite" else policies
        if digest(base / relative) != expected:
            raise ValueError(f"release file hash mismatch for {name}")
        count += 1
    print(f"Verified {count} files against the checkout inventory.")


if __name__ == "__main__":
    main()
