"""Owner-side formatter for an existing isolated public run. Reads JSON, writes a body for signing."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from live_support.common import digest, need
from live_support.owner import PROFILE
from live_support.store import load, save, canonical, sha_text, sha

def export(request, profile, result, manifest):
    binding = request["binding"]
    wire = request["stdin"]
    query = json.loads(wire)
    need(set(query)=={"code","fn_name","examples","blind_id"} and
         query["blind_id"]==digest({k:v for k,v in query.items() if k!="blind_id"}), "public request fields")
    need(profile == binding["profile"] == PROFILE and sha_text(wire)==binding["wire_sha256"]
         and sha_text(query["code"])==binding["code"], "executed profile, source or wire mismatch")
    need(result["request_sha256"]==query["blind_id"] and result["wire_sha256"]==sha_text(wire)
         and result["tests"]==len(query["examples"]) and result["status"] in ("pass","program_failure","mismatch"),
         "public result binding")
    fields={"parser","status","reached","passed","exception","observed","request_sha256","wire_sha256",
            "tests","skipped","first_example","example_sha256","expected"}
    need(set(result)<=fields, "unexpected owner return fields")
    blob = canonical(dict(manifest=manifest,request_sha256=query["blind_id"],result=result)).decode()
    return dict(binding=binding, **{"return":blob})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("request","profile","result","manifest","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    body=export(load(a.request),load(a.profile),load(a.result),sha(a.manifest.read_bytes()))
    save(a.out,body)
    print(digest(body["binding"])+".json")

if __name__=="__main__":
    main()
