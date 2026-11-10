"""Reject stale generated native C before a production or benchmark build."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--runtime",required=True)
    args=parser.parse_args()
    try:
        if args.runtime=="deepcraft":
            meta=json.loads((ROOT/"optimization/artifacts/deepcraft_studio_status.json").read_text())
            if meta["status"]!="native_c_generated": raise ValueError("Native generation did not succeed")
            if meta["weights_sha256"]!=digest(ROOT/"model_artifacts/ecg_model_best.pth"):
                raise ValueError("Weights changed; regenerate Studio C")
            if meta["model_class_sha256"]!=digest(ROOT/"model_artifacts/user_ecg_net.py"):
                raise ValueError("Model class changed; regenerate Studio C")
            if meta["source_sha256"]!=digest(ROOT/"proj_cm55/generated/deepcraft/ecg_model.c"):
                raise ValueError("Generated C changed; regenerate and revalidate")
        elif args.runtime=="baseline":
            meta=json.loads((ROOT/"model_artifacts/manifest.json").read_text())
            if meta["weights_sha256"]!=digest(ROOT/"model_artifacts/ecg_model_best.pth"):
                raise ValueError("Baseline weights changed; run export_model.py")
        elif args.runtime == "compact":
            model_dir = ROOT / "proj_cm55/generated/compact"
            meta = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
            for name in ("compact_model.c", "compact_model.h", "compact_memory.h"):
                if meta["sha256"][name] != digest(model_dir / name):
                    raise ValueError(f"Generated {name} changed; re-export compact model")
        elif args.runtime!="deepgate": raise ValueError("Unknown runtime")
        print(f"ARTIFACT_CHECK_OK: {args.runtime}");return 0
    except Exception as error:
        print(f"FAIL: {error}",file=sys.stderr);return 1
if __name__=="__main__":sys.exit(main())
