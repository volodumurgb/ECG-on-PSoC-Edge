"""Replay multiple labeled MIT-BIH records on the PSoC and save their results."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import sleep

from model import CLASSES
from replay import replay_record
from prepare import read_record
from events import atomic_json, digest, summarize
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLY_CLASSES = (*CLASSES, "unusable")


def find_openocd():
    if executable := shutil.which("openocd"):
        return Path(executable)
    infineon = Path(os.environ.get("SystemDrive", "C:") + "/Infineon/Tools")
    return next(iter(sorted(infineon.glob("ModusToolboxProgtools-*/openocd/bin/openocd.exe"),
                            reverse=True)), None)


def reset_board(executable):
    subprocess.run(
        [str(executable), "-s", str(executable.parent.parent / "scripts"),
         "-c", "set ENABLE_ACQUIRE 0", "-f", "openocd.tcl", "-c", "init; reset run; shutdown"],
        cwd=ROOT / "firmware", capture_output=True, text=True, check=True, timeout=30,
    )
    sleep(1.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--port", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--split", choices=("test", "validation", "train", "all"), default="test")
    selection.add_argument("--records", nargs="+", help="Explicit record IDs, e.g. 100 200")
    parser.add_argument("--seconds", type=int, help="Limit each record; by default replay its full duration")
    parser.add_argument("--speed", type=float, default=6.0, help="UART replay multiplier; ECG remains 200 Hz")
    parser.add_argument("--detector", choices=("hamilton", "pan-tompkins"), default="hamilton",
                        help="Label for the detector already flashed on the board")
    parser.add_argument("--openocd", type=Path, help="Path to Infineon OpenOCD")
    parser.add_argument("--output", type=Path, help="New directory for CSV and JSON reports")
    parser.add_argument("--resume", action="store_true", help="Resume only if the saved run contract matches exactly")
    parser.add_argument("--waveforms", action="store_true")
    parser.add_argument("--elf",type=Path,default=ROOT/'firmware/proj_cm55/build/APP_KIT_PSE84_AI/Release/proj_cm55.elf')
    args = parser.parse_args()
    if (args.seconds is not None and args.seconds < 5) or not 0 < args.speed <= 20:
        parser.error("Use at least 5 seconds per record and a speed in (0, 20]")
    executable = args.openocd or find_openocd()
    if executable is None or not executable.is_file():
        parser.error("Infineon OpenOCD is required to reset the board between records. Pass --openocd.")

    manifest = json.loads((HERE / "artifacts/dataset_manifest.json").read_text(encoding="utf-8"))
    splits = manifest["split_records"]
    if args.records:
        records = args.records
    elif args.split == "all":
        records = sorted({record for group in splits.values() for record in group})
    else:
        records = splits[args.split]
    if len(records) != len(set(records)) or any(len(r) != 3 or not r.isascii() or not r.isdecimal() for r in records):
        parser.error("Record IDs must be unique three-digit MIT-BIH IDs.")
    missing = [f"{record}.{ext}" for record in records for ext in ("hea", "dat", "atr")
               if not (args.data_dir / f"{record}.{ext}").is_file()]
    if missing:
        parser.error("Missing MIT-BIH files: " + ", ".join(missing))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or ROOT / "results" / stamp
    metadata={'schema_version':2,'records':records,'qrs_detector':args.detector,'fs_hz':200,'counts_per_mv':1024,
              'hardware':True,'mode':'hardware_streaming','evaluation_scope':'historical held-out comparison',
              'seconds_per_record':args.seconds,'speed':args.speed,'port':args.port,'waveforms':args.waveforms,
              'elf_sha256':digest(args.elf),'source_data':str(args.data_dir.resolve()),
              'class_order':list(CLASSES),'checkpoint_scope':'firmware ELF; inspect build/runtime metadata',
              'input_hashes':{f'{r}.{e}':digest(args.data_dir/f'{r}.{e}') for r in records for e in ('hea','dat','atr')}}
    if args.resume:
        if not args.output or json.loads((output/'metadata.json').read_text())!=metadata:
            parser.error('Resume contract differs (including firmware/data hashes); use a new output directory')
    else:
        output.mkdir(parents=True,exist_ok=False)
        atomic_json(output/'metadata.json',metadata)
    (output/'records').mkdir(exist_ok=True)
    (output/'waveforms').mkdir(exist_ok=True)
    print(f"Results: {output.resolve()}", flush=True)
    totals = Counter()
    classes = Counter({label: 0 for label in REPLY_CLASSES})
    fields = ["record", "signal_seconds", "reference", "detected", "matched",
              "sensitivity", "precision", "f1", "median_abs_error_ms", *REPLY_CLASSES]
    with (output / "records.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, record in enumerate(records, start=1):
            saved=output/'records'/f'{record}.json'
            if saved.exists():
                result=json.loads(saved.read_text())
                qrs=result['qrs_150ms']
                writer.writerow({'record':record,'signal_seconds':result['signal_seconds'],**qrs,**result['class_replies']})
                totals.update({key:qrs[key] for key in ('reference','detected','matched')})
                classes.update(result['class_replies'])
                continue
            print(f"[{index}/{len(records)}] {record}", flush=True)
            try:
                reset_board(executable.resolve())
            except subprocess.CalledProcessError as error:
                parser.exit(1, f"OpenOCD failed for record {record}:\n{error.stderr}\n")
            try:
                result = replay_record(args.data_dir, record, args.port, args.seconds, args.speed, args.detector)
            except Exception as error:
                atomic_json(output/'last_error.json',{'record':record,'error':repr(error)})
                summarize(output,metadata)
                raise
            qrs = result["qrs_150ms"]
            if args.waveforms:
                signal=read_record(args.data_dir,record)[0]
                if args.seconds is not None:signal=signal[:args.seconds*200]
                np.savez_compressed(output/'waveforms'/f'{record}.npz',signal=signal)
            atomic_json(saved,result)
            summarize(output,metadata)
            writer.writerow({"record": record, "signal_seconds": result["signal_seconds"],
                             **qrs, **result["class_replies"]})
            file.flush()
            totals.update({key: qrs[key] for key in ("reference", "detected", "matched")})
            classes.update(result["class_replies"])
            print(f"  QRS F1 {qrs['f1']:.2%}; {result['beat_replies']} classified windows", flush=True)
    summary = {"records": records, "qrs_detector": args.detector, "qrs_150ms": {
        **totals, "sensitivity": totals["matched"] / max(totals["reference"], 1),
        "precision": totals["matched"] / max(totals["detected"], 1),
        "f1": 2 * totals["matched"] / max(totals["reference"] + totals["detected"], 1),
    }, "class_replies": dict(classes)}
    atomic_json(output/'qrs_summary.json',summary)
    event_summary=summarize(output,metadata)
    print(f"Total QRS F1: {summary['qrs_150ms']['f1']:.2%}", flush=True)


if __name__ == "__main__":
    main()
