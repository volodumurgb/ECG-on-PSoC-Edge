"""Time the same DEEPCRAFT C model on PC and Cortex-M55, and verify parity."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import serial
import torch

from model import CLASSES, WINDOW, load_model, model_input
from train import predictions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FW = ROOT / "firmware"
OUT = HERE / "artifacts"
sys.path.insert(0, str(FW / "optimization"))
from benchmark_target import elf_memory


def duration(us):
    return {"mean_us": float(np.mean(us)), "p50_us": float(np.median(us)),
            "p95_us": float(np.percentile(us, 95)), "max_us": float(np.max(us))}


def bind_native():
    generated = FW / "proj_cm55/generated/compact"
    runtime = FW / "proj_cm55/runtime/compact"
    library = OUT / "compact_host.dll"
    subprocess.run(["gcc", "-O3", "-shared", "-I", str(generated), "-I", str(runtime),
                    str(HERE / "host.c"), str(generated / "compact_model.c"), "-o", str(library), "-lm"], check=True)
    dll = ct.CDLL(str(library))
    raw_array = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
    float_array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    dll.ecg_host_prepare.argtypes = [raw_array, ct.c_uint16, ct.c_uint16, float_array]
    dll.ecg_host_prepare.restype = ct.c_int
    dll.ECGC_init.argtypes = []
    dll.ECGC_init.restype = None
    dll.ECGC_compute.argtypes = [float_array, float_array]
    dll.ECGC_compute.restype = None
    dll.ECGC_init()
    return dll


def target(port, raw, rr, warmups, runtime=4):
    dev = serial.Serial(None, 115200, timeout=3, write_timeout=3)
    dev.dtr = dev.rts = False
    dev.port = port
    rows, elapsed = [], []
    frame = np.concatenate((raw, rr), axis=1).astype("<i2")
    blank = np.zeros(WINDOW + 2, dtype="<i2")
    clipped = frame[0].copy()
    clipped[:4] = np.iinfo(np.int16).max
    frames = [frame[0]] * warmups + list(frame) + [blank, clipped]
    with dev:
        dev.reset_input_buffer()
        for i, block in enumerate(frames, start=1):
            start = perf_counter_ns()
            payload = block.tobytes()
            if dev.write(payload) != len(payload):
                raise IOError("Partial write of direct benchmark window")
            line = dev.read_until(b"\r\n", size=160)
            wall_us = (perf_counter_ns() - start) / 1000
            if not re.fullmatch(rb"BENCH:(?:[0-9]+,){10}[0-9]+\r\n", line):
                raise ValueError(f"Unexpected firmware response at {i}: {line!r}")
            row = [int(value) for value in line[6:].split(b",")]
            if row[0] != i or row[-1] != runtime:
                raise ValueError(f"Wrong sequence or runtime: {row}")
            if warmups < i <= warmups + len(frame):
                rows.append(row)
                elapsed.append(wall_us)
            if i > warmups + len(frame) and (row[1] != 4 or row[4] != 0):
                raise ValueError("Flat or clipped signal was not rejected by the MCU")
    return np.array(rows), elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", required=True)
    p.add_argument("--elf", type=Path, default=FW / "proj_cm55/build/APP_KIT_PSE84_AI/Release/proj_cm55.elf")
    p.add_argument("--per-class", type=int, default=64)
    p.add_argument("--output", type=Path, default=OUT / "target_benchmark.json")
    args = p.parse_args()
    if args.per_class <= 0:
        p.error("--per-class must be positive")
    warmups = 8
    torch.set_num_threads(1)
    with np.load(HERE / "data/test.npz") as data:
        rng = np.random.default_rng(20261111)
        indices = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(data["y"] == i), size=args.per_class, replace=False)
            for i in range(len(CLASSES))
        ]))
        raw, rr = data["raw"][indices], data["rr"][indices].astype(np.uint16)

    dll = bind_native()
    pc_preprocess, pc_inference = [], []
    input_c = np.empty((WINDOW, 3), dtype=np.float32)
    output = np.empty((len(raw), len(CLASSES)), dtype=np.float32)
    for i in range(-warmups, len(raw)):
        at = max(i, 0)
        started = perf_counter_ns()
        status = dll.ecg_host_prepare(raw[at], *rr[at], input_c)
        prepared = perf_counter_ns()
        dll.ECGC_compute(input_c, output[at])
        finished = perf_counter_ns()
        if status != 1:
            raise ValueError(f"Rejected ECG at {at}")
        if i >= 0:
            pc_preprocess.append((prepared - started) / 1000)
            pc_inference.append((finished - prepared) / 1000)

    expected = predictions(load_model(OUT / "compact.pth"), torch.from_numpy(model_input(raw, rr)))
    np.testing.assert_allclose(output, expected, atol=1e-4, rtol=1e-4)
    classes = expected.argmax(1)
    np.testing.assert_array_equal(output.argmax(1), classes)
    values, uart_us = target(args.port, raw, rr, warmups)
    np.testing.assert_array_equal(values[:, 1], classes)
    mem = elf_memory(args.elf)
    result = {"samples": len(raw), "warmups": warmups,
              "pc_processor": platform.processor(), "pc_threads": 1, "pc_compiler": subprocess.check_output(
                  ["gcc", "-dumpfullversion"], text=True).strip(), "pc_preprocess": duration(pc_preprocess),
              "pc_inference": duration(pc_inference), "pc_pytorch_max_abs_logit_error": float(np.abs(output - expected).max()),
              "same_class_count_pc_mcu_pytorch": len(classes), "mcu_core_hz": int(values[0, 9]),
              "mcu_preprocess": duration(values[:, 3]), "mcu_inference": duration(values[:, 4]),
              "mcu_workspace_bytes": int(values[:, 6].max()), "mcu_elf": mem,
              "mcu_heap_break_bytes": int(values[:, 7].max()), "mcu_stack_watermark_bytes": int(values[:, 8].max()),
              "mcu_peak_ram_bound_bytes": mem["static_ram_bytes"] + int(values[:, 7].max()) + int(values[:, 8].max()),
              "uart_round_trip": duration(uart_us), "mcu_unusable_probes": 2,
              "energy_measured": False, "npu": False}
    result["scope"] = f"{len(raw)} balanced historical-test windows; {warmups} warmups; native float32 C; inference excludes normalization and UART"
    result["parameters"] = 7984
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
