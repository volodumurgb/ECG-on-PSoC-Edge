"""Replay a labeled MIT-BIH record through compact streaming firmware over UART."""

import argparse
import json
from pathlib import Path
import re
import sys
from time import monotonic, sleep

import numpy as np
import serial

from model import CLASSES, FS, SYMBOLS, WINDOW
from prepare import read_record

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qrs"))
from compare import detection_score, match


def replay(port, signal, speed):
    dev = serial.Serial(None, 115200, timeout=0, write_timeout=2)
    dev.dtr = dev.rts = False
    dev.port = port
    peaks, beats, hrv = [], {}, []
    pending = bytearray()

    def receive():
        pending.extend(dev.read(dev.in_waiting))
        while b"\r\n" in pending:
            line, _, tail = pending.partition(b"\r\n")
            pending[:] = tail
            values = re.fullmatch(rb"(PEAK|HRV|BEAT):([0-9]+)(?:,([0-9]+))?", line)
            if values is None:
                raise ValueError(f"Unexpected UART line: {line!r}")
            kind, first, second = values.groups()
            if kind == b"PEAK" and second is None:
                peaks.append(int(first))
            elif kind == b"HRV" and second is None:
                hrv.append(int(first))
            elif kind == b"BEAT" and second is not None:
                peak, cls = int(first), int(second)
                if peak in beats or cls > len(CLASSES):
                    raise ValueError(f"Duplicate peak or invalid class: {line!r}")
                beats[peak] = cls
            else:
                raise ValueError(f"Malformed event: {line!r}")
        if len(pending) > 100:
            raise ValueError("UART response exceeds protocol limit")

    with dev:
        dev.reset_input_buffer()
        started = monotonic()
        for first in range(0, len(signal), 16):
            delay = started + first / (FS * speed) - monotonic()
            if delay > 0:
                sleep(delay)
            block = signal[first:first + 16].astype("<i2").tobytes()
            if dev.write(block) != len(block):
                raise IOError("Partial UART write")
            receive()
        tx_elapsed = monotonic() - started
        deadline = monotonic() + 0.85
        while monotonic() < deadline:
            receive()
            sleep(0.005)
        if pending or not hrv or not peaks or not beats:
            raise ValueError("Streaming firmware did not send complete HRV, PEAK and BEAT messages")
    if len(peaks) != len(hrv) or not set(beats).issubset(peaks):
        raise ValueError("Peak, beat and HRV messages disagree")
    return np.unique(peaks), beats, hrv, tx_elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--record", required=True)
    p.add_argument("--port", required=True)
    p.add_argument("--seconds", type=int, default=90)
    p.add_argument("--speed", type=float, default=1.0, help="Transport pacing multiplier; ECG remains 200 Hz")
    p.add_argument("--detector", required=True, choices=("pan-tompkins", "hamilton"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.seconds < 5 or not 0 < args.speed <= 10:
        p.error("Use at least 5 seconds with transport pacing in (0, 10]")
    signal, refs, symbols = read_record(args.data_dir, args.record)
    signal = signal[:args.seconds * FS]
    keep = refs < len(signal)
    refs, symbols = refs[keep], symbols[keep]
    peaks, beats, hrv, elapsed = replay(args.port, signal, args.speed)
    pairs = match(refs, peaks, 30)
    reference_index, detection_index = pairs.T
    conf = np.zeros((len(CLASSES), len(CLASSES) + 1), dtype=int)
    for i, j in zip(reference_index, detection_index):
        label = SYMBOLS.get(symbols[i])
        if label is not None and int(peaks[j]) in beats:
            conf[label, beats[int(peaks[j])]] += 1
    report = {"record": args.record, "qrs_detector": args.detector, "signal_seconds": len(signal) / FS,
              "requested_uart_speed_multiplier": args.speed, "uart_tx_elapsed_s": elapsed,
              "observed_tx_samples_per_s": len(signal) / elapsed,
              "qrs_150ms": detection_score(len(refs), len(peaks), peaks[detection_index] - refs[reference_index]),
              "beat_replies": len(beats), "hrv_replies": len(hrv), "hrv_last_rmssd_ms": hrv[-1] * 5,
              "class_order": list(CLASSES), "class_replies": {label: list(beats.values()).count(i)
                                                           for i, label in enumerate((*CLASSES, "unusable"))},
              "matched_confusion_cols_nsvb_unusable": conf.tolist(),
              "reference_eligible_for_classification": {
                  c: sum(SYMBOLS.get(s) == i for p, s in zip(refs, symbols) if WINDOW // 2 <= p <= len(signal) - WINDOW // 2)
                  for i, c in enumerate(CLASSES)},
              "uart_errors": 0}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
