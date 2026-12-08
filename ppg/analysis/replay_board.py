"""Replay PPG over UART to a board running PPG_MODE=1 and compare with the PC build.

    python analysis/replay_board.py --port COM3 --out results/board
Records are concatenated into one stream; the board is reset once before it starts.
"""
import argparse
import json
import pathlib
import re
import sys
import time

import numpy as np
import serial

import common as c

sys.path.append(str(c.ROOT.parent / "ecg" / "research" / "beat_classifier"))
from replay_database import find_openocd, reset_board  # noqa: E402  (existing ECG tooling)


def replay(port, x, speed):
    peaks, status, pending = [], [], bytearray()
    new_peaks = []  # peaks printed since the previous status line
    with serial.Serial(port, 115200, timeout=0, write_timeout=5) as device:
        reset_board(find_openocd())
        device.reset_input_buffer()
        started = time.monotonic()
        quiet_since = None
        first = 0
        while True:
            if first < len(x):
                delay = started + first / (c.FS * speed) - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                block = x[first:first + 32].tobytes()
                if device.write(block) != len(block):
                    raise IOError("partial UART write")
                first += 32
            elif quiet_since is None:
                device.flush()
                quiet_since = time.monotonic()
            data = device.read(device.in_waiting)
            pending.extend(data)
            if data and quiet_since is not None:
                quiet_since = time.monotonic()
            while b"\r\n" in pending:
                line, _, rest = pending.partition(b"\r\n")
                pending = bytearray(rest)
                if m := re.fullmatch(rb"PPG_PEAK:(\d+)", line):
                    peaks.append(int(m[1]))
                    new_peaks.append(int(m[1]))
                elif m := re.fullmatch(rb"PPG_HR:(\d+),(\d+),(\d+)", line):
                    status.append((*map(int, m.groups()), new_peaks))
                    new_peaks = []
                else:
                    raise ValueError(f"unexpected UART line: {line!r}")
            if quiet_since is not None and time.monotonic() - quiet_since > 1.5:
                return peaks, status, time.monotonic() - started - 1.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(c.TEST))
    parser.add_argument("--channel", default="pleth_3")
    parser.add_argument("--speed", type=float, default=40.0)
    parser.add_argument("--seconds", type=float, help="truncate the concatenated stream")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    x = np.concatenate([c.load(s, a)[0][args.channel] for s in args.subjects for a in c.ACTIVITIES])
    if args.seconds:
        x = x[:int(args.seconds * c.FS)]
    host = c.run_c_table(c.build_host(), x, flush=False)
    peaks, status, elapsed = replay(args.port, x, args.speed)
    host_peaks = host[:, 0].astype(int).tolist()
    # board reports HR x10 and regularity % once per window; the host prints them per peak
    expected = {int(p): (h, q) for p, h, q in host}
    mismatched_status = compared = 0
    for hr10, regularity, _, new in status:
        for peak in new[-1:]:
            if peak in expected:
                compared += 1
                hr, share = expected[peak]
                mismatched_status += abs(hr - hr10 / 10) > 0.11 or abs(100 * share - regularity) > 1
    window, hop = 6 * c.FS + 1, 3 * c.FS
    cycles = np.array([s[2] for s in status])
    result = dict(
        channel=args.channel, subjects=args.subjects, samples=len(x), signal_s=len(x) / c.FS,
        requested_speed=args.speed, achieved_speed=len(x) / c.FS / elapsed,
        windows=len(status), expected_windows=(len(x) - window) // hop + 1,
        board_peaks=len(peaks), host_peaks=len(host_peaks), identical_peaks=peaks == host_peaks,
        differing_peaks=len(set(peaks) ^ set(host_peaks)),
        compared_status=compared, mismatched_status=int(mismatched_status),
        cycles_median=float(np.median(cycles)), cycles_max=int(cycles.max()))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    (out / "board_events.json").write_text(json.dumps({"peaks": peaks, "status": status}))
    print(json.dumps(result, indent=2))
    if (not result["identical_peaks"] or result["mismatched_status"]
            or result["windows"] != result["expected_windows"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
