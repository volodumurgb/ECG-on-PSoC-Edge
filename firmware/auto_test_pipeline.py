#!/usr/bin/env python3
"""Hardware test. PASS=0, FAIL=1, configuration/port unavailable=2.

Uses the existing TX and RX worker helpers without modifying their pacing.
First HRV deadline 20 s; RX silence deadline 5 s thereafter; total deadline
duration + startup + 10 s. Cleanup waits for bounded pyserial workers.
Synthetic alternating RR=190/210 samples at 200 Hz: RMSSD=20 samples=100 ms.
Initial zero HRV is allowed while the unchanged detector learns >=32 RR pairs.
--self-test checks only framing/fixture; never reports a hardware PASS.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import math
import re
import struct
import sys
import time
from pathlib import Path
import serial
from serial.tools import list_ports
import pc_to_mcu_pipeline as transport

FS = 200
HRV_PATTERN = re.compile(rb"HRV:(-?[0-9]+)\r\n")

def synthetic_ecg(duration=90.0):
    count = math.ceil(duration * FS / 256) * 256
    samples = [0.0] * count
    peaks, peak, beat = [], FS, 0
    while peak < count - 100:
        peaks.append(peak)
        # P, Q, R, S, T: offsets and widths in samples (not a new detector).
        for center, amplitude, width in ((-38, 900, 7), (-5, -1800, 2),
                                         (0, 16000, 2), (6, -4000, 2),
                                         (48, 1800, 10)):
            for delta in range(-4 * width, 4 * width + 1):
                index = peak + center + delta
                if 0 <= index < count:
                    samples[index] += amplitude * math.exp(-0.5 * (delta / width)**2)
        peak += 190 if beat % 2 == 0 else 210
        beat += 1
    raw = [max(-32768, min(32767, round(value))) for value in samples]
    rr = [b - a for a, b in zip(peaks, peaks[1:])]
    rmssd = math.sqrt(sum((b-a)**2 for a,b in zip(rr, rr[1:])) / (len(rr)-1))
    return struct.pack(f"<{count}h", *raw), rmssd

class StrictCollector(transport.ResultsCollector):
    def __init__(self):
        super().__init__()
        self.raw_pending = bytearray()
        self.hrv = []
        self.cnn = []
        self.last_hrv = None
        self.protocol_error = None

    def feed(self, received, received_at):
        super().feed(received, received_at)
        self.raw_pending.extend(received)
        while (end := self.raw_pending.find(b"\r\n")) >= 0:
            line = bytes(self.raw_pending[:end + 2])
            del self.raw_pending[:end + 2]
            if HRV_PATTERN.fullmatch(line):
                value = int(line[4:-2])
                if value < 0:
                    self.protocol_error = f"Negative HRV: {line!r}"
                self.hrv.append(value)
                self.last_hrv = time.monotonic()
            elif line.startswith(b"CNN:") and re.fullmatch(rb"CNN:[01]\r\n", line):
                self.cnn.append(int(line[4:-2]))
            else:
                self.protocol_error = f"Unexpected/malformed reply: {line!r}"
        if len(self.raw_pending) > transport.MAX_LINE_BYTES:
            self.protocol_error = "Overlong or unterminated MCU reply"
            self.raw_pending.clear()

async def hardware_test(args, data, expected):
    results = StrictCollector()
    port = serial.Serial(None, args.baud, timeout=transport.READ_TIMEOUT,
                         write_timeout=transport.WRITE_TIMEOUT)
    port.dtr = port.rts = False
    port.port = args.port
    tasks = []
    try:
        await transport.serial_call(port.open)
        tasks = [asyncio.create_task(transport.receive_loop(port, results)),
                 asyncio.create_task(transport.send_loop(port, data, FS, 256,
                                                        args.start_delay))]
        started = time.monotonic()
        deadline = started + args.start_delay + len(data)/2/FS + args.tail_timeout + 10
        tx_finished_at = None
        while True:
            now = time.monotonic()
            for task in tasks:
                if task.done() and not task.cancelled() and task.exception():
                    raise task.exception()
            if results.protocol_error:
                raise AssertionError(results.protocol_error)
            if results.last_hrv is None:
                if now - started > args.start_delay + args.first_timeout:
                    raise TimeoutError("No HRV reply before first-response deadline")
            elif not tasks[1].done() and now - results.last_hrv > args.silence_timeout:
                raise TimeoutError("MCU HRV replies stopped during TX")
            if now > deadline:
                raise TimeoutError("Total test deadline exceeded")
            if tasks[1].done():
                if tx_finished_at is None: tx_finished_at = now
                if now - tx_finished_at >= args.tail_timeout: break
            await asyncio.sleep(0.05)
    finally:
        for task in tasks: task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if port.is_open:
            try: await transport.serial_call(port.reset_output_buffer)
            finally: await transport.serial_call(port.close)
    if results.protocol_error: raise AssertionError(results.protocol_error)
    if results.raw_pending: raise AssertionError("Incomplete reply at test end")
    nonzero = [value for value in results.hrv if value > 0]
    if not nonzero: raise AssertionError("No nonzero HRV after warm-up")
    # Detector timing may differ by a few samples; check final stabilized values.
    tail = nonzero[-5:]
    if any(abs(value - expected) > args.tolerance for value in tail):
        raise AssertionError(f"HRV tail {tail}; expected {expected:g} +/- {args.tolerance}")
    if args.require_cnn and not results.cnn:
        raise AssertionError("No CNN classification received from CM55")
    return len(results.hrv), tail, len(results.cnn)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Autodetect one USB serial adapter if omitted")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--start-delay", type=float, default=2)
    parser.add_argument("--first-timeout", type=float, default=20)
    parser.add_argument("--silence-timeout", type=float, default=5)
    parser.add_argument("--tail-timeout", type=float, default=5)
    parser.add_argument("--tolerance", type=float, default=5)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--require-cnn", action="store_true")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in
               (args.duration, args.first_timeout, args.silence_timeout,
                args.tail_timeout)) or args.duration < 60 or args.start_delay < 0 or \
                not math.isfinite(args.start_delay) or args.tolerance < 0 or \
                not math.isfinite(args.tolerance) or args.baud < FS*20:
        print("FAIL: invalid configuration (duration must be >=60 seconds)", file=sys.stderr)
        return 2
    data, expected = synthetic_ecg(args.duration)
    if args.self_test:
        collector = StrictCollector()
        for piece in (b"HRV:0\r", b"\nHRV:20\r\nCNN:1\r\n"):
            collector.feed(piece, datetime.now(timezone.utc))
        assert collector.hrv == [0, 20] and collector.protocol_error is None
        collector.feed(b"HRV: 20\r\n", datetime.now(timezone.utc))
        assert collector.protocol_error is not None and expected == 20
        print(f"HOST_CHECK_OK: {len(data)//2} samples; fixture RMSSD=20 samples (100 ms); hardware not tested")
        return 0
    if args.port is None:
        candidates = [p.device for p in list_ports.comports() if p.vid is not None]
        if len(candidates) != 1:
            print(f"FAIL: expected one USB UART, found {candidates}; use --port", file=sys.stderr)
            return 2
        args.port = candidates[0]
    try:
        count, tail, cnn = asyncio.run(hardware_test(args, data, expected))
        print(f"PASS: port={args.port}, HRV replies={count}, tail={tail}, expected={expected:g} samples, CNN replies={cnn}")
        return 0
    except KeyboardInterrupt:
        print("FAIL: test interrupted", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
