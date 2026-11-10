#!/usr/bin/env python3
"""Raw int16 LE UART transport and collection of MCU metric replies.

Requires Python >= 3.9: python -m pip install pyserial pandas
Run: python pc_to_mcu_pipeline.py --port COM4 --sample-rate 250
Optional input: --input ecg_int16_le.bin (headerless signed int16 LE).

UART: 115200 baud by default, 8N1, no flow control, markers, or CRC.
Reset/initialize the MCU before starting a NEW stream at a sample boundary.
Replies: UTF-8 text lines terminated by CRLF, e.g. HRV:45.2 or QRS:150.
After TX completes, RX keeps listening until Ctrl+C. At shutdown, results are
saved to edge_hrv_results.csv in the working directory. Timestamps are UTC.
No algorithm logic is changed or implemented here.

API references:
https://pyserial.readthedocs.io/en/latest/pyserial_api.html
https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread
https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
"""

import argparse
import asyncio
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time

import pandas as pd
import serial


MCU_RING_SAMPLES = 4096
MAX_CHUNK_SAMPLES = MCU_RING_SAMPLES // 16
READ_TIMEOUT = 0.05
WRITE_TIMEOUT = 1.0
MAX_RX_BYTES = 4096
MAX_LINE_BYTES = 1024
RESULTS_PATH = Path("edge_hrv_results.csv")
RESULT_COLUMNS = ("received_at", "metric", "value")


def parse_response(line: bytes, received_at: datetime):
    """Parse one complete MCU line; return None for malformed replies."""
    try:
        text = line.decode("utf-8").strip(" \t\r\n\x00")
    except UnicodeDecodeError:
        return None  # Never remove corrupt bytes from a numeric value.

    metric, separator, raw_value = text.partition(":")
    metric = metric.strip().upper()
    raw_value = raw_value.strip()
    if not separator or not re.fullmatch(r"[A-Z][A-Z0-9_]*", metric):
        return None
    if not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?",
        raw_value,
    ):
        return None

    if re.fullmatch(r"[+-]?[0-9]+", raw_value):
        value = int(raw_value)  # Preserve integer QRS indices exactly.
    else:
        value = float(raw_value)
        if not math.isfinite(value):
            return None

    return {
        "received_at": received_at.isoformat(timespec="milliseconds"),
        "metric": metric,
        "value": value,
    }


class ResultsCollector:
    """One RX worker owns the parser/DataFrame; save only after RX stops."""

    def __init__(self):
        self.frame = pd.DataFrame(columns=RESULT_COLUMNS, dtype=object)
        self.pending = bytearray()
        self.discarding_long_line = False
        self.invalid_lines = 0

    def feed(self, received: bytes, received_at: datetime) -> None:
        self.pending.extend(received)
        while True:
            end = self.pending.find(b"\r\n")
            if end < 0:
                payload_length = len(self.pending) - self.pending.endswith(b"\r")
                if self.discarding_long_line or payload_length > MAX_LINE_BYTES:
                    if not self.discarding_long_line:
                        self.invalid_lines += 1
                    self.discarding_long_line = True
                    # Retain CR so a delimiter split across reads still works.
                    last_cr = self.pending.endswith(b"\r")
                    self.pending.clear()
                    if last_cr:
                        self.pending.append(13)
                return

            line = bytes(self.pending[:end])
            del self.pending[: end + 2]
            if self.discarding_long_line:
                self.discarding_long_line = False
                continue
            if not line.strip(b" \t\r\n\x00"):
                continue
            if len(line) > MAX_LINE_BYTES:
                self.invalid_lines += 1
                continue

            record = parse_response(line, received_at)
            if record is None:
                self.invalid_lines += 1
                continue

            row = len(self.frame)
            # Object columns preserve mixed int/float values without rounding
            # large QRS indices into a floating-point representation.
            for column in RESULT_COLUMNS:
                self.frame.loc[row, column] = record[column]


def save_results(results: ResultsCollector, destination: Path) -> None:
    """Write a complete CSV before replacing the previous session's file."""
    destination = destination.resolve()
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", delete=False,
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp",
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            results.frame.to_csv(temporary, index=False)
            temporary.flush()
            os.fsync(temporary.fileno())
        except Exception as error:
            raise OSError(f"CSV write failed; temporary file: {temporary_path}") from error

    try:
        os.replace(temporary_path, destination)
    except OSError as error:
        # Keep the completed temporary CSV for recovery, e.g. if Excel has
        # locked the destination. The previous CSV is left intact.
        raise OSError(f"CSV replacement failed; results retained at {temporary_path}") from error


def read_and_collect(port: serial.Serial, results: ResultsCollector) -> bytes:
    received = read_available(port)
    if received:
        results.feed(received, datetime.now(timezone.utc))
    return received


def generate_test_data(sample_count: int) -> bytes:
    """Fixed transport fixture, not an ECG detector or a physiological model."""
    pattern = (0, 100, 250, 100, 0, -100, 1500, -400, 0, 50, 0, -50)
    samples = [pattern[i % len(pattern)] for i in range(sample_count)]
    return struct.pack(f"<{sample_count}h", *samples)


async def serial_call(function, *args):
    """Run blocking pyserial I/O off the event loop.

    Wait for an in-flight worker on cancellation, so cleanup never closes the
    port while that worker still uses it. Reads/writes have finite timeouts.
    """
    worker = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # gather() and session cleanup can both cancel this task. Shield on
        # every wait so repeated cancellation cannot abandon a live worker.
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()  # Retrieve any error from the interrupted I/O.
        raise


def write_all(port: serial.Serial, payload: memoryview) -> None:
    """One writer only. Continue partial writes without duplicating bytes."""
    offset = 0
    deadline = time.monotonic() + WRITE_TIMEOUT
    while offset < len(payload):
        if time.monotonic() >= deadline:
            raise serial.SerialTimeoutException("Chunk write deadline exceeded")
        written = port.write(payload[offset:])
        if written is None or written <= 0:
            raise serial.SerialTimeoutException("UART write made no progress")
        offset += written
    # On timeout, the accepted byte count may be unknown: fail the stream.
    # Never retry the entire chunk or attempt to guess int16 alignment.


def read_available(port: serial.Serial) -> bytes:
    # in_waiting may perform driver I/O too, so keep it inside the worker.
    size = min(MAX_RX_BYTES, max(1, port.in_waiting))
    return port.read(size)


async def receive_loop(port: serial.Serial, results: ResultsCollector) -> None:
    """Buffer fragmented CRLF lines and collect metrics alongside raw logging."""
    while True:
        # Collect inside the RX worker so a read finishing during cancellation
        # still contributes its completed lines before CSV saving begins.
        received = await serial_call(read_and_collect, port, results)
        if received:
            # repr preserves arbitrary bytes, including partial text sequences.
            # Console output also runs off the event loop.
            await asyncio.to_thread(
                print, f"RX [{len(received)} bytes]: {received!r}", flush=True
            )


async def send_loop(
    port: serial.Serial,
    data: bytes,
    sample_rate: float,
    chunk_samples: int,
    start_delay: float = 0.0,
) -> None:
    await asyncio.sleep(start_delay)
    loop = asyncio.get_running_loop()
    view = memoryview(data)
    chunk_bytes = chunk_samples * 2
    for offset in range(0, len(view), chunk_bytes):
        chunk = view[offset : offset + chunk_bytes]
        started = loop.time()
        await serial_call(write_all, port, chunk)

        # Pace every chunk, including the final one. No accumulated deadlines
        # or catch-up bursts after a delay. Each UART byte is 10 bits in 8N1;
        # each sample is 20 bits. This is open-loop pacing, not an MCU ACK.
        # The MCU must keep draining its ring; pauses alone cannot guarantee
        # lossless transport if its consumer stalls indefinitely.
        period = (len(chunk) // 2) / sample_rate
        await asyncio.sleep(max(0.0, period - (loop.time() - started)))

    await asyncio.to_thread(
        print,
        f"TX complete: {len(data) // 2} samples, {len(data)} bytes. "
        "Listening for MCU replies; Ctrl+C to exit.",
        flush=True,
    )


async def run(args: argparse.Namespace, data: bytes, results: ResultsCollector) -> None:
    # Set control lines before opening; avoid intentionally resetting the board
    # with DTR. Some adapters still toggle lines during open at driver level.
    port = serial.Serial(
        port=None,
        baudrate=args.baud,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=READ_TIMEOUT,
        write_timeout=WRITE_TIMEOUT,
        xonxoff=False,
        rtscts=False,
        dsrdtr=False,
    )
    port.dtr = False
    port.rts = False
    port.port = args.port
    tasks = []
    try:
        await serial_call(port.open)
        # RX starts immediately, including during MCU startup delay.
        tasks.append(asyncio.create_task(receive_loop(port, results), name="uart_rx"))
        tasks.append(
            asyncio.create_task(
                send_loop(port, data, args.sample_rate, args.chunk_samples,
                          args.start_delay),
                name="uart_tx",
            )
        )
        # A failure in either direction ends the session; normal TX completion
        # leaves RX running. No resets, retries, or automatic stream restarts.
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if port.is_open:
            # Workers have finished. Discard queued TX on termination rather
            # than flushing it with an unbounded blocking flush().
            try:
                await serial_call(port.reset_output_buffer)
            finally:
                await serial_call(port.close)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="COM4 or /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--sample-rate", type=float, default=250.0,
                        help="Transmission rate in samples/second (default: 250)")
    parser.add_argument("--chunk-samples", type=int, default=32,
                        help=f"Samples per write: 1..{MAX_CHUNK_SAMPLES} (default: 32)")
    parser.add_argument("--samples", type=int, default=2500,
                        help="Generated test sample count; ignored with --input")
    parser.add_argument("--input", type=Path,
                        help="Headerless signed int16 Little-Endian binary file")
    parser.add_argument("--start-delay", type=float, default=2.0,
                        help="Wait after opening before TX, in seconds (default: 2)")
    args = parser.parse_args()
    if args.baud <= 0:
        parser.error("--baud must be positive")
    if not math.isfinite(args.sample_rate) or args.sample_rate <= 0:
        parser.error("--sample-rate must be finite and positive")
    if args.sample_rate > args.baud / 20 * 0.8:
        parser.error("--sample-rate must fit 80% of the 8N1 int16 UART capacity")
    if not 1 <= args.chunk_samples <= MAX_CHUNK_SAMPLES:
        parser.error(f"--chunk-samples must be 1..{MAX_CHUNK_SAMPLES}")
    if not math.isfinite(args.start_delay) or args.start_delay < 0:
        parser.error("--start-delay must be finite and nonnegative")
    if args.input is None and args.samples <= 0:
        parser.error("--samples must be positive")
    return args


def main() -> int:
    args = parse_arguments()
    results = None
    exit_code = 0
    try:
        data = args.input.read_bytes() if args.input else generate_test_data(args.samples)
        if not data or len(data) % 2:
            raise ValueError("Input must contain a nonempty whole number of int16 samples")
        results = ResultsCollector()
        asyncio.run(run(args, data, results))
    except KeyboardInterrupt:
        pass
    except (serial.SerialException, OSError, ValueError) as error:
        print(f"Transport error: {error}", file=sys.stderr)
        print("Stop the sender and reset the MCU before restarting the stream.",
              file=sys.stderr)
        exit_code = 1
    finally:
        # asyncio.run has completed port/task cleanup, including in-flight RX.
        # Save synchronously here so normal Ctrl+C cancellation cannot cancel
        # the CSV operation. A partial line without CRLF is not a result.
        if results is not None:
            try:
                save_results(results, RESULTS_PATH)
                print(f"Saved {len(results.frame)} results to {RESULTS_PATH.resolve()}")
                if results.invalid_lines or results.pending or results.discarding_long_line:
                    print(
                        f"Skipped {results.invalid_lines} invalid lines; "
                        f"unfinished reply: {bool(results.pending) or results.discarding_long_line}.",
                        file=sys.stderr,
                    )
            except OSError as error:
                print(f"CSV save error: {error}", file=sys.stderr)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
