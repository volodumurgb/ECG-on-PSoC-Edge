"""Everything that is not GUI: databases, board protocol, devices, scoring and the worker thread."""
import json
import pathlib
import queue
import random
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
FIRMWARE = {mode: HERE / "firmware" / f"{mode}.hex" for mode in ("ecg", "ppg")}
OPENOCD_DIR = PROJECT / "ecg" / "firmware"  # holds openocd.tcl and the BSP
PPG_CODE = PROJECT / "ppg" / "analysis"
ECG_CODE = PROJECT / "ecg" / "research" / "beat_classifier"
# PPG first: both folders contain an "evaluate" module and wrist.py needs the PPG one.
sys.path[:0] = [str(PPG_CODE)]
sys.path.append(str(ECG_CODE))

import common  # noqa: E402  (ppg/analysis: beat matching, PTT loader)

PRESETS = {
    "MIT-BIH Arrhythmia (ECG)": PROJECT / "data" / "mit-bih-arrhythmia",
    "Pulse Transit Time (finger PPG)": PROJECT / "data" / "ptt",
    "Wrist PPG During Exercise": PROJECT / "data" / "wrist",
}
MAX_SPEED = {"ecg": 20.0, "ppg": 40.0}
# name -> number of integer fields; formats come from the two firmware modes
FIELDS = {"PEAK": 1, "HRV": 1, "BEAT": 2, "QUALITY": 2, "QUALITY_INTERVAL": 2, "ERR": 1,
          "PPG_PEAK": 1, "PPG_HR": 3}
LINE = re.compile(rb"([A-Z_]+):(-?\d{1,20}(?:,-?\d{1,20})*)")
MAX_LINE = 200
PPG_WINDOW, PPG_HOP = 601, 300  # samples; must match ppg_beat.h
PPG_MIN_REGULARITY = 88  # percent; the project's 0.875 gate as the firmware rounds it


# ---------------------------------------------------------------- databases

def open_database(path):
    """Recognise a folder of WFDB records. Raises ValueError with a message for the user."""
    import wfdb
    path = pathlib.Path(path)
    if not path.is_dir():
        raise ValueError(f"Not a folder: {path}")
    names = sorted(p.stem for p in path.glob("*.hea")
                   if p.with_suffix(".dat").is_file() and p.with_suffix(".atr").is_file())
    if not names:
        raise ValueError("No WFDB records (.hea + .dat + .atr) in this folder")
    records, skipped, kinds, seconds, beats = [], [], set(), 0.0, 0
    for name in names:
        try:
            header = wfdb.rdheader(str(path / name))
            signals = header.sig_name
            kind = ("mitbih" if "MLII" in signals and header.fs == 360 else
                    "ptt" if "pleth_3" in signals and re.fullmatch(r"s\d+_[a-z]+", name) else
                    "wrist" if "wrist_ppg" in signals else None)
            if kind is None:
                skipped.append(name)
                continue
            beats += len(wfdb.rdann(str(path / name), "atr").sample)
        except Exception as error:  # a damaged file must not take down the whole database
            skipped.append(f"{name} ({error})")
            continue
        kinds.add(kind)
        records.append(name)
        seconds += header.sig_len / header.fs
    if len(kinds) != 1:
        raise ValueError("No supported records (MIT-BIH MLII, PTT-PPG or wrist PPG)" if not kinds
                         else f"Folder mixes record types: {sorted(kinds)}")
    kind = kinds.pop()
    return dict(path=path, kind=kind, mode="ecg" if kind == "mitbih" else "ppg", records=records,
                skipped=skipped, seconds=seconds, annotations=beats)


def load_record(database, name, channel="pleth_3"):
    """One record exactly as the existing project scripts prepare it for the board."""
    path, kind = database["path"], database["kind"]
    symbols = None
    if kind == "mitbih":
        from prepare import read_record  # existing ECG preparation (imports torch)
        signal, peaks, symbols = read_record(path, name)
        fs, refs = 200, peaks / 200
    elif kind == "ptt":
        common.DATA = path
        subject, activity = name[1:].split("_", 1)
        signals, refs, _ = common.load(int(subject), activity)
        signal, fs = signals[channel], common.FS
    else:
        import wrist
        wrist.DATA = path
        signal, refs, _ = wrist.load(name)
        fs = common.FS
    return dict(name=name, kind=kind, mode=database["mode"], fs=fs, signal=np.asarray(signal, "<i2"),
                refs=np.asarray(refs, float), symbols=None if symbols is None else list(map(str, symbols)))


# ---------------------------------------------------------------- AI beat verdicts (ECG CNN)

AI_CLASSES = ("N", "S", "V", "B")  # firmware class 0..3; 4 means the beat was rejected
AI_SYMBOLS = {s: c for c, group in zip(AI_CLASSES, ("Nej", "AaJS", "VE", "LR")) for s in group}  # model.py
AI_PROVENANCE = ECG_CODE / "artifacts" / "v2" / "dataset_provenance.json"


def model_data_split(name):
    """How the CNN met this record before: its score on training records is optimistic."""
    try:
        splits = json.loads(AI_PROVENANCE.read_text(encoding="utf-8"))["splits"]
        for split, text in (("train", "training record (the model trained on it: score is optimistic)"),
                            ("validation", "validation record (used to choose the model)"),
                            ("test", "test record (unseen in training, but used during earlier development)")):
            if name in splits[split]["records"]:
                return text
    except (OSError, ValueError, KeyError):
        return "unknown (model provenance file not readable)"
    return "not part of the model's data split"


def ai_report(record, replies):
    """Compare the CNN's {beat sample index: class id} with the database labels; None for PPG."""
    if record["mode"] != "ecg":
        return None
    fs, refs, symbols = record["fs"], record["refs"], record.get("symbols")
    indexes = sorted(replies)
    times = np.array(indexes, float) / fs
    pairs = {d: r for r, d in common.match(refs, times)} if len(times) and len(refs) else {}
    beats = []
    for number, index in enumerate(indexes):
        ai = AI_CLASSES[replies[index]] if replies[index] < 4 else "rejected"
        symbol = symbols[pairs[number]] if symbols and number in pairs else ""
        database = ("no beat" if number not in pairs else
                    "unlabelled" if not symbols else AI_SYMBOLS.get(symbol, "other"))
        outcome = ("rejected" if ai == "rejected" else
                   "not comparable" if database in ("other", "unlabelled") else
                   "agrees" if ai == database else "differs")
        beats.append(dict(time=index / fs, ai=ai, database=database, symbol=symbol, outcome=outcome))
    compared = [b for b in beats if b["outcome"] in ("agrees", "differs")]
    agreed = sum(b["outcome"] == "agrees" for b in compared)
    abnormal = [b for b in compared if b["database"] in AI_CLASSES[1:]]
    counts = ", ".join(f"{c} {n}" for c in AI_CLASSES[1:] if (n := sum(b["ai"] == c for b in beats)))
    return dict(beats=beats, abnormal=f"{counts or 'none'} of {len(beats)}",
                agreement=f"{agreed}/{len(compared)} ({agreed / len(compared):.0%})" if compared else "-",
                abnormal_checked=len(abnormal),
                abnormal_found=sum(b["outcome"] == "agrees" for b in abnormal),
                rejected=sum(b["ai"] == "rejected" for b in beats),
                data=model_data_split(record["name"]) if record.get("kind") == "mitbih" else "unknown")


def ai_columns(report):
    return dict(ai=report, ai_abnormal=report["abnormal"] if report else "-",
                ai_agreement=report["agreement"] if report else "-")


# ---------------------------------------------------------------- protocol and scoring

class LineBuffer:
    """Splits a byte stream into lines; over-long junk is returned once as a bad line."""

    def __init__(self):
        self.pending = bytearray()

    def feed(self, data):
        self.pending.extend(data)
        *lines, rest = self.pending.split(b"\n")
        self.pending = rest
        if len(rest) > MAX_LINE:
            lines.append(rest)
            self.pending = bytearray()
        return [bytes(line).rstrip(b"\r") for line in lines]


def parse_line(line):
    """(kind, [ints]) for a well-formed board message, else None."""
    found = LINE.fullmatch(line)
    if not found:
        return None
    kind = found[1].decode()
    values = [int(v) for v in found[2].split(b",")]
    return (kind, values) if FIELDS.get(kind) == len(values) else None


def heart_rate(times):
    """bpm from the last 8 plausible intervals; nan if fewer than 3."""
    intervals = np.diff(times[-9:])
    intervals = intervals[(intervals >= 0.3) & (intervals <= 2.0)]
    return float(60 / np.median(intervals)) if len(intervals) >= 3 else float("nan")


def score(record, peaks, sent, hr_pairs, errors, malformed, min_f1):
    """Compare board beats with annotations over the part the board has had a chance to report."""
    fs, mode = record["fs"], record["mode"]
    analysed = sent
    if mode == "ppg":
        analysed = 0 if sent < PPG_WINDOW else PPG_WINDOW + (sent - PPG_WINDOW) // PPG_HOP * PPG_HOP
    end = analysed / fs - 1.0  # beats in the last second may still be pending
    refs = record["refs"][record["refs"] < end]
    det = np.unique(peaks) / fs
    lag = common.align(refs, det) if mode == "ppg" and len(refs) and len(det) else 0.0
    det = det - lag
    det = det[(det >= -common.TOLERANCE) & (det < end)]
    matched = len(common.match(refs, det))
    se, ppv, f1 = common.scores(matched, len(refs), len(det))
    differences = [abs(a - b) for a, b in hr_pairs if a > 0 and np.isfinite(b)]
    if not len(refs):
        verdict = "NO DATA"
    else:
        verdict = "PASS" if f1 >= min_f1 and not errors and not malformed else "FAIL"
    return dict(record=record["name"], verdict=verdict, f1=f1, sensitivity=se, precision=ppv,
                reference=len(refs), detected=len(det), matched=matched, lag_s=float(lag),
                hr_mae=float(np.mean(differences)) if differences else float("nan"),
                board_errors=errors, malformed=malformed, seconds=sent / fs, min_f1=min_f1)


# ---------------------------------------------------------------- devices

class SerialDevice:
    def __init__(self, port, baud):
        import serial
        self.port = serial.Serial(None, baud, timeout=0, write_timeout=2)
        self.port.dtr = self.port.rts = False
        self.port.port = port
        self.port.open()
        self.name = f"{port} @ {baud}"

    def begin(self, record):
        pass

    def reset(self):
        from replay_database import find_openocd, reset_board  # existing ECG tooling
        tool = find_openocd()
        if tool is None:
            raise RuntimeError("Infineon OpenOCD not found; cannot reset the board")
        reset_board(tool)
        self.port.reset_input_buffer()

    def flash(self, image):
        from replay_database import find_openocd
        tool = find_openocd()
        if tool is None:
            raise RuntimeError("Infineon OpenOCD not found; install ModusToolbox Programming Tools")
        if not image.is_file():
            raise RuntimeError(f"Firmware image missing: {image} (see README.md)")
        # The same commands the ModusToolbox build runs. openocd.tcl cannot be used here: its
        # relative flash-loader path leaves external flash unknown and nothing gets written.
        config = OPENOCD_DIR / "bsps" / "TARGET_APP_KIT_PSE84_AI" / "config" / "GeneratedSource"
        commands = "; ".join((
            f"set QSPI_FLASHLOADER {{{(config / 'PSE84_SMIF.FLM').as_posix()}}}",
            "source [find interface/kitprog3.cfg]", "transport select swd",
            "source [find target/infineon/pse84xgxs2.cfg]", "init", "reset init", "adapter speed 12000",
            f"flash write_image erase {{{image.as_posix()}}}", f"verify_image {{{image.as_posix()}}}",
            "reset run", "shutdown"))
        done = subprocess.run(
            [str(tool), "-s", str(tool.parent.parent / "scripts"), "-s", str(config), "-c", commands],
            cwd=OPENOCD_DIR, capture_output=True, text=True, errors="replace", timeout=180)
        output = done.stderr + done.stdout
        if done.returncode or "verified" not in output or re.search(r"wrote 0 bytes", output):
            errors = [line for line in done.stderr.splitlines() if "Error" in line]
            raise RuntimeError("; ".join(errors[:3]) or f"OpenOCD exit code {done.returncode}")
        time.sleep(1.2)
        self.port.reset_input_buffer()

    def write(self, data):
        if self.port.write(data) != len(data):
            raise IOError("Partial UART write")

    def read(self):
        return self.port.read(self.port.in_waiting)

    def close(self):
        self.port.close()


class SimulatorDevice:
    """Fake board: reports the annotated beats with a delay. Tests the GUI, never the algorithm."""
    name = "SIMULATOR (results say nothing about the board)"

    def __init__(self, miss=0.01, seed=0):
        self.miss, self.random = miss, random.Random(seed)
        self.record = None
        self.reset()

    def begin(self, record):
        self.record = record

    def reset(self):
        self.count, self.next_beat, self.next_window, self.out = 0, 0, PPG_WINDOW, bytearray()
        self.beats = []

    def write(self, data):
        self.count += len(data) // 2
        r = self.record
        if r is None:
            return
        fs, delay = r["fs"], 0.4
        while self.next_beat < len(r["refs"]) and r["refs"][self.next_beat] + delay < self.count / fs:
            index = int(r["refs"][self.next_beat] * fs) + (int(0.3 * fs) if r["mode"] == "ppg" else 0)
            self.next_beat += 1
            if self.random.random() < self.miss:
                continue
            self.beats.append(index / fs)
            if r["mode"] == "ecg":
                rmssd = 4 + self.random.randrange(5)
                self.out += f"HRV:{rmssd}\r\nPEAK:{index}\r\nBEAT:{index},0\r\n".encode()
            else:
                self.out += f"PPG_PEAK:{index}\r\n".encode()
        while r["mode"] == "ppg" and self.count >= self.next_window:
            bpm = heart_rate(np.array(self.beats))
            self.out += f"PPG_HR:{0 if np.isnan(bpm) else round(bpm * 10)},100,62000\r\n".encode()
            self.next_window += PPG_HOP

    def read(self):
        data, self.out = bytes(self.out), bytearray()
        return data

    def close(self):
        pass


class ReplayDevice:
    """Plays the lines of a recorded session back at the same sample positions."""
    name = "session replay"

    def __init__(self, events):
        self.events = events
        self.reset()

    def begin(self, record):
        pass

    def reset(self):
        self.count, self.position = 0, 0

    def write(self, data):
        self.count += len(data) // 2

    def read(self):
        out = bytearray()
        while self.position < len(self.events) and self.events[self.position][0] <= self.count:
            out += self.events[self.position][1].encode("latin-1") + b"\r\n"
            self.position += 1
        return bytes(out)

    def close(self):
        pass


def load_session(path):
    """(record, events) from a recording made by this program."""
    try:
        with open(path, encoding="utf-8") as handle:
            head = json.loads(handle.readline())
            events = [(int(e["sent"]), str(e["line"])) for e in map(json.loads, handle)]
        if head["format"] != "board-session-1" or head["mode"] not in MAX_SPEED or head["fs"] <= 0:
            raise ValueError("unknown format")
        record = dict(name=str(head["name"]), mode=head["mode"], fs=int(head["fs"]),
                      kind=head.get("kind"), symbols=head.get("symbols"),
                      signal=np.asarray(head["signal"], "<i2"), refs=np.asarray(head["refs"], float))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"Not a readable session file: {error}") from error
    return record, events


# ---------------------------------------------------------------- worker

class Engine:
    """One background thread owns the serial port and the test run.

    The GUI calls the public methods (they only queue a command) and drains `events`.
    """

    def __init__(self):
        self.events = queue.Queue()
        self.commands = queue.Queue()
        self.device = None
        self.run = None
        self.lines = LineBuffer()
        self.alive = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ---- called from the GUI thread
    def connect(self, port, baud=115200, device=None):
        self.commands.put(("connect", port, baud, device))

    def disconnect(self):
        self.commands.put(("disconnect",))

    def reset(self):
        self.commands.put(("reset",))

    def flash(self, mode):
        self.commands.put(("flash", mode))

    def start(self, database, names, channel="pleth_3", speed=10.0, seconds=0.0, min_f1=0.9,
              record_dir=None):
        self.commands.put(("start", dict(database=database, names=list(names), channel=channel,
                                         speed=speed, seconds=seconds, min_f1=min_f1,
                                         record_dir=record_dir, session=None)))

    def replay(self, path, speed=10.0, min_f1=0.9):
        self.commands.put(("replay", path, speed, min_f1))

    def pause(self, paused):
        self.commands.put(("pause", paused))

    def stop(self):
        self.commands.put(("stop",))

    def load_database(self, path):
        def work():
            try:
                self.emit("database", open_database(path), None)
            except Exception as error:
                self.emit("database", None, str(error))
        threading.Thread(target=work, daemon=True).start()

    def shutdown(self):
        self.alive = False
        self.thread.join(timeout=200)  # longer than a firmware flash

    # ---- worker thread
    def emit(self, *event):
        self.events.put(event)

    def log(self, level, text):
        self.emit("log", level, text, time.time())

    def alert(self, text):
        self.log("ERROR", text)
        self.emit("alert", text)

    def _loop(self):
        while self.alive:
            try:
                while not self.commands.empty():
                    command, *args = self.commands.get()
                    getattr(self, f"_do_{command}")(*args)
                self._receive()
                self._step()
            except Exception as error:  # keep the thread alive whatever the board or disk does
                reason = f"{type(error).__name__}: {error}"
                self.alert(f"Run failed: {reason}" if self.run else reason)
                self._end_run("ABORTED", reason)
                if isinstance(error, OSError):  # includes serial.SerialException
                    self._do_disconnect()
            time.sleep(0.004)
        self._end_run("STOPPED", "Program closed")
        self._do_disconnect()

    def _do_connect(self, port, baud, device):
        self._do_disconnect()
        try:
            self.device = device or (SimulatorDevice() if port == "SIMULATOR"
                                     else SerialDevice(port, baud))
        except Exception as error:
            self.alert(f"Cannot connect to {port}: {error}")
            return
        self.lines = LineBuffer()
        self.emit("connection", True, self.device.name, hasattr(self.device, "flash"))
        self.log("INFO", f"Connected: {self.device.name}")

    def _do_disconnect(self):
        if self.run and not self.run["replay"]:
            self._end_run("ABORTED", "Disconnected during the run")
        if self.device:
            device, self.device = self.device, None
            try:
                device.close()
            except Exception as error:
                self.log("WARN", f"Error while closing: {error}")
            self.log("INFO", "Disconnected")
        self.emit("connection", False, "", False)

    def _do_reset(self):
        if self.run:
            self.log("WARN", "Stop the run before resetting the board")
        elif self.device:
            self.log("INFO", "Resetting board")
            self.device.reset()
            self.lines = LineBuffer()

    def _do_flash(self, mode):
        if self.run or not hasattr(self.device, "flash"):
            self.alert("Flashing needs a connected board and no active run")
            self.emit("flashed", False)
            return
        done = False
        self.emit("state", "flashing")
        self.log("INFO", f"Flashing {mode.upper()} firmware {FIRMWARE[mode]} (about 20 s)")
        try:
            self.device.flash(FIRMWARE[mode])
            done = True
            self.lines = LineBuffer()
            self.log("INFO", f"{mode.upper()} firmware written and verified")
        except Exception as error:  # the port stays usable; report and carry on
            self.alert(f"Flashing {mode.upper()} firmware failed: {error}")
        self.emit("state", "idle")
        self.emit("flashed", done)

    def _do_start(self, options):
        if self.run:
            self.log("WARN", "A run is already active")
        elif not self.device:
            self.alert("Connect a board (or the simulator) first")
        elif not options["names"]:
            self.alert("Select at least one record")
        else:
            self._new_run(options, replay=None)

    def _do_replay(self, path, speed, min_f1):
        if self.run:
            self.log("WARN", "Stop the current run first")
            return
        try:
            record, events = load_session(path)
        except ValueError as error:
            self.alert(str(error))
            return
        self._new_run(dict(names=[record["name"]], speed=speed, seconds=0.0, min_f1=min_f1,
                           record_dir=None, session=record), replay=ReplayDevice(events))

    def _new_run(self, options, replay):
        self.run = dict(options, queue=list(options["names"]), total=len(options["names"]),
                        replay=replay, current=None, paused=False, file=None)
        self.emit("state", "running")

    def _do_pause(self, paused):
        if self.run:
            self.run["paused"] = paused
            self.emit("state", "paused" if paused else "running")

    def _do_stop(self):
        self._end_run("STOPPED", "Stopped by user")

    def _end_run(self, verdict, reason=""):
        if not self.run:
            return
        if self.run["current"]:
            self._finish_record(verdict, reason)
        elif verdict == "ABORTED" and self.run.get("loading"):  # failed while loading or resetting
            empty = dict(name=self.run["loading"], mode="ecg", fs=1, refs=np.empty(0))
            self.emit("result", dict(score(empty, [], 0, [], 0, 0, self.run["min_f1"]),
                                     verdict=verdict, reason=reason, **ai_columns(None)))
        self.run = None
        self.emit("state", "idle")

    def _next_record(self):
        run = self.run
        name = run["loading"] = run["queue"].pop(0)
        self.log("INFO", f"Loading record {name}")
        record = run["session"] or load_record(run["database"], name, run["channel"])
        signal = record["signal"]
        if run["seconds"]:
            signal = signal[:int(run["seconds"] * record["fs"])]
            record = dict(record, signal=signal, refs=record["refs"][record["refs"] < run["seconds"]])
        device = run["replay"] or self.device
        device.begin(record)
        device.reset()  # detector state and sample numbering must start at zero
        self.lines = LineBuffer()
        if run["record_dir"]:
            folder = pathlib.Path(run["record_dir"])
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}_{name}.jsonl"
            run["file"] = open(path, "w", encoding="utf-8")
            json.dump(dict(format="board-session-1", name=name, mode=record["mode"], fs=record["fs"],
                           kind=record.get("kind"), symbols=record.get("symbols"),
                           signal=signal.tolist(), refs=record["refs"].tolist()), run["file"])
            run["file"].write("\n")
            self.log("INFO", f"Recording to {path}")
        speed = min(run["speed"], MAX_SPEED[record["mode"]])
        now = time.monotonic()
        run["current"] = dict(record=record, sent=0, speed=speed, budget=0.0, tick=now, last_rx=now,
                              started=now, peaks=[], ai={}, hr=[], errors=0, malformed=0, messages=0,
                              windows=0, silent_warned=False, shown=0.0)
        run["loading"] = None
        self.emit("record", record, run["total"] - len(run["queue"]), run["total"])

    def _step(self):
        run = self.run
        if not run:
            return
        if run["current"] is None:
            if not run["queue"]:
                self._end_run("DONE")
            else:
                self._next_record()
            return
        now, current = time.monotonic(), run["current"]
        elapsed, current["tick"] = now - current["tick"], now
        if run["paused"]:
            current["last_rx"] = now
            return
        record, signal = current["record"], current["record"]["signal"]
        rate = record["fs"] * current["speed"]
        # cap the backlog so a stalled PC does not burst a quarter second or more at the board
        current["budget"] = min(current["budget"] + elapsed * rate, max(32.0, rate * 0.25))
        count = min(int(current["budget"]), len(signal) - current["sent"])
        if count > 0:
            (run["replay"] or self.device).write(
                signal[current["sent"]:current["sent"] + count].tobytes())
            current["sent"] += count
            current["budget"] -= count
            if current["sent"] == len(signal):
                current["last_rx"] = now
        if now - current["shown"] > 0.03:
            current["shown"] = now
            self.emit("progress", current["sent"])
        if not current["messages"] and not current["silent_warned"] and current["sent"] > 15 * record["fs"]:
            current["silent_warned"] = True
            self.log("WARN", "No reply after 15 s of signal: check port, firmware mode and reset")
        if current["sent"] == len(signal) and now - current["last_rx"] > 1.0:
            self._finish_record("DONE")

    def _finish_record(self, verdict, reason=""):
        run, current = self.run, self.run["current"]
        run["current"] = None
        if run["file"]:
            run["file"].close()
            run["file"] = None
        result = score(current["record"], current["peaks"], current["sent"], current["hr"],
                       current["errors"], current["malformed"], run["min_f1"])
        if verdict != "DONE":
            result["verdict"] = verdict
        elif not current["messages"]:
            result["verdict"], reason = "FAIL", "Board sent no valid message"
        elif result["verdict"] == "FAIL":
            reason = (f"{current['errors']} board ERR lines, {current['malformed']} malformed packets"
                      if current["errors"] or current["malformed"] else "F1 below the limit")
        result["reason"] = reason
        result.update(ai_columns(ai_report(current["record"], current["ai"])))
        self.emit("progress", current["sent"])
        self.emit("result", result)
        self.log("INFO" if result["verdict"] == "PASS" else "WARN",
                 f"{result['record']}: {result['verdict']}  F1 {result['f1']:.3f} "
                 f"({result['matched']}/{result['reference']} beats){' - ' + reason if reason else ''}, "
                 f"{current['sent'] / (time.monotonic() - current['started']):.0f} samples/s")

    def _receive(self):
        device = (self.run and self.run["replay"]) or self.device
        if not device:
            return
        data = device.read()
        if not data:
            return
        self.emit("rx", len(data), time.monotonic())
        for line in self.lines.feed(data):
            self._handle(line)

    def _handle(self, line):
        current = self.run and self.run["current"]
        message = parse_line(line)
        text = line[:MAX_LINE].decode("latin-1")
        if current:
            current["last_rx"] = time.monotonic()
            if self.run["file"]:
                json.dump(dict(sent=current["sent"], t=time.monotonic() - current["started"],
                               line=text), self.run["file"])
                self.run["file"].write("\n")
        if message is None:
            if current:
                current["malformed"] += 1
            self.log("WARN", f"Malformed packet: {text.encode('unicode_escape').decode()}")
            return
        kind, values = message
        level = "ERROR" if kind == "ERR" else "WARN" if kind.startswith("QUALITY") else "RAW"
        self.log(level, text)
        if not current:
            return
        record = current["record"]
        fs, sent = record["fs"], current["sent"]
        current["messages"] += 1
        if kind == "ERR":
            current["errors"] += 1
            self.emit("metric", "errors", sent / fs, current["errors"])
            return
        if kind.startswith("PPG_") != (record["mode"] == "ppg"):
            wanted = record["mode"].upper()
            running = "PPG" if wanted == "ECG" else "ECG"
            reason = (f"Wrong firmware: the board runs the {running} build (it sent {kind}) but this "
                      f"database needs {wanted}. Flash the {wanted} firmware and start again.")
            self.alert(reason)
            replaying = self.run["replay"]
            self._end_run("WRONG FIRMWARE", reason)
            if not replaying:
                self.emit("mismatch", record["mode"], reason)
            return
        if kind in ("PEAK", "PPG_PEAK"):
            index = values[0]
            if not 0 <= index <= sent:  # a beat in the future means a missed reset or corruption
                current["malformed"] += 1
                self.log("WARN", f"Beat index {index} outside the {sent} samples sent")
                return
            current["peaks"].append(index)
            self.emit("peak", index / fs, index, (sent - index) / fs)
            self.emit("metric", "delay", sent / fs, (sent - index) / fs)
            if kind == "PEAK":
                times = np.array(current["peaks"][-9:]) / fs
                self._heart(current, index / fs, heart_rate(times))
        elif kind == "BEAT" and not (0 <= values[0] <= sent and 0 <= values[1] <= 4):
            current["malformed"] += 1
            self.log("WARN", f"Impossible AI verdict: {text}")
        elif kind in ("BEAT", "QUALITY"):
            if kind == "BEAT":
                current["ai"][values[0]] = values[1]
            self.emit("note", values[0], kind, values[1])
        elif kind == "HRV":
            self.emit("metric", "hrv", sent / fs, values[0] * 1000 / fs)  # firmware sends samples
        elif kind == "PPG_HR":
            at = (PPG_WINDOW + current["windows"] * PPG_HOP) / fs
            current["windows"] += 1
            self._heart(current, at, values[0] / 10 if values[0] else float("nan"), values[1])
            self.emit("metric", "regularity", at, values[1])
            self.emit("metric", "cycles", at, values[2])

    def _heart(self, current, at, board, regularity=None):
        refs = current["record"]["refs"]
        reference = heart_rate(refs[refs <= at + common.TOLERANCE])
        current["hr"].append((0.0 if np.isnan(board) else board, reference))
        self.emit("hr", at, board, reference, regularity)
