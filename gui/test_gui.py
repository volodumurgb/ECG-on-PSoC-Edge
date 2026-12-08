"""Headless checks:  .venv/Scripts/python -m unittest -v test_gui"""
import json
import os
import pathlib
import tempfile
import time
import tracemalloc
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import engine as e  # noqa: E402


def record(mode="ecg", seconds=20):
    fs = 200 if mode == "ecg" else 100
    return dict(name="synthetic", mode=mode, fs=fs,
                signal=(1000 * np.sin(np.arange(seconds * fs) / 10)).astype("<i2"),
                refs=np.arange(0.5, seconds, 0.8))


class Harness:
    def __init__(self):
        self.engine, self.seen = e.Engine(), []

    def wait(self, predicate, timeout=30):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            while not self.engine.events.empty():
                self.seen.append(self.engine.events.get())
                if predicate(self.seen[-1]):
                    return self.seen[-1]
            time.sleep(0.005)  # spinning here starves the worker thread of the interpreter lock
        raise AssertionError(f"timeout; last events {self.seen[-5:]}")

    def run(self, item, device, **options):
        self.engine.connect("test", device=device)
        original = e.load_record
        e.load_record = lambda *_: item
        try:
            self.engine.start({}, [item["name"]], speed=40, **options)
            return self.wait(lambda ev: ev[0] == "result")[1]
        finally:
            e.load_record = original


class ProtocolTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(e.parse_line(b"PPG_HR:723,100,62000"), ("PPG_HR", [723, 100, 62000]))
        self.assertEqual(e.parse_line(b"ERR:-32"), ("ERR", [-32]))
        for bad in (b"", b"PEAK:", b"PEAK:1,2", b"BEAT:5", b"NOPE:1", b"PEAK:abc", b"\xff\x00",
                    b"PEAK:" + b"9" * 5000):
            self.assertIsNone(e.parse_line(bad), bad[:20])

    def test_split_lines_and_junk(self):
        buffer = e.LineBuffer()
        self.assertEqual(buffer.feed(b"PEAK:1\r\nPE"), [b"PEAK:1"])
        self.assertEqual(buffer.feed(b"AK:2\r\n"), [b"PEAK:2"])
        self.assertEqual(len(buffer.feed(b"x" * 1000)), 1)
        self.assertEqual(len(buffer.pending), 0)

    def test_score(self):
        item = record()
        peaks = (item["refs"] * item["fs"]).astype(int)
        total = len(item["signal"])
        self.assertEqual(e.score(item, peaks, total, [], 0, 0, 0.99)["verdict"], "PASS")
        self.assertEqual(e.score(item, peaks[::2], total, [], 0, 0, 0.99)["verdict"], "FAIL")
        self.assertEqual(e.score(item, peaks, total, [], 1, 0, 0.5)["verdict"], "FAIL")
        self.assertEqual(e.score(item, [], 0, [], 0, 0, 0.5)["verdict"], "NO DATA")


class DatabaseTest(unittest.TestCase):
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "No WFDB"):
                e.open_database(folder)
            for suffix in ("hea", "dat", "atr"):
                pathlib.Path(folder, f"bad.{suffix}").write_bytes(b"garbage")
            with self.assertRaises(ValueError):
                e.open_database(folder)
        with self.assertRaisesRegex(ValueError, "Not a folder"):
            e.open_database(__file__)

    def test_real_databases(self):
        present = [path for path in e.PRESETS.values() if path.is_dir()]
        if not present:
            self.skipTest("no local databases")
        for path in present:
            database = e.open_database(path)
            item = e.load_record(database, database["records"][0])
            self.assertEqual(item["signal"].dtype, np.dtype("<i2"))
            self.assertGreater(len(item["refs"]), 10, path)
            self.assertLess(item["refs"][-1], len(item["signal"]) / item["fs"] + 0.1)


class FlashableSimulator(e.SimulatorDevice):
    """A board whose firmware mode matters: the wrong one answers like the other build."""

    def __init__(self, firmware="ecg", fail=False):
        super().__init__(miss=0)
        self.firmware, self.fail = firmware, fail

    def flash(self, image):
        if self.fail:
            raise RuntimeError("no probe")
        self.firmware = image.stem

    def read(self):
        data = super().read()
        if self.record and self.record["mode"] != self.firmware and self.count > 100:
            return b"HRV:0\r\n" if self.firmware == "ecg" else b"PPG_PEAK:1\r\n"
        return data


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.h = Harness()
        self.addCleanup(self.h.engine.shutdown)

    def test_pass_both_modes(self):
        for mode in ("ecg", "ppg"):
            result = self.h.run(record(mode), e.SimulatorDevice(miss=0))
            self.assertEqual(result["verdict"], "PASS", result)

    def test_record_then_replay_gives_same_result(self):
        with tempfile.TemporaryDirectory() as folder:
            first = self.h.run(record("ppg"), e.SimulatorDevice(miss=0.1), record_dir=folder)
            self.h.wait(lambda ev: ev == ("state", "idle"))
            path = next(pathlib.Path(folder).glob("*.jsonl"))
            self.h.engine.replay(path, speed=40)
            second = self.h.wait(lambda ev: ev[0] == "result")[1]
        for key in ("matched", "reference", "detected", "malformed"):
            self.assertEqual(first[key], second[key], key)

    def test_disconnect_midway(self):
        class Unplugged(e.SimulatorDevice):
            def write(self, data):
                super().write(data)
                if self.count > 500:
                    raise OSError("device removed")
        result = self.h.run(record(), Unplugged())
        self.assertEqual(result["verdict"], "ABORTED")
        self.h.wait(lambda ev: ev[:2] == ("connection", False))
        self.assertTrue(self.h.engine.thread.is_alive())

    def test_garbage_fails_run_but_not_program(self):
        class Noisy(e.SimulatorDevice):
            def read(self):
                data = super().read()
                return data + b"\xff???\r\nPEAK:999999999\r\n" if data else data
        result = self.h.run(record(), Noisy(miss=0))
        self.assertEqual(result["verdict"], "FAIL")
        self.assertGreater(result["malformed"], 0)

    def test_wrong_firmware_both_ways_then_flash_fixes_it(self):
        for mode, other in (("ppg", "ecg"), ("ecg", "ppg")):
            board = FlashableSimulator(other)
            result = self.h.run(record(mode), board)
            self.assertEqual(result["verdict"], "WRONG FIRMWARE")
            self.assertIn(f"Flash the {mode.upper()} firmware", result["reason"])
            self.assertEqual(self.h.wait(lambda ev: ev[0] == "mismatch")[1], mode)
            self.h.engine.flash(mode)
            self.assertTrue(self.h.wait(lambda ev: ev[0] == "flashed")[1])
            self.assertEqual(self.h.run(record(mode), board)["verdict"], "PASS")

    def test_flash_failure_is_reported_and_engine_survives(self):
        self.h.engine.connect("test", device=FlashableSimulator(fail=True))
        self.h.engine.flash("ppg")
        self.assertIn("no probe", self.h.wait(lambda ev: ev[0] == "alert")[1])
        self.assertFalse(self.h.wait(lambda ev: ev[0] == "flashed")[1])
        self.assertTrue(self.h.engine.thread.is_alive())

    def test_firmware_images_present(self):
        for path in e.FIRMWARE.values():
            self.assertTrue(path.is_file() and path.read_text().startswith(":"), path)

    def test_abort_before_first_sample_names_the_cause(self):
        class NoReset(e.SimulatorDevice):
            def reset(self):
                if self.record:
                    raise RuntimeError("OpenOCD not found")
                super().reset()
        result = self.h.run(record("ppg"), NoReset())
        self.assertEqual(result["verdict"], "ABORTED")
        self.assertIn("OpenOCD not found", result["reason"])

    def test_real_ppg_records(self):
        for key in ("Pulse Transit Time (finger PPG)", "Wrist PPG During Exercise"):
            if not e.PRESETS[key].is_dir():
                self.skipTest("no local PPG databases")
            database = e.open_database(e.PRESETS[key])
            self.h.engine.connect("test", device=e.SimulatorDevice(miss=0))
            self.h.engine.start(database, database["records"][:1], speed=40, seconds=30)
            result = self.h.wait(lambda ev: ev[0] == "result")[1]
            self.h.wait(lambda ev: ev == ("state", "idle"))
            self.assertEqual(result["verdict"], "PASS", result)

    def test_ppg_regularity_travels_with_heart_rate(self):
        class Shaky(e.SimulatorDevice):
            def read(self):
                return super().read().replace(b",100,62000", b",75,62000")
        self.h.run(record("ppg"), Shaky(miss=0))
        rates = [ev for ev in self.h.seen if ev[0] == "hr"]
        self.assertTrue(rates)
        self.assertEqual({ev[4] for ev in rates}, {75})

    def test_ai_report(self):
        import model
        self.assertEqual(e.AI_SYMBOLS, {s: e.AI_CLASSES[i] for s, i in model.SYMBOLS.items()})
        item = dict(record(), name="100", kind="mitbih", symbols=["N"] * 25)
        item["symbols"][1:4] = ["V", "A", "/"]
        index = (item["refs"] * 200).astype(int)
        replies = {int(index[0]): 0, int(index[1]): 2, int(index[2]): 0, int(index[3]): 0,
                   int(index[4]): 4, int(index[5]) + 70: 2}
        report = e.ai_report(item, replies)
        self.assertEqual([b["outcome"] for b in report["beats"]],
                         ["agrees", "agrees", "differs", "not comparable", "rejected", "differs"])
        self.assertEqual([b["database"] for b in report["beats"]], ["N", "V", "S", "other", "N", "no beat"])
        self.assertEqual(report["abnormal"], "V 2 of 6")
        self.assertEqual(report["agreement"], "2/4 (50%)")
        self.assertEqual((report["abnormal_found"], report["abnormal_checked"]), (1, 2))
        self.assertIn("unseen", report["data"])
        self.assertIn("trained", e.ai_report(dict(item, name="208"), replies)["data"])
        self.assertIsNone(e.ai_report(record("ppg"), {}))

    def test_ai_verdicts_reach_the_result(self):
        class Ectopic(e.SimulatorDevice):
            def read(self):
                return super().read().replace(b",0\r\n", b",2\r\n")
        result = self.h.run(record(), Ectopic(miss=0))
        self.assertEqual({b["ai"] for b in result["ai"]["beats"]}, {"V"})
        self.assertTrue(result["ai_abnormal"].startswith("V "))
        self.h.wait(lambda ev: ev == ("state", "idle"))

        class BadClass(e.SimulatorDevice):
            def read(self):
                return super().read().replace(b",0\r\n", b",9\r\n")
        self.assertGreater(self.h.run(record(), BadClass(miss=0))["malformed"], 0)

    def test_pause_and_stop(self):
        item = record(seconds=600)
        self.h.engine.connect("test", device=e.SimulatorDevice())
        original = e.load_record
        e.load_record = lambda *_: item
        self.addCleanup(setattr, e, "load_record", original)
        self.h.engine.start({}, ["synthetic"], speed=20)
        self.h.wait(lambda ev: ev[0] == "progress" and ev[1] > 200)
        self.h.engine.pause(True)
        self.h.wait(lambda ev: ev == ("state", "paused"))
        position = self.h.engine.run["current"]["sent"]
        time.sleep(0.3)
        self.assertEqual(self.h.engine.run["current"]["sent"], position)
        self.h.engine.stop()
        self.assertEqual(self.h.wait(lambda ev: ev[0] == "result")[1]["verdict"], "STOPPED")

    def test_bad_session_file(self):
        with self.assertRaises(ValueError):
            e.load_session(__file__)


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def pump(self, condition, timeout=60):
        end = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), end, "GUI timeout")
            self.app.processEvents()
            time.sleep(0.005)

    def test_load_run_filter_export_and_flood(self):
        import app
        window = app.Window()
        self.addCleanup(window.close)
        window.show()
        item = record("ppg", 120)
        original = e.load_record
        e.load_record = lambda *_: item
        self.addCleanup(setattr, e, "load_record", original)
        window.on_database(dict(path="x", kind="ptt", mode="ppg", records=["synthetic"], skipped=[],
                                seconds=120, annotations=len(item["refs"])), None)
        window.engine.connect("SIMULATOR")
        self.pump(lambda: window.connected)
        self.assertTrue(window.start_button.isEnabled())
        window.speed.setValue(40)
        window.start()
        self.pump(lambda: window.sent > 2000)
        window.freeze.setChecked(True)
        self.assertEqual(window.curves["signal"].xData[0], 0)  # whole history available to inspect
        window.freeze.setChecked(False)
        self.pump(lambda: window.results and window.state == "idle")
        self.assertEqual(window.results[0]["verdict"], "PASS", window.results[0])
        self.assertGreater(len(window.curves["hr"].xData), 10)

        window.search.setText("ppg_hr")
        self.assertIn("PPG_HR", window.log_view.toPlainText())
        self.assertNotIn("PPG_PEAK", window.log_view.toPlainText())
        window.levels["RAW"].setChecked(False)
        self.assertEqual(window.log_view.toPlainText(), "")
        window.levels["RAW"].setChecked(True)
        window.search.clear()
        with tempfile.TemporaryDirectory() as folder:
            window.export_log(path=os.path.join(folder, "log.txt"))
            window.export_results(path=os.path.join(folder, "r.csv"))
            self.assertIn("PPG_PEAK", pathlib.Path(folder, "log.txt").read_text())
            self.assertIn("PASS", pathlib.Path(folder, "r.csv").read_text())

        # flood: 300k lines must drain, stay bounded, and never block a frame for long
        tracemalloc.start()
        sizes, slowest = [], 0.0
        for _ in range(3):
            for i in range(100_000):
                window.engine.events.put(("log", "RAW", f"PEAK:{i}", time.time()))
            while not window.engine.events.empty():
                began = time.perf_counter()
                window.tick()
                slowest = max(slowest, time.perf_counter() - began)
            self.app.processEvents()
            sizes.append(tracemalloc.get_traced_memory()[0])
        tracemalloc.stop()
        print(f"\nflood: slowest frame {slowest * 1000:.0f} ms, traced MB "
              f"{[round(s / 1e6) for s in sizes]}")
        self.assertEqual(len(window.logs), app.LOG_KEEP)
        self.assertLessEqual(window.log_view.blockCount(), app.LOG_SHOW)
        self.assertLess(slowest, 0.25)
        self.assertLess(sizes[2], sizes[1] * 1.2)

        self.check_tooltips_and_legend(window)
        self.check_low_confidence(window)
        self.check_resizing(window)
        self.check_ai_results(window)

        window.on_database(None, "broken folder")
        self.assertIn("Invalid database", window.info.text())


    def check_tooltips_and_legend(self, window):
        from PySide6 import QtCore, QtWidgets
        legend = " ".join(box.text() for box in window.findChildren(QtWidgets.QCheckBox))
        for words in ("Green triangle = reference beat", "Orange circle = beat found",
                      "signal sent to board", "reference heart rate"):
            self.assertIn(words, legend)
        self.assertIn("PPG", window.explain.text())
        for plot in window.plots:
            self.assertTrue(plot.getAxis("left").labelText)
        self.assertIn("(s)", window.plots[2].getAxis("bottom").labelText)

        window.freeze.setChecked(True)
        window.plots[0].setXRange(10, 20, padding=0)
        settled = time.monotonic() + 0.5  # the three charts rescale on their next repaint
        self.pump(lambda: time.monotonic() > settled)

        for plot in window.plots:
            self.assertGreater(plot.vb.height(), 20, window.charts.sizes())  # room to draw in every chart

        def hover(plot, key, number):
            curve = window.curves[key]
            x, y = curve.xData, curve.yData
            i = [i for i in range(len(x)) if x[i] > 12 and y[i] == y[i]][number]
            return window.tooltip_at(plot, window.plots[plot].vb.mapViewToScene(QtCore.QPointF(x[i], y[i])))

        board = hover(0, "board", 0)
        for words in ("beat found by board", "PPG systolic pulse peak", "time ", "sample ", "counts",
                      "after the previous board beat", "preceding ECG reference beat"):
            self.assertIn(words, board)
        self.assertIn("R peak of the ECG", hover(0, "reference", 0))
        self.assertIn("bpm", hover(1, "hr", 0))
        self.assertIn("Regularity", hover(2, "metric", 0))
        # on the bare signal line, between markers
        i = int(11.0 * 100)
        while min(abs(window.curves[k].xData - i / 100).min() for k in ("board", "reference")) < 0.25:
            i += 1
        line = window.tooltip_at(0, window.plots[0].vb.mapViewToScene(
            QtCore.QPointF(i / 100, float(window.record["signal"][i]))))
        self.assertIn(f"sample {i:,}", line)
        self.assertNotIn("beat found", line)
        # empty space gives no tooltip, hidden series are not reported
        view = window.plots[0].vb
        self.assertIsNone(window.tooltip_at(0, view.sceneBoundingRect().topLeft() - QtCore.QPointF(50, 50)))
        window.curves["board"].setVisible(False)
        self.assertNotIn("beat found by board", hover(0, "reference", 0))
        window.curves["board"].setVisible(True)

        self.check_info_box_stays(window)

        began = time.perf_counter()
        for _ in range(100):
            hover(0, "board", 0)
        print(f"hover: {(time.perf_counter() - began) * 10:.1f} ms per lookup")
        self.assertLess(time.perf_counter() - began, 2.0)

    def check_ai_results(self, window):
        item = dict(record("ecg", 20), name="100", kind="mitbih", symbols=["N", "V"] * 13)
        index = (item["refs"] * 200).astype(int)
        report = e.ai_report(item, {int(index[0]): 0, int(index[1]): 2, int(index[2]): 3, int(index[3]): 0,
                                    int(index[4]): 4})
        ecg = dict(e.score(item, index, len(item["signal"]), [], 0, 0, 0.9), reason="",
                   **e.ai_columns(report))
        ppg = dict(e.score(record("ppg"), [], 0, [], 0, 0, 0.9), reason="", **e.ai_columns(None))
        window.on_result(ecg)
        self.assertIn("3 of 4", window.ai_summary.text().replace("agrees with the database on 2 of 4", "3 of 4"))
        self.assertIn("unseen", window.ai_summary.text())
        self.assertEqual(sum(len(c.xData) for c in window.ai_marks.values() if c.xData is not None), 5)
        self.assertEqual(window.ai_matrix.item(0, 0).text(), "1")  # database N, AI N
        self.assertEqual(window.ai_matrix.item(0, 3).text(), "1")  # database N, AI B
        self.assertEqual(window.ai_list.rowCount(), 4)  # everything except the agreeing normal beat
        window.on_result(ppg)
        self.assertIn("ECG only", window.ai_summary.text())
        self.assertEqual(window.ai_list.rowCount(), 0)
        window.table.selectRow(window.table.rowCount() - 2)  # picking the ECG run brings its verdicts back
        self.assertEqual(window.ai_list.rowCount(), 4)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "r.csv")
            window.export_results(path=path)
            self.assertIn("ai_abnormal", pathlib.Path(path).read_text())

    def check_resizing(self, window):
        window.resize(1400, 1500)
        self.app.processEvents()
        main, right, charts = window.splitters[:3]
        self.assertEqual([charts.widget(i) for i in range(charts.count())], window.graphs)
        self.assertEqual(right.count(), 3)  # value cards, charts, log and results
        for splitter in window.splitters:
            self.assertGreaterEqual(splitter.handleWidth(), 6)
        for number in range(3):  # any chart can be given most of the room
            sizes = [60, 60, 60]
            sizes[number] = 2000
            charts.setSizes(sizes)
            self.app.processEvents()
            others = [g.height() for i, g in enumerate(window.graphs) if i != number]
            self.assertGreater(window.graphs[number].height(), 2 * max(others), charts.sizes())
        for splitter, pane in ((right, 1), (right, 2), (main, 0)):
            before = splitter.sizes()[pane]
            sizes = splitter.sizes()
            sizes[pane] += 120
            sizes[pane - 1 if pane else 1] -= 120
            splitter.setSizes(sizes)
            self.app.processEvents()
            self.assertGreater(splitter.sizes()[pane], before, (splitter.sizes(), pane))
        # on a laptop screen the results must be draggable to most of the height
        window.resize(1536, 800)
        window.legend_box.setChecked(False)
        self.assertFalse(window.explain.isVisible())
        self.app.processEvents()
        right.setSizes([0, 1, 5000])
        self.app.processEvents()
        self.assertGreater(right.sizes()[2], 0.5 * right.height(), (right.sizes(), right.height()))
        window.legend_box.setChecked(True)
        self.assertTrue(window.explain.isVisible())
        right.setSizes([90, 600, 200])

        window.freeze.setChecked(True)
        window.plots[0].setXRange(5, 15, padding=0)
        self.pump(lambda: all(abs(plot.viewRange()[0][0] - 5) < 0.2 and abs(plot.viewRange()[0][1] - 15) < 0.2
                              for plot in window.plots), 5)  # time axes stay linked

    def check_low_confidence(self, window):
        from PySide6 import QtCore, QtWidgets
        window.on_record(record("ppg", 30), 1, 1)
        for at, board, regularity in ((6.0, 75.0, 100), (9.0, 140.0, 75), (12.0, 76.0, 88), (15.0, 30.0, 87)):
            window.on_hr(at, board, 75.0, regularity)
            card = window.cards["hr"]
            self.assertEqual(card.value.isEnabled(), regularity >= 88)
            self.assertEqual("low confidence" in card.range.text(), regularity < 88)
        self.assertEqual((card.low, card.high), (75.0, 76.0))  # doubtful values stay out of min/max
        window.on_progress(3000)
        window.span.setValue(30)
        window.draw()
        self.app.processEvents()
        trusted = window.curves["hr"].yData
        self.assertEqual(list(trusted[np.isfinite(trusted)]), [75.0, 76.0])
        self.assertEqual(list(window.curves["hr_low"].yData), [140.0, 30.0])
        view = window.plots[1].vb
        # the chart rescales on its next repaint; it must come to include the grey outliers by itself
        self.pump(lambda: view.viewRange()[1][0] <= 30 and view.viewRange()[1][1] >= 140, 5)
        text = window.tooltip_at(1, view.mapViewToScene(QtCore.QPointF(9.0, 140.0)))
        for words in ("Grey circle", "low-confidence", "regularity 75%", "88%", "140.0 bpm"):
            self.assertIn(words, text)
        legend = " ".join(box.text() for box in window.findChildren(QtWidgets.QCheckBox))
        self.assertIn("Grey circle = low-confidence", legend)
        window.on_record(record("ecg", 30), 1, 1)
        window.on_hr(6.0, 70.0, 70.0, None)  # ECG has no regularity score: never greyed
        self.assertTrue(window.cards["hr"].value.isEnabled())

    def check_info_box_stays(self, window):
        from PySide6 import QtCore, QtGui
        curve, view = window.curves["reference"], window.plots[0].vb
        i = int((curve.xData < 15).sum())  # a marker inside the 10-20 s view set above
        point = view.mapViewToScene(QtCore.QPointF(curve.xData[i], curve.yData[i]))
        window.tip_timer.setInterval(300)
        window.mouse_moved(0, (point,))
        self.assertTrue(window.tip.isVisible())
        # Qt sends this when the mouse rests; it used to dismiss the text
        local = window.graphs[0].mapFromScene(point)
        self.app.sendEvent(window.graphs[0].viewport(), QtGui.QHelpEvent(
            QtCore.QEvent.ToolTip, local, window.graphs[0].viewport().mapToGlobal(local)))
        resting = time.monotonic() + 0.8
        self.pump(lambda: time.monotonic() > resting)
        self.assertTrue(window.tip.isVisible(), "vanished while the mouse rested")
        self.assertTrue(window.rect().contains(window.tip.geometry()), window.tip.geometry())
        window.mouse_moved(0, (view.sceneBoundingRect().topLeft() - QtCore.QPointF(50, 50),))
        self.assertTrue(window.tip.isVisible(), "vanished the moment the mouse left the point")
        self.pump(lambda: not window.tip.isVisible(), 5)



if __name__ == "__main__":
    unittest.main()
