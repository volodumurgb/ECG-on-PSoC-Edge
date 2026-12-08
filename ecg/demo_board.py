"""One-command KIT_PSE84_AI demonstration; full MIT-BIH 214 by default.

Run with the research Python, or double-click demo_board.cmd on Windows.
Builds/programs selected U55 firmware, replays ECG, validates and generates HTML.
No downloads of ECG, training, git operations or cleanup are performed.
"""
import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / 'data/mit-bih-arrhythmia'


def select_port(ports, requested=None):
    if requested:
        if requested.casefold() not in {p.device.casefold() for p in ports}:
            raise RuntimeError(f'Port {requested} is not connected.')
        return requested
    kits = [p for p in ports if 'kitprog' in f'{p.description} {p.manufacturer}'.lower()]
    if len(kits) == 1:
        return kits[0].device
    listed = ', '.join(f'{p.device}: {p.description}' for p in ports) or 'none'
    raise RuntimeError(f'Cannot uniquely identify KitProg3. Ports: {listed}. '
                       'Connect the debug USB port, or pass --port COM3.')


def run_stage(command, label, log, env):
    log(f'>>> {label}')
    log(subprocess.list2cmdline(list(map(str, command))))
    started = time.monotonic()
    with subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace', bufsize=1) as process:
        lines = queue.Queue()

        def read_output():
            for line in process.stdout:
                lines.put(line.rstrip('\r\n'))
            lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            while True:
                try:
                    line = lines.get(timeout=5)
                except queue.Empty:
                    log(f'{label}: running, elapsed {time.monotonic() - started:.0f} s')
                    continue
                if line is None:
                    break
                log(line)
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
    if code:
        raise RuntimeError(f'{label} failed (exit {code}); see demo.log above.')
    log(f'OK: {label} ({time.monotonic() - started:.1f} s)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', help='Override automatic KitProg3 port selection')
    parser.add_argument('--record', default='214', choices=['105', '200', '214', '222'])
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--speed', type=float, default=20, help='UART pacing multiplier (default 20)')
    parser.add_argument('--seconds', type=int, help='Optional clip; default is the FULL recording')
    parser.add_argument('--no-open', action='store_true', help='Do not open HTML automatically')
    parser.add_argument('--check-only', action='store_true', help='Check dependencies without programming/replay')
    args = parser.parse_args()
    if not 0 < args.speed <= 20 or (args.seconds is not None and args.seconds < 5):
        parser.error('Speed must be in (0, 20]; clips must be at least 5 seconds.')
    output = ROOT / 'results' / ('mentor-board-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    output.mkdir(parents=True, exist_ok=False)
    report = output / 'report.html'
    with (output / 'demo.log').open('w', encoding='utf-8', buffering=1) as logfile:
        def log(message):
            text = f'[{datetime.now():%H:%M:%S}] {message}'
            print(text, flush=True)
            logfile.write(text + '\n')

        try:
            log(f'Output directory: {output}')
            log(f'Python: {sys.executable}')
            log('Recorded ECG -> UART -> CM33 Hamilton/SQI -> selected CNN on U55.')
            log('Record 214 is a difficult V/B morphology case: prior board run had 57 V FN / 27 V FP.')
            for module in ('numpy', 'scipy', 'wfdb', 'serial', 'torch', 'pandas', 'sklearn', 'elftools'):
                importlib.import_module(module)
            from serial.tools import list_ports
            port = select_port(list(list_ports.comports()), args.port)
            log(f'Board port: {port}')
            for extension in ('hea', 'dat', 'atr'):
                path = args.data_dir / f'{args.record}.{extension}'
                if not path.is_file():
                    raise RuntimeError(f'Missing ECG source: {path}. Pass --data-dir.')
            tool_roots = sorted((Path.home() / 'ModusToolbox').glob('tools_*/modus-shell/bin/make.exe'))
            make = str(tool_roots[-1]) if tool_roots else shutil.which('make')
            if not make:
                raise RuntimeError('ModusToolbox make not found. Install ModusToolbox 3.9.')
            env = os.environ.copy()
            env['PATH'] = os.pathsep.join((str(Path(sys.executable).parent), str(Path(make).parent), env.get('PATH', '')))
            env.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4')
            sys.path.insert(0, str(ROOT / 'research/beat_classifier'))
            from replay_database import find_openocd
            if not find_openocd():
                raise RuntimeError('Infineon OpenOCD not found; install ModusToolbox Programming Tools.')
            if args.check_only:
                log('CHECK OK. No board reset, programming or replay performed.')
                return 0
            log('The board will now be programmed with selected U55 + Hamilton + SQI firmware.')
            if not (ROOT / 'mtb_shared').is_dir():
                run_stage([make, '-C', 'firmware', 'getlibs'], 'Fetch firmware libraries', log, env)
            run_stage([make, '-C', 'firmware', '-j8', 'program', 'NN_RUNTIME=compact_u55',
                       'ECG_MODEL_FOLDER=selected_u55', 'QRS_DETECTOR=hamilton',
                       'ECG_BENCHMARK=0', 'ECG_QUALITY_EXTENDED=1', 'CONFIG=Release'],
                      'Build and program board', log, env)
            run = output / 'run'
            command = [sys.executable, '-u', 'research/beat_classifier/replay_database.py',
                       '--port', port, '--data-dir', str(args.data_dir.resolve()),
                       '--records', args.record, '--speed', str(args.speed), '--waveforms', '--output', str(run)]
            if args.seconds is not None:
                command += ['--seconds', str(args.seconds)]
            log(f'Replay scope: {args.seconds or "full recording"}; speed {args.speed:g}x. '
                'A full record takes about 90 s at 20x, plus reset/analysis time. '
                'This is accelerated replay, not a real-time latency measurement.')
            run_stage(command, 'Board ECG replay', log, env)
            run_stage([sys.executable, '-u', 'research/beat_classifier/validate_run.py',
                       '--run', str(run), '--require-complete'], 'Validate saved events', log, env)
            run_stage([sys.executable, '-u', 'research/beat_classifier/analytics.py',
                       '--run', str(run), '--output', str(report)], 'Generate HTML and CSV/JSON', log, env)
            score = json.loads((run / 'summary.json').read_text(encoding='utf-8'))['classes']['V']
            log(f'V: TP={score["tp"]}, FP={score["fp"]}, FN={score["fn"]}; '
                f'precision={score["precision"]:.2%}, recall={score["recall"]:.2%}, F1={score["f1"]:.2%}')
            log(f'REPORT: {report}')
            log(f'EXPORTS: {output / "report_exports"}')
            log(f'LOG: {output / "demo.log"}')
            log(f'In the viewer: choose record {args.record}, then Next missed V / Next false V detection.')
            if not args.no_open:
                try:
                    os.startfile(str(report))
                except OSError as error:
                    log(f'Automatic opening failed: {error}. Open REPORT manually.')
            return 0
        except (Exception, KeyboardInterrupt) as error:
            log(f'FAILED: {error if not isinstance(error, KeyboardInterrupt) else "Interrupted by user"}')
            log(f'Logs and any completed results are retained: {output}')
            log('No successful report is claimed for this failed/incomplete run.')
            return 1


if __name__ == '__main__':
    raise SystemExit(main())
