"""Electrically verify LED1 GPIO output toggles during UART and goes low at idle.

Reads P10 OUT over SWD without halting; does not claim optical LED verification.
Run on streaming firmware. Requires the unmodified LED activity logic.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import statistics

from events import atomic_json,csv_rows,digest
from prepare import read_record
from replay import replay
from replay_database import find_openocd,reset_board,ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',required=True);p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    tool=find_openocd();reset_board(tool)
    # BSP cy_device_headers_ns.h: GPIO_BASE 0x42810000, port stride 0x80.
    # Port 10 OUT is 0x42810500; USER_LED1 is bit 7, active high.
    tcl='init; targets cat1d.sys33; for {set i 0} {$i < 280} {incr i} { set v [lindex [read_memory 0x42810500 32 1] 0]; echo "LED:[clock milliseconds],$v"; sleep 50 }; shutdown'
    logfile=a.output.with_suffix('.openocd.log')
    with logfile.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen([str(tool),'-s',str(tool.parent.parent/'scripts'),'-c','set ENABLE_ACQUIRE 0',
                     '-f','openocd.tcl','-c',tcl],cwd=ROOT/'firmware',stdout=f,stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            if 'LED:' in logfile.read_text(encoding='utf-8',errors='replace'):break
            if proc.poll() is not None:raise RuntimeError(logfile.read_text())
            time.sleep(.05)
        start_ms=time.time()*1000
        signal=read_record(a.data_dir,'200')[0][:2000]
        # Record preparation is excluded from the active UART interval.
        start_ms=time.time()*1000
        replay(a.port,signal,1.)
        finish_ms=time.time()*1000
        proc.wait(timeout=25)
    rows=[]
    for stamp,value in re.findall(r'LED:(\d+),(0x[0-9a-fA-F]+|[0-9]+)',logfile.read_text(encoding='utf-8',errors='replace')):
        stamp=int(stamp);value=int(value,0)
        rows.append({'time_relative_replay_s':(stamp-start_ms)/1000,'led1_output_high':bool(value&128),'port10_out':value})
    active=[r for r in rows if .5<r['time_relative_replay_s']<9.5]
    idle=[r for r in rows if r['time_relative_replay_s']>(finish_ms-start_ms)/1000+.5]
    transitions=sum(active[i]['led1_output_high']!=active[i-1]['led1_output_high'] for i in range(1,len(active)))
    result={'scope':'SWD GPIO OUT readback; not optical verification','active_samples':len(active),'idle_samples':len(idle),
            'active_transitions':transitions,'active_contains_high_and_low':len({r['led1_output_high'] for r in active})==2,
            'idle_all_off':bool(idle) and all(not r['led1_output_high'] for r in idle),
            'sample_period_requested_ms':50,'replay_seconds':10,'trace':rows,'openocd_log':str(logfile)}
    result['observed_median_sample_period_ms']=statistics.median((rows[i]['time_relative_replay_s']-rows[i-1]['time_relative_replay_s'])*1000 for i in range(1,len(rows)))
    atomic_json(a.output,result);csv_rows(a.output.with_suffix('.csv'),rows);print(json.dumps({k:v for k,v in result.items() if k!='trace'},indent=2))
    if not result['active_contains_high_and_low'] or transitions<8 or not result['idle_all_off']:
        raise RuntimeError('LED activity/idle verification failed; inspect GPIO trace')


if __name__=='__main__':main()
