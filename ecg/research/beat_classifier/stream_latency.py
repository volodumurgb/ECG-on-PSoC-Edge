"""Measure 200 Hz R-to-UART-observed prediction with single-sample pacing.

Includes UART and host receive polling; compare against separate IMO inference
timing. Scheduled sample time is the replay reference, not an analog ADC timestamp.
"""
import argparse
from pathlib import Path

import numpy as np
from events import atomic_json,csv_rows
from prepare import read_record
from replay import replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--record',default='200')
    p.add_argument('--port',required=True);p.add_argument('--seconds',type=int,default=30)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    signal=read_record(a.data_dir,a.record)[0][:a.seconds*200]
    trace=[];replay(a.port,signal,1.,capture_events=trace,block_samples=1)
    rows=[]
    for e in trace:
        if e['kind'] not in ('PEAK','BEAT'):continue
        rows.append({**e,'scheduled_r_time_s':e['sample_index']/200,
                     'r_to_observation_ms':1000*(e['observed_elapsed_s']-e['sample_index']/200),
                     'samples_sent_after_r':e['sent_samples']-1-e['sample_index']})
    result={'scope':'200 Hz replay; one sample/write; R sample scheduled by host monotonic clock; UART-observed latency includes host polling/USB/firmware',
            'record':a.record,'signal_seconds':len(signal)/200,'sample_rate_hz':200,'block_samples':1,
            'post_r_collection_ms':635,'events':rows,'summary':{}}
    for kind in ('PEAK','BEAT'):
        v=np.array([e['r_to_observation_ms'] for e in rows if e['kind']==kind])
        result['summary'][kind]={'count':len(v),'median_ms':float(np.median(v)),
                                 'p95_ms':float(np.percentile(v,95)),'max_ms':float(v.max())} if len(v) else None
    atomic_json(a.output,result);csv_rows(a.output.with_suffix('.csv'),rows);print(result['summary'])


if __name__=='__main__':main()
