"""Create an offline interactive ECG HTML report and reproducible CSV/JSON exports.

python research/beat_classifier/analytics.py --run <completed-or-partial-run> --output <report.html>
Older aggregate-only JSON runs are supported; absent waveforms/events are explicit.
No server, CDN, telemetry, or network connection is required by the report.
"""
import argparse
import base64
import html
import json
from pathlib import Path
import shutil

import numpy as np

from events import atomic_json,csv_rows,metrics


def safe_json(value):
    return json.dumps(value,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')


def generate(run,output,benchmarks=(),quality=None,compare_runs=(),model_comparison=None,hardware_parity=None):
    run,output=Path(run),Path(output)
    data={'records':{},'benchmarks':[],'quality':None,'legacy':{},'legacy_classifier':None,'summary':None,'metadata':{},
          'pipeline_comparisons':[],'model_comparison':None,'hardware_parity':None}
    export=output.with_suffix('')
    export=export.parent/(export.name+'_exports')
    export.mkdir(parents=True,exist_ok=True)
    paths=sorted((run/'records').glob('*.json')) if run.is_dir() else []
    all_events=[];intervals=[]
    rows=[]
    for path in paths:
        r=json.loads(path.read_text(encoding='utf-8'))
        rid=r['record']; events=r['events']; all_events+=events
        intervals.extend({'record':rid,**q} for q in r.get('quality_intervals',[]))
        waveform=run/'waveforms'/f'{rid}.npz'
        encoded=None
        if waveform.exists():
            with np.load(waveform) as d:
                encoded=base64.b64encode(d['signal'].astype('<i2').tobytes()).decode('ascii')
        m=metrics(events,r['metrics']['signal_seconds'])
        data['records'][rid]={'events':events,'waveform':encoded,'metrics':m,'qrs':r.get('qrs_150ms'),
                              'quality_intervals':r.get('quality_intervals',[])}
        rows.extend({'record':rid,'signal_seconds':m['signal_seconds'],'class_name':c,**v} for c,v in m['classes'].items())
    if paths:
        data['summary']=metrics(all_events,sum(v['metrics']['signal_seconds'] for v in data['records'].values()))
        if (run/'metadata.json').exists(): data['metadata']=json.loads((run/'metadata.json').read_text())
        completed=set(data['records'])
        data['summary']['complete']=completed==set(data['metadata'].get('records',[]))
        data['summary']['completed_records']=sorted(completed)
        csv_rows(export/'events.csv',all_events)
        atomic_json(export/'events.json',all_events)
        atomic_json(export/'quality_intervals.json',intervals)
        csv_rows(export/'quality_intervals.csv',intervals)
        csv_rows(export/'per_record_metrics.csv',rows)
        atomic_json(export/'per_record_metrics.json',rows)
    else:
        legacy_paths=[run] if run.is_file() else sorted(run.glob('*.json'))
        for path in legacy_paths:
            old=json.loads(path.read_text(encoding='utf-8'))
            data['legacy'][path.name]=old
            for key in ('reference_peaks','test_reference_peaks'):
                if isinstance(old.get(key),dict) and 'confusion' in old[key]:
                    data['legacy_classifier']={'source':path.name,'scope':key,**old[key]}
    for path in benchmarks:
        data['benchmarks'].append({'source':str(path),'data':json.loads(Path(path).read_text(encoding='utf-8'))})
    if quality: data['quality']=json.loads(Path(quality).read_text(encoding='utf-8'))
    for path in compare_runs:
        path=Path(path)
        data['pipeline_comparisons'].append({'source':str(path),'data':json.loads((path/'summary.json').read_text(encoding='utf-8'))})
    if model_comparison:data['model_comparison']=json.loads(Path(model_comparison).read_text(encoding='utf-8'))
    if hardware_parity:data['hardware_parity']=json.loads(Path(hardware_parity).read_text(encoding='utf-8'))
    atomic_json(export/'aggregate_metrics.json',data['summary'] or data['legacy'])
    atomic_json(export/'benchmark_metadata.json',{'run':data['metadata'],'benchmarks':data['benchmarks']})
    atomic_json(export/'quality.json',data['quality'])
    atomic_json(export/'comparisons.json',{'pipelines':data['pipeline_comparisons'],'models':data['model_comparison'],'hardware_parity':data['hardware_parity']})
    template=Path(__file__).with_name('analytics_template.html').read_text(encoding='utf-8')
    # Each record remains serialized until selected, to limit decoded waveform memory.
    record_scripts='\n'.join(f'<script type="application/json" id="record-{html.escape(rid)}">{safe_json(r)}</script>' for rid,r in data['records'].items())
    info={k:v for k,v in data.items() if k!='records'}
    info['record_ids']=list(data['records'])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(template.replace('__INFO__',safe_json(info)).replace('__RECORDS__',record_scripts),encoding='utf-8')
    print(f'{output.resolve()} ({output.stat().st_size/1024/1024:.1f} MiB); exports: {export.resolve()}')
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--benchmark',type=Path,action='append',default=[])
    p.add_argument('--quality',type=Path)
    p.add_argument('--compare-run',type=Path,action='append',default=[])
    p.add_argument('--model-comparison',type=Path)
    p.add_argument('--hardware-parity',type=Path)
    a=p.parse_args();generate(a.run,a.output,a.benchmark,a.quality,a.compare_run,a.model_comparison,a.hardware_parity)
