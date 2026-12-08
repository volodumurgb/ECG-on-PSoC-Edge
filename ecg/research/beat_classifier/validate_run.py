"""Validate event conservation and CSV metric reproducibility; optional schema fix.

--fix-derived-fields corrects the early prototype's theoretical availability
field to window_complete_sample, with an audit trail. It never changes reference
peaks, detected peaks, true/predicted classes, UART measurements or waveforms.
"""
import argparse
import csv
import json
from pathlib import Path

from events import atomic_json,digest,metrics,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--fix-derived-fields',action='store_true')
    p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    meta=json.loads((a.run/'metadata.json').read_text());allrows=[];seconds=0;changes=[]
    for path in sorted((a.run/'records').glob('*.json')):
        r=json.loads(path.read_text());before=digest(path)
        refs=[e['reference_peak_sample'] for e in r['events'] if e['reference_peak_sample'] is not None]
        detected=[e['detected_peak_sample'] for e in r['events'] if e['detected_peak_sample'] is not None]
        assert len(refs)==len(set(refs)),f'Duplicate reference in {path}'
        assert len(detected)==len(set(detected)),f'Duplicate detection in {path}'
        for e in r['events']:
            assert abs(e['sample_index']/200-e['time_s'])<1e-8
            if a.fix_derived_fields:
                e['window_complete_sample']=e['detected_peak_sample']+127 if e['detected_peak_sample'] is not None else None
                e['prediction_available_sample']=None
                e['timing_scope']='window_complete_sample is a data-collection bound; availability requires execution/transport timing'
        recomputed=metrics(r['events'],r['metrics']['signal_seconds'])
        assert recomputed['classes']==r['metrics']['classes'],f'Class metrics do not reproduce: {path}'
        if a.fix_derived_fields:
            r['metrics']=recomputed;atomic_json(path,r)
            if digest(path)!=before:changes.append({'record':r['record'],'before_sha256':before,'after_sha256':digest(path)})
        allrows+=r['events'];seconds+=r['metrics']['signal_seconds']
    if a.fix_derived_fields:
        summarize(a.run,meta)
        if changes:atomic_json(a.run/'derived_field_corrections.json',{'scope':'computed field semantics and coverage denominator only; measured events unchanged','records':changes})
    saved=json.loads((a.run/'summary.json').read_text());computed=metrics(allrows,seconds)
    assert computed['classes']==saved['classes']
    if a.require_complete:assert saved['complete'],'Run is incomplete'
    with (a.run/'events.csv').open(encoding='utf-8',newline='') as f:
        csvrows=list(csv.DictReader(f))
    assert len(csvrows)==len(allrows)
    for row in csvrows:
        row['quality_reasons']=json.loads(row['quality_reasons'])
        row['reference_window_complete']=row['reference_window_complete']=='True'
    assert metrics(csvrows,seconds)['classes']==computed['classes'],'CSV class metrics differ'
    result={'valid':True,'records':len(list((a.run/'records').glob('*.json'))),'events':len(allrows),
            'signal_seconds':seconds,'complete':saved['complete'],'csv_reproduces_classes':True,
            'checks':['unique references','unique detections','sample/time units','class metrics from event JSON','class metrics from CSV'],
            'derived_fields_corrected':len(changes)}
    atomic_json(a.run/'validation.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
