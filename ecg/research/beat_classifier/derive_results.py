"""Derive a quality-off ablation and descriptive PR comparison from saved logits.

Threshold curves are retrospective descriptive analysis, never deployed settings.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from events import atomic_json,metrics,summarize,csv_rows,digest


def quality_off(source,output):
    output.mkdir(parents=True,exist_ok=False)
    meta=json.loads((source/'metadata.json').read_text())
    meta.update({'quality':None,'waveforms':False,'derived_from':str(source.resolve()),
                 'derivation':'restore argmax from saved probabilities for soft SQI rejections; retain flatline/saturation'})
    atomic_json(output/'metadata.json',meta)
    for path in sorted((source/'records').glob('*.json')):
        r=json.loads(path.read_text())
        for e in r['events']:
            if e['quality_status']=='unusable' and not set(e['quality_reasons'])&{'flatline','saturation'}:
                e['predicted_class']=['N','S','V','B'][np.argmax(e['probabilities'])]
                e['quality_status']='usable';e['quality_reasons']=[]
                if e['status']=='rejected':e['status']='classified'
        r['metrics']=metrics(r['events'],r['metrics']['signal_seconds']);r['quality_intervals']=[]
        atomic_json(output/'records'/path.name,r)
    return summarize(output,meta)


def curve(source):
    allrows=[];seconds=0
    for p in sorted((source/'records').glob('*.json')):
        r=json.loads(p.read_text());allrows+=r['events'];seconds+=r['metrics']['signal_seconds']
    count=sum(e['true_class']=='V' for e in allrows)
    rows=[e for e in allrows if e['probabilities'] and e['quality_status']=='usable']
    prob=np.asarray([e['probabilities'] for e in rows]);margin=np.log(np.maximum(prob[:,2],1e-30))-np.log(np.maximum(prob[:,[0,1,3]].max(1),1e-30))
    positive=np.array([e['true_class']=='V' and e['status']=='classified' for e in rows])
    order=np.argsort(-margin,kind='stable');tp=np.cumsum(positive[order]);fp=np.cumsum(~positive[order])
    ends=np.r_[np.flatnonzero(np.diff(margin[order])!=0),len(rows)-1]
    output=[]
    for target in [.8,.85,.9,.935,.95,.97]:
        possible=ends[tp[ends]/max(count,1)>=target]
        if not len(possible):continue
        at=possible[0];t=int(tp[at]);f=int(fp[at])
        output.append({'target_recall':target,'realized_recall':t/count,'tp':t,'fp':f,
                       'false_positives_per_hour':f/(seconds/3600),'precision':t/max(t+f,1),
                       'margin_threshold':float(margin[order[at]])})
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--quality-off',type=Path);p.add_argument('--compare',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.quality_off:print(quality_off(a.source,a.quality_off)['classes']['V'])
    if a.compare:
        rows=[{'run':str(run.resolve()),**r} for run in (a.source,a.compare) for r in curve(run)]
        atomic_json(a.output,{'scope':'retrospective descriptive historical-test curve; thresholds not used in model selection or deployment','rows':rows})
        csv_rows(a.output.with_suffix('.csv'),rows)
