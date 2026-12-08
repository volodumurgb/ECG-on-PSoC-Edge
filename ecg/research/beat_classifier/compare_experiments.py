"""Freeze a validation-only model decision, then publish historical comparisons.

Main operating point is four-way argmax. Separate validation margin curves compare
V recall at the baseline's FP budget; those thresholds are not deployed implicitly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from events import atomic_json,csv_rows,digest
from model import load_model,model_input
from train import predictions,report

HERE=Path(__file__).resolve().parent


def metrics(y,pred,hours):
    r=report(y,pred);tp=int(np.sum((y==2)&(pred==2)));fp=int(np.sum((y!=2)&(pred==2)))
    r['V_counts']={'tp':tp,'fp':fp,'fn':int(np.sum((y==2)&(pred!=2))),'fp_per_hour':fp/hours,'hours':hours}
    return r


def operating_point(logits,y,budget,hours):
    margin=logits[:,2]-np.max(logits[:,[0,1,3]],axis=1)
    # Sort once. Thresholds include all distinct decisions without an O(N²) sweep.
    order=np.argsort(-margin,kind='stable');pos=(y[order]==2).astype(int);tp=np.cumsum(pos);fp=np.cumsum(1-pos)
    ends=np.r_[np.flatnonzero(np.diff(margin[order])!=0),len(y)-1]
    valid=ends[fp[ends]<=budget]
    best=int(valid[np.argmax(tp[valid])]) if len(valid) else None
    if best is None:return {'threshold':float(margin.max()+1),'tp':0,'fp':0,'recall':0.,'fp_per_hour':0.}
    return {'threshold':float(margin[order[best]]),'tp':int(tp[best]),'fp':int(fp[best]),
            'recall':float(tp[best]/max(np.sum(y==2),1)),'fp_per_hour':float(fp[best]/hours)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--median-data',type=Path,required=True)
    p.add_argument('--detected-data',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);a.output.mkdir(parents=True,exist_ok=False)
    candidates={'historical_8k':HERE/'artifacts/compact.pth'}
    candidates.update({p.parent.name:p.parent/'model.pth' for p in sorted(a.models.glob('*/result.json'))})
    # Same reference windows for architecture/feature comparisons. Detector-trained
    # models are still assessed on this common validation set before selection.
    cache={}
    def dataset(split,mode):
        key=(split,mode)
        if key not in cache:
            path=(a.median_data if mode=='median8' else HERE/'data')/(split+'.npz')
            with np.load(path) as d:
                cache[key]=(torch.from_numpy(model_input(d['raw'],d['rr'])),d['y'].copy(),np.unique(d['record']))
        return cache[key]
    import wfdb
    def hours(records):
        return sum((lambda h:h.sig_len/h.fs)(wfdb.rdheader(str(a.data_dir/r))) for r in records)/3600
    validation={};logits_by_name={}
    for name,path in candidates.items():
        m=load_model(path);x,y,records=dataset('validation',getattr(m,'rr_mode','ema'))
        logits=predictions(m,x);logits_by_name[name]=logits
        validation[name]={'checkpoint':str(path.resolve()),'sha256':digest(path),'parameters':sum(p.numel() for p in m.parameters()),
                          'rr_mode':getattr(m,'rr_mode','ema'),'reference':metrics(y,logits.argmax(1),hours(records))}
    budget=validation['historical_8k']['reference']['V_counts']['fp']
    for name,v in validation.items():v['matched_fp_budget']=operating_point(logits_by_name[name],y,budget,hours(records))
    baseline_macro=validation['historical_8k']['reference']['macro_f1']
    eligible=[name for name,v in validation.items() if v['reference']['macro_f1']>=baseline_macro-.02]
    best=max(validation[n]['reference']['classes']['V']['f1-score'] for n in eligible)
    shortlist=[n for n in eligible if validation[n]['reference']['classes']['V']['f1-score']>=best-.02]
    selected=min(shortlist,key=lambda n:(validation[n]['parameters'],-validation[n]['reference']['classes']['V']['f1-score']))
    decision={'selected':selected,'checkpoint':validation[selected]['checkpoint'],'sha256':validation[selected]['sha256'],
              'rule':'reference validation macro-F1 >= historical baseline - .02; smallest model within .02 of best validation V F1, then best V F1; four-way argmax',
              'validation_records':records.tolist(),'fresh_independent_final_evaluation':False,
              'historical_test_read_before_decision':False,'validation':validation,
              'threshold_scope':'matched-FP margin thresholds are analysis only; embedded export keeps argmax'}
    atomic_json(a.output/'decision.json',decision)
    print('FROZEN VALIDATION DECISION:',selected,flush=True)
    # Historical comparisons occur only after the decision is on disk.
    comparison=[]
    for name,path in candidates.items():
        m=load_model(path);x,y,records=dataset('test',getattr(m,'rr_mode','ema'))
        logits=predictions(m,x);score=metrics(y,logits.argmax(1),hours(records))
        np.savez_compressed(a.output/(name+'_test_predictions.npz'),logits=logits,y=y)
        comparison.append({'name':name,'parameters':validation[name]['parameters'],'selected':name==selected,
                           'validation':validation[name],'historical_test_reference':score})
        print(name,score['classes']['V'],flush=True)
    atomic_json(a.output/'comparison.json',{'scope':'complete reference-centered mapped beats; excluded annotations and boundary beats require event pipeline for conservative FP and recall',
                'selection':decision,'models':comparison})
    csv_rows(a.output/'comparison.csv',[{'model':v['name'],'parameters':v['parameters'],'selected':v['selected'],
             'validation_macro_f1':v['validation']['reference']['macro_f1'],
             'validation_v_f1':v['validation']['reference']['classes']['V']['f1-score'],
             **v['historical_test_reference']['classes']['V'],**v['historical_test_reference']['V_counts']} for v in comparison])


if __name__=='__main__':main()
