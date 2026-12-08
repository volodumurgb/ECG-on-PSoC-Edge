"""Cheap, explainable beat-window SQI. Original ADC counts remain unchanged.

Artifact thresholds are fit on validation ECG, not test data. Noise identity/SNR
are controlled stress conditions, not clinical unusability labels. A high SQI
does not imply a confident class prediction.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from events import atomic_json, digest

HERE = Path(__file__).resolve().parent
FEATURES = ('hf_ratio', 'baseline_shift_ratio', 'step_ratio', 'constant_fraction')


def features(raw):
    x=np.asarray(raw,dtype=np.float64).reshape(-1,256)
    std=np.maximum(x.std(1),1.0)
    diff=np.diff(x,axis=1)
    hf=np.diff(x,n=2,axis=1)
    return {'flatline':np.ptp(x,axis=1)==0,
            'saturation':np.sum((x==-32768)|(x==32767),axis=1)>=4,
            'signal_loss':np.max(np.abs(x),axis=1)<=1,
            'hf_ratio':np.sqrt(np.mean(hf*hf,axis=1))/std,
            'baseline_shift_ratio':np.abs(x[:,:32].mean(1)-x[:,-32:].mean(1))/std,
            'step_ratio':np.max(np.abs(diff),axis=1)/std,
            'constant_fraction':np.mean(diff==0,axis=1)}


def assess(raw, config=None, multiplier=1.0):
    f=features(raw)
    n=len(f['flatline'])
    reasons=[[] for _ in range(n)]
    for name in ('flatline','saturation'):
        for i in np.flatnonzero(f[name]):
            reasons[i].append(name)
    if config:
        for name in ('signal_loss',):
            for i in np.flatnonzero(f[name]):
                reasons[i].append(name)
        for name,threshold in config['thresholds'].items():
            for i in np.flatnonzero(f[name]>threshold*multiplier):
                reasons[i].append(name)
    return np.array([not r for r in reasons]),reasons,f


def continuous_intervals(signal):
    """Same simple 256-sample CM33 block checks; independent of peak detections."""
    blocks=len(signal)//256
    if blocks==0:return []
    f=features(np.asarray(signal[:blocks*256]).reshape(-1,256))
    result=[]
    for i in range(blocks):
        reasons=[name for name in ('flatline','saturation','signal_loss') if f[name][i]]
        if reasons:result.append({'start_sample':i*256,'duration_samples':256,'start_s':i*1.28,'duration_s':1.28,'reasons':reasons})
    return result


def fit(args):
    with np.load(args.validation) as d:
        f=features(d['raw'])
        thresholds={name:float(np.quantile(f[name],0.9995)) for name in FEATURES}
        # Wide/unusual true V complexes must not set off an amplitude/width rule.
        # Constrain validation V losses to zero; only 76 V beats are available.
        for name in FEATURES:
            thresholds[name]=max(thresholds[name],float(f[name][d['y']==2].max())*1.01)
        config={'version':1,'fs_hz':200,'window_samples':256,'thresholds':thresholds,
                'fit_data_sha256':digest(args.validation),'fit_records':np.unique(d['record']).tolist(),
                'quantile':0.9995,'validation_v_count':int(np.sum(d['y']==2)),
                'scope':'heuristic artifact candidates; validation-only thresholds; no target analog recordings',
                'features':{'hf_ratio':'RMS second difference / population std',
                            'baseline_shift_ratio':'absolute difference of first/last 32-sample means / std',
                            'step_ratio':'max absolute first difference / std',
                            'constant_fraction':'fraction of exactly identical adjacent ADC samples'}}
        accepted,reasons,_=assess(d['raw'],config)
        config['validation_accepted_coverage']=float(accepted.mean())
        config['validation_v_rejected']=int(np.sum(~accepted&(d['y']==2)))
    atomic_json(args.output,config)
    print(json.dumps(config,indent=2))


def stress(args):
    import csv
    import torch
    from scipy.signal import resample_poly
    import wfdb
    from model import load_model,model_input
    from train import predictions
    from events import csv_rows
    torch.set_num_threads(4)
    config=json.loads(args.config.read_text())
    model=load_model(args.checkpoint)
    rows=[]
    args.output.mkdir(parents=True,exist_ok=False)
    event_file=(args.output/'quality_events.csv').open('w',encoding='utf-8',newline='')
    event_fields=['split','artifact','snr_db','record','sample_index','time_s','array_index','noise_offset_sample','true_class',
                  'predicted_class_before_quality','predicted_class','status','quality_reasons',*FEATURES,'flatline','saturation','signal_loss']
    event_writer=csv.DictWriter(event_file,event_fields);event_writer.writeheader()
    for split,path in [('validation',args.validation),('historical_test',args.test)]:
        with np.load(path) as d:
            # NpzFile indexing decompresses on every access; cache metadata once.
            record_values=d['record'];peak_values=d['peak']
            # All clean windows; reproducible subset of up to 4096 for each noisy condition.
            rng=np.random.default_rng(20261119)
            ix=np.sort(rng.choice(len(d['y']),min(4096,len(d['y'])),replace=False))
            for artifact in ('clean','bw','em','ma','flatline','saturation','dropout','baseline_step'):
                levels=[None] if artifact not in ('bw','em','ma') else [24,12,6,0,-6]
                for snr in levels:
                    raw=d['raw'][ix].astype(np.float64)
                    starts=np.full(len(raw),-1)
                    if artifact in ('bw','em','ma'):
                        rec=wfdb.rdrecord(str(args.noise_dir/artifact),channels=[0])
                        noise=resample_poly(rec.p_signal[:,0],5,9)
                        # Disjoint noise halves for tuning vs historical stress comparison.
                        noise=np.array_split(noise,2)[split!='validation']
                        starts=rng.integers(0,len(noise)-256,len(raw))
                        n=noise[starts[:,None]+np.arange(256)]
                        n-=n.mean(1,keepdims=True)
                        raw+=n*(raw.std(1,keepdims=True)/(np.maximum(n.std(1,keepdims=True),1e-12)*10**(snr/20)))
                    elif artifact=='flatline': raw[:]=0
                    elif artifact=='saturation': raw[:,100:110]=32767
                    elif artifact=='dropout': raw[:,60:180]=0
                    elif artifact=='baseline_step': raw[:,128:]+=4*raw.std(1,keepdims=True)
                    raw=np.clip(np.rint(raw),-32768,32767).astype(np.int16)
                    pred=predictions(model,torch.from_numpy(model_input(raw,d['rr'][ix]))).argmax(1)
                    y=d['y'][ix]
                    for multiplier in (0.75,1.0,1.5,2.0):
                        accepted,reasons,f=assess(raw,config,multiplier)
                        v=y==2; correct=(pred==2)&v; tp=int(np.sum(correct&accepted))
                        fp=int(np.sum((pred==2)&~v&accepted)); total=int(v.sum())
                        rows.append({'split':split,'artifact':artifact,'snr_db':snr,'threshold_multiplier':multiplier,
                          'windows':len(y),'accepted':int(accepted.sum()),'coverage':float(accepted.mean()),
                          'v_reference':total,'v_tp':tp,'v_fp':fp,'v_recall_including_rejections':tp/max(total,1),
                          'v_recall_accepted':tp/max(int(np.sum(v&accepted)),1),
                          'v_lost_quality':int(np.sum(v&~accepted)),
                          'v_precision_accepted':tp/max(tp+fp,1),
                          'v_lost_by_rule':{r:int(np.sum(v&np.array([r in rs for rs in reasons]))) for r in (*FEATURES,'flatline','saturation','signal_loss')}})
                        if multiplier==1.0:
                            for j,index in enumerate(ix):
                                event_writer.writerow({'split':split,'artifact':artifact,'snr_db':snr,'record':str(record_values[index]),
                                    'sample_index':int(peak_values[index]),'time_s':int(peak_values[index])/200,'array_index':int(index),
                                    'noise_offset_sample':int(starts[j]) if starts[j]>=0 else None,
                                    'true_class':['N','S','V','B'][y[j]],'predicted_class_before_quality':['N','S','V','B'][pred[j]],
                                    'predicted_class':['N','S','V','B'][pred[j]] if accepted[j] else None,
                                    'status':'accepted' if accepted[j] else 'rejected','quality_reasons':json.dumps(reasons[j]),
                                    **{k:bool(f[k][j]) if f[k].dtype==bool else float(f[k][j]) for k in (*FEATURES,'flatline','saturation','signal_loss')}})
                            event_file.flush()
    event_file.close()
    atomic_json(args.output/'quality_stress.json',{'label_source':'controlled additive noise/SNR or synthetic corruption; no expert usable/unusable labels',
                'seed':20261119,'dataset_sha256':{'validation':digest(args.validation),'test':digest(args.test)},
                'events_file':'quality_events.csv','events_scope':'threshold multiplier 1; other multiplier decisions reconstruct from saved features',
                'noise_scope':'independent noise segment per reference-centered window; disjoint noise halves for validation/test; offset in half at 200 Hz',
                'noise_sha256':{str(p.name):digest(p) for p in args.noise_dir.glob('*') if p.suffix in ('.hea','.dat')},
                'scope':'reference-centered subset; test is historical; no detector in this experiment',
                'config':config,'rows':rows,'checkpoint_sha256':digest(args.checkpoint)})
    csv_rows(args.output/'quality_stress.csv',rows)
    print(f'Saved {len(rows)} quality conditions to {args.output}')


def export(args):
    config=json.loads(args.config.read_text())
    names={'hf_ratio':'HF','baseline_shift_ratio':'BASELINE','step_ratio':'STEP','constant_fraction':'CONSTANT'}
    lines=['/* Generated by quality.py export from validation-only thresholds. */',
           '#ifndef ECG_QUALITY_THRESHOLDS_H','#define ECG_QUALITY_THRESHOLDS_H']
    lines += [f'#define ECG_SQI_{names[k]} {v:.17g}' for k,v in config['thresholds'].items()]
    lines+=['#endif','']
    args.output.write_text('\n'.join(lines),encoding='ascii')
    print(args.output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','stress','export'])
    p.add_argument('--validation',type=Path,default=HERE/'data/validation.npz')
    p.add_argument('--test',type=Path,default=HERE/'data/test.npz')
    p.add_argument('--checkpoint',type=Path,default=HERE/'artifacts/compact.pth')
    p.add_argument('--noise-dir',type=Path,default=HERE.parents[2]/'data/nstdb')
    p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); globals()[a.stage](a)
