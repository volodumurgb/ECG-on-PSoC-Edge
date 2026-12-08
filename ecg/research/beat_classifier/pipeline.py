"""Event-level PC pipeline evaluation with atomic per-record resume checkpoints."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from events import align,atomic_json,digest,metrics,summarize
from model import CLASSES,FS,SYMBOLS,WINDOW,load_model,model_input,rr_context
from prepare import read_record
from quality import assess,continuous_intervals
from train import predictions

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'qrs'))
from compare import native_detectors,detect,detection_score,match


def evaluate(signal, refs, symbols, peaks, model, quality=None):
    starts=peaks-128
    valid=(starts>=0)&(starts+256<=len(signal))
    kept=peaks[valid]
    raw=signal[starts[valid,None]+np.arange(256)]
    accepted,reasons,_=assess(raw,quality)
    logits=predictions(model,torch.from_numpy(model_input(raw,rr_context(peaks,getattr(model,'rr_mode','ema'))[valid]))) if len(raw) else np.empty((0,4))
    prob=torch.softmax(torch.from_numpy(logits),dim=1).numpy()
    pred=logits.argmax(1) if len(raw) else np.array([],dtype=int)
    pred[~accepted]=4
    return {int(p):int(c) for p,c in zip(kept,pred)},dict(zip(map(int,kept),reasons)),dict(zip(map(int,kept),prob.tolist()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True,type=Path)
    p.add_argument('--checkpoint',type=Path,default=HERE/'artifacts/compact.pth')
    p.add_argument('--split',choices=['train','validation','test'],default='test')
    p.add_argument('--records',nargs='+')
    p.add_argument('--mode',choices=['reference','hamilton','pan-tompkins'],default='hamilton')
    p.add_argument('--quality',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--waveforms',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(4)
    manifest=json.loads((HERE/'artifacts/dataset_manifest.json').read_text())
    records=a.records or manifest['split_records'][a.split]
    groups=[{'201' if r=='202' else r for r in ids} for ids in manifest['split_records'].values()]
    assert sum(map(len,groups))==len(set.union(*groups)), 'Patient leakage'
    quality=json.loads(a.quality.read_text()) if a.quality else None
    meta={'schema_version':2,'records':records,'split':a.split,'evaluation_scope':'historical held-out comparison' if a.split=='test' else a.split,
          'mode':a.mode,'hardware':False,'fs_hz':FS,'counts_per_mv':1024,'resample':'scipy resample_poly 5/9; annotations floor(sample*5/9)',
          'label_mapping':SYMBOLS,'class_order':list(CLASSES),'checkpoint_sha256':digest(a.checkpoint),
          'quality':quality,'tolerance_samples':30,'window_samples':256,'pre_r_samples':128,'post_r_samples':127,
          'split_manifest_sha256':digest(HERE/'artifacts/dataset_manifest.json'),
          'detector_source_sha256':digest(HERE.parents[1]/'firmware/proj_cm33_ns/qrs/hamilton.c'),
          'source_data':str(a.data_dir.resolve()),'waveforms':a.waveforms,
          'software':{'torch':str(torch.__version__),'numpy':np.__version__}}
    if a.resume:
        if json.loads((a.output/'metadata.json').read_text())!=meta:
            p.error('Resume metadata differs; use a new run directory')
    else:
        a.output.mkdir(parents=True,exist_ok=False)
        atomic_json(a.output/'metadata.json',meta)
    (a.output/'records').mkdir(exist_ok=True)
    (a.output/'waveforms').mkdir(exist_ok=True)
    native=native_detectors(a.output) if a.mode!='reference' else None
    model=load_model(a.checkpoint)
    for rid in records:
        if (a.output/'records'/f'{rid}.json').exists(): continue
        signal,refs,symbols=read_record(a.data_dir,rid)
        peaks=refs if a.mode=='reference' else detect(signal,a.mode,native)[0]
        pred,reasons,prob=evaluate(signal,refs,symbols,peaks,model,quality)
        events=align(rid,refs,symbols,peaks,pred,len(signal),reasons,prob)
        pairs=match(refs,peaks,30)
        value={'record':rid,'events':events,'metrics':metrics(events,len(signal)/FS),
               'quality_intervals':continuous_intervals(signal) if quality else [],
               'qrs_150ms':detection_score(len(refs),len(peaks),peaks[pairs[:,1]]-refs[pairs[:,0]]),
               'source_sha256':{ext:digest(a.data_dir/f'{rid}.{ext}') for ext in ['hea','dat','atr']}}
        if a.waveforms: np.savez_compressed(a.output/'waveforms'/f'{rid}.npz',signal=signal)
        atomic_json(a.output/'records'/f'{rid}.json',value)
        # Keep a useful summary even if interrupted after the next record begins.
        summary=summarize(a.output,meta)
        print(rid, value['metrics']['classes']['V'],flush=True)
    summary=summarize(a.output,meta)
    print(json.dumps(summary['classes']['V'],indent=2))


if __name__=='__main__': main()
