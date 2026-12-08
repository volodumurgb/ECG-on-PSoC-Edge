"""Three-runtime bridge: prepare (research Python), predict (TF Python), assemble.

Uses the same detected peaks, causal RR context, raw windows and SQI as the saved
float run. No test data are used to choose quantization or thresholds.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from events import atomic_json,digest,metrics,summarize


def prepare(a):
    from model import load_model,model_input,rr_context
    model=load_model(a.checkpoint)
    a.output.mkdir(parents=True,exist_ok=False)
    meta=json.loads((a.run/'metadata.json').read_text())
    if meta['checkpoint_sha256']!=digest(a.checkpoint):raise ValueError('Checkpoint differs from saved float run')
    xs=[];records=[];peaks_all=[];float_pred=[]
    for path in sorted((a.run/'records').glob('*.json')):
        r=json.loads(path.read_text());by_peak={e['detected_peak_sample']:e for e in r['events'] if e['detected_peak_sample'] is not None}
        with np.load(a.run/'waveforms'/f"{r['record']}.npz") as d:signal=d['signal']
        peaks=np.array(sorted(by_peak));valid=(peaks>=128)&(peaks<=len(signal)-128)
        raw=signal[peaks[valid,None]-128+np.arange(256)]
        xs.append(model_input(raw,rr_context(peaks,getattr(model,'rr_mode','ema'))[valid]))
        records.extend([r['record']]*len(raw));peaks_all.extend(peaks[valid].tolist())
        float_pred.extend(int(np.argmax(by_peak[int(p)]['probabilities'])) for p in peaks[valid])
    np.savez_compressed(a.output/'inputs.npz',x=np.concatenate(xs),record=records,peak=peaks_all,float_pred=float_pred)
    atomic_json(a.output/'provenance.json',{'float_run':str(a.run.resolve()),'float_metadata_sha256':digest(a.run/'metadata.json'),
                'checkpoint_sha256':digest(a.checkpoint),'input_sha256':digest(a.output/'inputs.npz')})


def predict(a):
    import tensorflow as tf
    it=tf.lite.Interpreter(model_path=str(a.tflite),num_threads=1);it.allocate_tensors()
    inp=it.get_input_details()[0];out=it.get_output_details()[0];scale,zp=inp['quantization']
    with np.load(a.output/'inputs.npz') as d:
        x=d['x'].transpose(0,2,1)
        if len(inp['shape'])==4:x=x[:,None]
        x=np.clip(np.rint(x/scale)+zp,-128,127).astype(np.int8)
        logits=[]
        for row in x:
            it.set_tensor(inp['index'],row[None]);it.invoke();logits.append(it.get_tensor(out['index'])[0])
        logits=np.array(logits);pred=logits.argmax(1)
        real=(logits.astype(np.float64)-out['quantization'][1])*out['quantization'][0]
        np.savez_compressed(a.output/'predictions.npz',logits=real,pred=pred,record=d['record'],peak=d['peak'])
        atomic_json(a.output/'parity.json',{'windows':len(x),'same_class':int(np.sum(pred==d['float_pred'])),
                     'class_agreement':float(np.mean(pred==d['float_pred'])),'tflite_sha256':digest(a.tflite),
                     'tensorflow':tf.__version__,'scope':'host TFLite CPU INT8 on every complete detector-triggered window'})


def assemble(a):
    dest=a.output/'run';dest.mkdir(exist_ok=False)
    with np.load(a.output/'predictions.npz') as d:
        lookup={(str(r),int(p)):(int(c),l) for r,p,c,l in zip(d['record'],d['peak'],d['pred'],d['logits'])}
    meta=json.loads((a.run/'metadata.json').read_text());meta.update({'quantized':True,'float_source':str(a.run.resolve()),
                 'quantized_parity':json.loads((a.output/'parity.json').read_text())})
    atomic_json(dest/'metadata.json',meta)
    for path in sorted((a.run/'records').glob('*.json')):
        r=json.loads(path.read_text())
        for e in r['events']:
            key=(r['record'],e['detected_peak_sample'])
            if key not in lookup:continue
            pred,logits=lookup[key];prob=np.exp(logits-logits.max());prob/=prob.sum();e['probabilities']=prob.tolist()
            if e['quality_status']=='usable':e['predicted_class']=['N','S','V','B'][pred]
        r['metrics']=metrics(r['events'],r['metrics']['signal_seconds']);atomic_json(dest/'records'/path.name,r)
    shutil.copytree(a.run/'waveforms',dest/'waveforms')
    print(summarize(dest,meta)['classes']['V'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','predict','assemble'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--tflite',type=Path)
    a=p.parse_args();globals()[a.stage](a)
