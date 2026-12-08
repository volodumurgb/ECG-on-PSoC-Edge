"""Isolate streaming state from host/target INT8 kernel rounding differences."""
import argparse
import json
from pathlib import Path

import numpy as np
from events import atomic_json


def prepare(a):
    from model import model_input,rr_context
    differences=json.loads((a.run/'parity_differences.json').read_text())
    raw=[];rr=[];record=[];peaks=[];stream=[];host=[]
    for e in differences:
        rid=e['record'];p=e['peak'];r=json.loads((a.source/'records'/f'{rid}.json').read_text())
        detected=np.array(sorted({x['detected_peak_sample'] for x in r['events'] if x['detected_peak_sample'] is not None}))
        with np.load(a.source/'waveforms'/f'{rid}.npz') as d:signal=d['signal']
        raw.append(signal[p-128:p+128]);rr.append(rr_context(detected)[np.searchsorted(detected,p)])
        record.append(rid);peaks.append(p);stream.append(e['board']['predicted_class']);host.append(e['host']['predicted_class'])
    raw=np.array(raw);rr=np.array(rr,dtype=np.uint16)
    np.savez_compressed(a.output,raw=raw,rr=rr,x=model_input(raw,rr),record=record,peak=peaks,stream=stream,host=host)


def host(a):
    import tensorflow as tf
    rows=[]
    with np.load(a.output) as d:
        for resolver in [tf.lite.experimental.OpResolverType.AUTO,tf.lite.experimental.OpResolverType.BUILTIN_REF]:
            it=tf.lite.Interpreter(model_path=str(a.tflite),experimental_op_resolver_type=resolver,num_threads=1);it.allocate_tensors()
            inp,out=it.get_input_details()[0],it.get_output_details()[0];s,z=inp['quantization']
            x=np.clip(np.rint(d['x'].transpose(0,2,1)[:,None]/s)+z,-128,127).astype(np.int8)
            for i,row in enumerate(x):
                it.set_tensor(inp['index'],row[None]);it.invoke();q=it.get_tensor(out['index'])[0];order=np.sort(q.astype(int))
                rows.append({'record':str(d['record'][i]),'peak':int(d['peak'][i]),'resolver':str(resolver),
                             'host_prediction':['N','S','V','B'][q.argmax()],'stream_prediction':str(d['stream'][i]),
                             'quantized_logits':q.astype(int).tolist(),'top_two_gap_lsb':int(order[-1]-order[-2]),'output_scale':out['quantization'][0]})
    atomic_json(a.output.with_suffix('.host.json'),rows);print(json.dumps(rows,indent=2))


def target(a):
    from benchmark import target
    with np.load(a.output) as d:
        values,_=target(a.port,d['raw'],d['rr'],8,5)
        rows=[{'record':str(r),'peak':int(p),'stream_prediction':str(s),'host_auto_prediction':str(h),
               'direct_target_prediction':['N','S','V','B','unusable'][int(v[1])],'npu_cycles':int(v[2])}
              for r,p,s,h,v in zip(d['record'],d['peak'],d['stream'],d['host'],values)]
    atomic_json(a.output.with_suffix('.target.json'),rows);print(json.dumps(rows,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','host','target'])
    p.add_argument('--run',type=Path);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tflite',type=Path);p.add_argument('--port');a=p.parse_args();globals()[a.stage](a)
