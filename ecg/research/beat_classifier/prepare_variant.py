"""Separate experiments: detected-peak training windows or causal median-eight RR.

Same patient split, labels, scaling, waveform normalization and 256-sample timing.
Unmatched detections are not relabeled N. Test files are prepared for later fixed
comparison; experiment.py never opens them during training/selection.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from events import atomic_json,digest
from model import SYMBOLS,rr_context,CLASSES
from prepare import read_record,HERE
sys.path.insert(0,str(HERE.parent/'qrs'))
from compare import native_detectors,detect,match


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--mode',choices=['detected','median_rr'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((HERE/'artifacts/dataset_manifest.json').read_text())
    rr_mode='median8' if a.mode=='median_rr' else 'ema'
    manifest.update({'rr_mode':rr_mode,'centering':a.mode,'parent_manifest_sha256':digest(HERE/'artifacts/dataset_manifest.json')})
    native=native_detectors(a.output) if a.mode=='detected' else None
    diversity={}
    for split,ids in manifest['split_records'].items():
        columns={k:[] for k in ['raw','rr','y','record','peak','reference_peak','symbol']}
        counts={}
        for rid in ids:
            signal,refs,symbols=read_record(a.data_dir,rid)
            peaks=refs if native is None else detect(signal,'hamilton',native)[0]
            pairs=match(refs,peaks,30);contexts=rr_context(peaks,rr_mode)
            for i,j in pairs:
                peak=peaks[j];symbol=symbols[i]
                if symbol not in SYMBOLS or peak<128 or peak>len(signal)-128:continue
                for k,v in [('raw',signal[peak-128:peak+128]),('rr',contexts[j]),('y',SYMBOLS[symbol]),
                            ('record',rid),('peak',peak),('reference_peak',refs[i]),('symbol',symbol)]:columns[k].append(v)
            counts[rid]=dict(Counter(symbols[np.isin(symbols,list(SYMBOLS))]))
        np.savez_compressed(a.output/(split+'.npz'),**columns)
        diversity[split]={'record_annotations':counts,'people':len({'201' if r=='202' else r for r in ids}),
                          'records':len(ids),'windows':len(columns['y']),
                          'classes':dict(Counter(CLASSES[c] for c in columns['y']))}
        print(split,diversity[split]['classes'],flush=True)
    manifest['diversity']=diversity;atomic_json(a.output/'manifest.json',manifest)


if __name__=='__main__':main()
