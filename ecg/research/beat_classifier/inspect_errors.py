"""Export annotation/stage error counts and representative original-waveform panels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from events import atomic_json,csv_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    events=[e for path in sorted((a.run/'records').glob('*.json')) for e in json.loads(path.read_text())['events']]
    groups={'TP':lambda e:e['true_class']=='V' and e['predicted_class']=='V' and e['status']=='classified',
            'FP':lambda e:e['predicted_class']=='V' and (e['true_class']!='V' or e['status']!='classified'),
            'FN':lambda e:e['true_class']=='V' and (e['predicted_class']!='V' or e['status']!='classified')}
    result={'counts':{},'examples':[]}
    for kind,predicate in groups.items():
        selected=[e for e in events if predicate(e)]
        result['counts'][kind]={'count':len(selected),'annotation':dict(Counter(e['annotation'] or 'unmatched' for e in selected)),
                               'record':dict(Counter(e['record'] for e in selected)),
                               'stage':dict(Counter(e['status'] for e in selected))}
        # One representative per high-error recording; median index avoids choosing only startup beats.
        ids=[rid for rid,_ in Counter(e['record'] for e in selected).most_common(4)]
        for rid in ids:
            row=[e for e in selected if e['record']==rid]
            result['examples'].append({'kind':kind,**row[len(row)//2]})
    atomic_json(a.output/'error_analysis.json',result);csv_rows(a.output/'examples.csv',result['examples'])
    fig,axes=plt.subplots(4,3,figsize=(14,10),layout='constrained')
    for ax,e in zip(axes.T.flat,result['examples']):
        wavepath=a.run/'waveforms'/f"{e['record']}.npz"
        if not wavepath.exists():ax.text(.1,.5,'Waveform unavailable');continue
        with np.load(wavepath) as d:wave=d['signal']
        at=e['sample_index'];ix=np.arange(max(0,at-200),min(len(wave),at+201))
        ax.plot((ix-at)/200,wave[ix]/1024,lw=.8,color='#25485a')
        if e['reference_peak_sample'] is not None:ax.axvline((e['reference_peak_sample']-at)/200,color='#008b79',label='reference')
        if e['detected_peak_sample'] is not None:ax.axvline((e['detected_peak_sample']-at)/200,color='#d18600',ls='--',label='detected')
        ax.set_title(f"{e['kind']} · {e['record']} · {e['time_s']:.2f}s · {e['annotation']}→{e['predicted_class']}\n{e['status']}",fontsize=9)
        ax.set(xlabel='Seconds relative to event',ylabel='mV');ax.grid(alpha=.2)
    fig.savefig(a.output/'error_waveforms.png',dpi=140);plt.close(fig)
    print(json.dumps(result['counts'],indent=2))


if __name__=='__main__':main()
