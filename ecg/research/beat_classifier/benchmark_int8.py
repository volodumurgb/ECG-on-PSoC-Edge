"""Profile runtime 5 (U55) or 6 (CPU INT8) on identical baseline benchmark windows."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import target,duration,elf_memory,FW,HERE
from events import atomic_json,csv_rows,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',required=True)
    p.add_argument('--runtime',type=int,choices=[5,6],required=True)
    p.add_argument('--export',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--quality-config',type=Path)
    p.add_argument('--elf',type=Path,default=FW/'proj_cm55/build/APP_KIT_PSE84_AI/Release/proj_cm55.elf')
    a=p.parse_args()
    with np.load(HERE/'data/test.npz') as d, np.load(a.export/'test_int8_predictions.npz') as q, np.load(a.export/'test_probes.npz') as f:
        rng=np.random.default_rng(20261111)
        ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(d['y']==i),64,replace=False) for i in range(4)]))
        raw,rr=d['raw'][ix],d['rr'][ix].astype(np.uint16)
        expected=q['pred'][ix].copy();float_pred=f['logits'][ix].argmax(1)
        accepted=np.ones(len(ix),dtype=bool)
        if a.quality_config:
            from quality import assess
            accepted,_,_=assess(raw,json.loads(a.quality_config.read_text()))
            expected[~accepted]=4
        values,uart=target(a.port,raw,rr,8,a.runtime)
        mem=elf_memory(a.elf)
        npu=values[:,2]
        result={'samples':len(ix),'warmups':8,'parameters':json.loads((a.export/'provenance.json').read_text())['parameters'],
          'runtime_id':a.runtime,'npu':a.runtime==5,'scope':'Same 256 balanced historical-test windows as float benchmark; no QRS detection; preprocessing includes quantization',
          'input_indices':ix.tolist(),'mcu_preprocess':duration(values[:,3]),'mcu_inference':duration(values[accepted,4]),
          'accepted_samples':int(accepted.sum()),'rejected_samples':int(np.sum(~accepted)),
          'quality_config_sha256':digest(a.quality_config) if a.quality_config else None,
          'inference_population':'accepted windows; rejected windows skip inference',
          'uart_round_trip':duration(uart),'npu_pmu_cycles':{k.replace('_us','_cycles'):v for k,v in duration(npu).items()},'npu_clock_hz':400000000,
          'npu_pmu_nonzero_windows':int(np.sum(npu>0)),'same_class_count_mcu_host_int8':int(np.sum(values[:,1]==expected)),
          'same_class_count_mcu_float':int(np.sum(values[:,1]==float_pred)),
          'mcu_elf':mem,'elf_sha256':digest(a.elf),'mcu_workspace_bytes':int(values[:,6].max()),
          'mcu_arena_used_bytes':int(values[:,5].max()),'mcu_heap_break_bytes':int(values[:,7].max()),
          'mcu_stack_watermark_bytes':int(values[:,8].max()),
          'mcu_peak_ram_bound_bytes':mem['static_ram_bytes']+int(values[:,7].max())+int(values[:,8].max()),
          'mcu_core_hz':int(values[0,9]),'energy_measured':False,'flash_scope':'CM55 image; combined firmware image reported separately'}
        atomic_json(a.output,result)
        csv_rows(a.output.with_suffix('.csv'),[{'index':int(i),'class_host_int8':int(e),'class_float':int(f),
             'class_mcu':int(v[1]),'npu_pmu_cycles':int(v[2]),'preprocess_us':int(v[3]),'inference_us':int(v[4])}
             for i,e,f,v in zip(ix,expected,float_pred,values)])
        print(json.dumps(result,indent=2))
        if np.any(values[:,1]!=expected): raise RuntimeError('Target/host INT8 class mismatch; inspect saved benchmark')
        if a.runtime==5 and not np.all(npu[accepted]>0): raise RuntimeError('U55 use not confirmed for every accepted window')
        if a.runtime==6 and np.any(npu>0): raise RuntimeError('CPU comparison unexpectedly used U55')


if __name__=='__main__':main()
