"""Check exact C/Python SQI bitmask parity on all prepared validation/test windows."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess

import numpy as np
from events import atomic_json,digest
from quality import assess,HERE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gcc',default='gcc');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    header=HERE.parents[1]/'firmware/proj_cm55/runtime/compact/quality.h'
    source=a.output/'quality_host.c'
    source.write_text('#include "'+header.as_posix()+'"\nuint32_t quality_host(const int16_t *x){return ecg_quality_mask(x);}\n',encoding='ascii')
    library=a.output/'quality_host.dll'
    subprocess.run([a.gcc,'-O3','-shared',str(source),'-o',str(library),'-lm'],check=True)
    dll=ct.CDLL(str(library.resolve()));dll.quality_host.argtypes=[np.ctypeslib.ndpointer(np.int16,flags='C_CONTIGUOUS')];dll.quality_host.restype=ct.c_uint32
    config=json.loads(a.config.read_text());bitnames=['flatline','saturation','signal_loss','hf_ratio','baseline_shift_ratio','step_ratio','constant_fraction']
    result={'config_sha256':digest(a.config),'c_header_sha256':digest(header),'splits':{}}
    for split in ('validation','test'):
        with np.load(HERE/f'data/{split}.npz') as d:
            _,reasons,_=assess(d['raw'],config)
            expected=np.array([sum(1<<bit for bit,name in enumerate(bitnames) if name in rs) for rs in reasons])
            actual=np.array([dll.quality_host(row) for row in d['raw']])
            np.testing.assert_array_equal(actual,expected)
            result['splits'][split]={'windows':len(expected),'identical_masks':int(np.sum(actual==expected)),
                                     'rejected':int(np.sum(actual!=0)),'v_rejected':int(np.sum((actual!=0)&(d['y']==2)))}
    atomic_json(a.output/'parity.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
