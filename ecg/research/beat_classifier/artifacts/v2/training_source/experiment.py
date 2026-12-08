"""Controlled CNN capacity/augmentation experiments; selection uses validation only.

No test arrays are opened by training. Each architecture/seed has an immutable
settings file and resumable epoch checkpoint (including optimizer and RNG).
"""
import argparse
import json
from pathlib import Path
import time
import shutil

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler

from events import atomic_json,digest
from model import BeatCNN,CLASSES,FS,load_model,model_input
from train import predictions,report,read

HERE=Path(__file__).resolve().parent
ARCHITECTURES={'8k':dict(channels=(8,12,16),hidden=24),
               '23k':dict(channels=(12,20,24),hidden=48),
               '61k':dict(channels=(20,32,48),hidden=64)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--architecture',choices=ARCHITECTURES,required=True)
    p.add_argument('--seed',type=int,default=20261119)
    p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--samples-per-epoch',type=int,default=16384)
    p.add_argument('--shift',type=int,default=8,help='Independent experiment: change augmentation, not input contract')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);torch.use_deterministic_algorithms(True)
    settings={'architecture':a.architecture,'config':ARCHITECTURES[a.architecture],'seed':a.seed,'epochs':a.epochs,
              'samples_per_epoch':a.samples_per_epoch,'shift_samples':a.shift,'wave_noise_std':0.025,'rr_noise_std':0.035,
              'sampler_exponent':-0.7,'batch_size':256,'lr':0.002,'weight_decay':0.001,'threads':4,
              'selection':'validation macro-F1; no test data read','torch':str(torch.__version__),
              'data_sha256':{s:digest(a.data/(s+'.npz')) for s in ('train','validation')},
              'source_sha256':digest(__file__),'model_source_sha256':digest(HERE/'model.py')}
    # Normalize tuples before comparing JSON resume settings.
    settings=json.loads(json.dumps(settings))
    rr_mode=json.loads((a.data/'manifest.json').read_text()).get('rr_mode','ema')
    settings['rr_mode']=rr_mode
    if a.resume:
        if json.loads((a.output/'settings.json').read_text())!=settings:p.error('Resume settings differ')
    else:
        a.output.mkdir(parents=True,exist_ok=False);atomic_json(a.output/'settings.json',settings)
        (a.output/'source').mkdir()
        for path in (Path(__file__),HERE/'model.py',HERE/'train.py',HERE/'events.py'):
            shutil.copy2(path,a.output/'source'/path.name)
    x,y=read(a.data/'train.npz');vx,vy=read(a.data/'validation.npz')
    model=BeatCNN(**ARCHITECTURES[a.architecture]);optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,a.epochs)
    sampler=WeightedRandomSampler(torch.bincount(y,minlength=4)[y].float().pow(-.7),a.samples_per_epoch,replacement=True)
    batches=DataLoader(TensorDataset(x,y),batch_size=256,sampler=sampler)
    start=0;best=-1;history=[];elapsed=0
    state_path=a.output/'last.pth'
    if a.resume and state_path.exists():
        saved=torch.load(state_path,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['state']);optim.load_state_dict(saved['optimizer']);sched.load_state_dict(saved['scheduler'])
        start=saved['epoch'];best=saved['best'];history=saved['history'];elapsed=saved['elapsed'];torch.set_rng_state(saved['rng'])
    began=time.perf_counter()
    for epoch in range(start,a.epochs):
        model.train()
        for batch,labels in batches:
            offset=int(torch.randint(-a.shift,a.shift+1,(1,)))
            wave=F.pad(batch[:,:1],(a.shift,a.shift),mode='replicate')[:,:,a.shift+offset:a.shift+offset+256]
            wave=wave+.025*torch.randn_like(wave)
            rr=batch[:,1:].clone()+.035*torch.randn((len(batch),2,1))
            rr[torch.rand(len(batch))<.05]=0
            optim.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(torch.cat((wave,rr),dim=1)),labels)
            loss.backward();optim.step()
        sched.step()
        logits=predictions(model,vx);score=report(vy.numpy(),logits.argmax(1))
        row={'epoch':epoch+1,'validation_macro_f1':score['macro_f1'],'validation_v':score['classes']['V']}
        history.append(row);print(row,flush=True)
        if score['macro_f1']>best:
            best=score['macro_f1']
            torch.save({'state':model.state_dict(),'classes':list(CLASSES),'fs':FS,'config':model.config,
                        'seed':a.seed,'epoch':epoch+1,'rr_mode':rr_mode},a.output/'model.pth')
            np.savez_compressed(a.output/'validation_predictions.npz',logits=logits,y=vy.numpy())
        temp=state_path.with_suffix('.tmp')
        torch.save({'state':model.state_dict(),'optimizer':optim.state_dict(),'scheduler':sched.state_dict(),
                    'rng':torch.get_rng_state(),'epoch':epoch+1,'best':best,'history':history,
                    'elapsed':elapsed+time.perf_counter()-began},temp);temp.replace(state_path)
        atomic_json(a.output/'history.json',history)
    selected=load_model(a.output/'model.pth')
    result={'settings':settings,'parameters':sum(t.numel() for t in selected.parameters()),
            'validation':report(vy.numpy(),predictions(selected,vx).argmax(1)),
            'checkpoint_sha256':digest(a.output/'model.pth'),'elapsed_s':elapsed+time.perf_counter()-began}
    atomic_json(a.output/'result.json',result)


if __name__=='__main__':main()
