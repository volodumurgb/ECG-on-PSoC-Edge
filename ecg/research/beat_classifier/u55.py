"""Reproducible local-only Infineon U55 export; stages use separate Python runtimes.

prepare: research Python; keras/parity: Python with tensorflow and tf_keras.
Conversion: ml-coretools -c config_<layout>.json -o <directory> -m deploy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(args):
    import torch
    from model import CLASSES, CHANNELS, KERNELS, POOLS, load_model, model_input
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    model = load_model(args.checkpoint)
    rr_mode=json.loads((args.data/'manifest.json').read_text()).get('rr_mode','ema')
    if rr_mode != getattr(model,'rr_mode','ema'):raise ValueError('Calibration preprocessing differs from checkpoint')
    config = getattr(model, "config", {"channels": CHANNELS, "kernels": KERNELS,
                                        "pools": POOLS, "hidden": 24})
    provenance = {"seed": args.seed, "checkpoint_sha256": sha(args.checkpoint),
                  "parameters": sum(p.numel() for p in model.parameters()), "config": config, "rr_mode":rr_mode,
                  "class_order": list(CLASSES), "fs_hz": 200, "post_r_samples": 127,
                  "calibration_source": "train only; up to 24 windows per record and class",
                  "splits": {}, "files": {}}
    rng = np.random.default_rng(args.seed)
    for split in ("train", "validation", "test"):
        path = args.data / (split + ".npz")
        with np.load(path) as d:
            if split == "train":
                ix = np.sort(np.concatenate([rng.choice(np.flatnonzero((d['record'] == r) & (d['y'] == c)),
                            min(24, np.sum((d['record'] == r) & (d['y'] == c))), replace=False)
                         for r in np.unique(d['record']) for c in range(4)]))
            else:
                ix = np.arange(len(d['y']))
            x = model_input(d['raw'][ix], d['rr'][ix])
            with torch.inference_mode():
                logits = np.concatenate([model(torch.from_numpy(b)).numpy() for b in np.array_split(x, max(1, len(x)//256))])
            np.savez_compressed(args.output / (split + '_probes.npz'), x=x, y=d['y'][ix], logits=logits,
                                record=d['record'][ix], peak=d['peak'][ix], symbol=d['symbol'][ix], index=ix)
            for layout in ('1d', '2d'):
                arr = x.transpose(0, 2, 1)
                if layout == '2d':
                    arr = arr[:, None, :, :]
                # Named inputs are used by modern coretools; x/y are also standard legacy keys.
                np.savez_compressed(args.output / f'{split}_{layout}.npz', ecg_rr=arr, y=d['y'][ix])
            provenance['splits'][split] = {"records": np.unique(d['record']).tolist(), "windows": len(ix),
                                            "data_sha256": sha(path)}
    records = [set(v['records']) for v in provenance['splits'].values()]
    assert all(not records[i] & records[j] for i in range(3) for j in range(i))
    np.savez(args.output / 'weights.npz', **{k: v.numpy() for k, v in model.state_dict().items()})
    save(args.output / 'provenance.json', provenance)
    print(json.dumps(provenance, indent=2))


def keras(args):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
    import tf_keras as k
    p = json.loads((args.output / 'provenance.json').read_text())
    cfg = p['config']
    with np.load(args.output / 'weights.npz') as d, np.load(args.output / 'validation_probes.npz') as probes:
        for layout in ('1d', '2d', '2d_pool2'):
            two = layout != '1d'
            source = k.Input((1, 256, 3) if two else (256, 3), batch_size=1, name='ecg_rr')
            x = source
            for i, (ch, kernel, pool) in enumerate(zip(cfg['channels'], cfg['kernels'], cfg['pools'])):
                conv = (k.layers.Conv2D(ch, (1, kernel), padding='same') if two else
                        k.layers.Conv1D(ch, kernel, padding='same'))
                x = conv(x)
                w = d[f'blocks.{i}.0.weight'].transpose(2, 1, 0)
                conv.set_weights([w[None] if two else w, d[f'blocks.{i}.0.bias']])
                bn = k.layers.BatchNormalization(epsilon=1e-5)
                x = bn(x)
                bn.set_weights([d[f'blocks.{i}.1.{s}'] for s in ('weight', 'bias', 'running_mean', 'running_var')])
                x = k.layers.ReLU()(x)
                if layout=='2d_pool2' and pool==4:
                    x=k.layers.MaxPool2D((1,2))(k.layers.MaxPool2D((1,2))(x))
                else:
                    x = (k.layers.MaxPool2D((1, pool))(x) if two else k.layers.MaxPool1D(pool)(x))
            x = k.layers.Flatten()(x)
            dense = k.layers.Dense(cfg['hidden'], activation='relu')
            x = dense(x)
            length = 256 // int(np.prod(cfg['pools']))
            ch = cfg['channels'][-1]
            dense.set_weights([d['head.1.weight'].T.reshape(ch, length, cfg['hidden']).transpose(1, 0, 2).reshape(ch*length, cfg['hidden']), d['head.1.bias']])
            head = k.layers.Dense(4, name='beat_logits')
            x = head(x)
            head.set_weights([d['head.3.weight'].T, d['head.3.bias']])
            model = k.Model(source, x)
            x = probes['x'][:256].transpose(0, 2, 1)
            if two:
                x = x[:, None]
            actual = model(x, training=False).numpy()
            np.testing.assert_allclose(actual, probes['logits'][:len(x)], rtol=1e-4, atol=1e-4)
            p[f'{layout}_float_parity'] = {"windows": len(x), "max_abs_logit_error": float(np.abs(actual-probes['logits'][:len(x)]).max()),
                                           "same_class": int(np.sum(actual.argmax(1)==probes['logits'][:len(x)].argmax(1)))}
            path = args.output / f'compact_{layout}.h5'
            model.save(path, include_optimizer=False)
            # tf_keras 2.21 serializes InputLayer.optional; bundled 2.19 rejects it.
            # This removes only a serialization default, with no tensor/weight change.
            import h5py
            with h5py.File(path,'r+') as h5:
                model_config=json.loads(h5.attrs['model_config'])
                for layer in model_config['config']['layers']:
                    if layer['class_name']=='InputLayer': layer['config'].pop('optional',None)
                h5.attrs.modify('model_config',json.dumps(model_config))
            config = {"version": "2.0.0", "model": {"load_model": str(path.resolve()), "key_model": "ECGU",
                      "model_task": "classification", "optimization_settings": {"target": "PSE84_M55_U55",
                      "interpreter": "tflm", "quantization": ["int8x8"],
                      "ethos_u_npu_vela_options": {"system_config": "PSE8x_U55_400MHz_SOCMEM_200MHz_QUAD_XIP", "memory_mode": "Shared_Sram",
                      "tensor_allocator":"HillClimb", "optimization_strategy":"Performance", "arena_size_strategy":"Max",
                      "arena_cache_size":393216, "max_block_dependency":3, "recursion_limit":1000, "force_python_backend":True}}},
                      "data": {kind: {"data_mode": "normal", "data_config": {"data_mode": "normal", "dataset_structure": "npz",
                      "data_file": str((args.output/f'{split}_{"2d" if two else "1d"}.npz').resolve()), "max_samples": limit,
                      "base_folder":"", "class_names":["N","S","V","B"], "col_idx":[0,767],
                      "data_format":"csv", "tensor_format":"channels_last"}}
                      for kind, split, limit in [('calibration_data','train',10000),('validation_data','validation',64)]}}
            # Bundled 3.3 parser reads data keys directly despite its nested schema.
            for section in config['data'].values():
                section.update(section['data_config'])
            formats=('float','int8x8','int16x8','int16x16')
            config['cdv_requirements']={engine:{key:{q:value for q in formats} for key,value in
                [('accuracy',100.0),('mae',1.0),('cpu_cycles',0),('scratch_mem_kb',0.0),('scratch_mem_opt_kb',0.0)]}
                for engine in ('tflm','ifx','executorch')}
            save(args.output / f'config_{layout}.json', config)
            p['files'][path.name] = sha(path)
    save(args.output / 'provenance.json', p)
    print(json.dumps({k:v for k,v in p.items() if 'parity' in k}, indent=2))


def parity(args):
    import tensorflow as tf
    def classification_report(y,pred,**kwargs):
        result={}
        for i,c in enumerate(['N','S','V','B']):
            tp=int(np.sum((y==i)&(pred==i)));fp=int(np.sum((y!=i)&(pred==i)));fn=int(np.sum((y==i)&(pred!=i)))
            result[c]={'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),'f1-score':2*tp/max(2*tp+fp+fn,1),'support':tp+fn}
        result['accuracy']=float(np.mean(y==pred))
        return result
    def confusion_matrix(y,pred,**kwargs):
        return np.array([[int(np.sum((y==i)&(pred==j))) for j in range(4)] for i in range(4)])
    interpreter = tf.lite.Interpreter(model_path=str(args.tflite), num_threads=1)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    result = {'model': str(args.tflite), 'sha256': sha(args.tflite), 'runtime': tf.__version__,
              'scope': 'host TFLite integer CPU; not U55 hardware', 'splits': {}}
    for split in ('validation', 'test'):
        with np.load(args.output / f'{split}_probes.npz') as d:
            x = d['x'].transpose(0, 2, 1)
            if len(inp['shape']) == 4:
                x = x[:, None]
            scale, zp = inp['quantization']
            q = np.clip(np.rint(x / scale) + zp, -128, 127).astype(np.int8)
            pred = []
            logits = []
            for row in q:
                interpreter.set_tensor(inp['index'], row[None])
                interpreter.invoke()
                logits.append(interpreter.get_tensor(out['index'])[0])
            logits = np.array(logits)
            pred = logits.argmax(1)
            result['splits'][split] = {'windows': len(x), 'class_agreement': float(np.mean(pred==d['logits'].argmax(1))),
                 'same_class': int(np.sum(pred==d['logits'].argmax(1))),
                 'float': classification_report(d['y'], d['logits'].argmax(1), labels=range(4), target_names=['N','S','V','B'], output_dict=True, zero_division=0),
                 'quantized': classification_report(d['y'], pred, labels=range(4), target_names=['N','S','V','B'], output_dict=True, zero_division=0),
                 'confusion': confusion_matrix(d['y'], pred, labels=range(4)).tolist()}
            np.savez_compressed(args.output / f'{split}_int8_predictions.npz', pred=pred, raw_logits=logits,
                                 record=d['record'], peak=d['peak'], y=d['y'])
    result['input_quantization'] = list(inp['quantization'])
    result['output_quantization'] = list(out['quantization'])
    save(args.output / 'host_int8_parity.json', result)
    print(json.dumps({s:{k:v for k,v in row.items() if k in ('windows','same_class','class_agreement')} for s,row in result['splits'].items()}))


def inspect(args):
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema
    model=schema.Model.GetRootAsModel(args.tflite.read_bytes(),0)
    names={v:k for k,v in vars(schema.BuiltinOperator).items() if isinstance(v,int)}
    rows=[]
    for sg in range(model.SubgraphsLength()):
        sub=model.Subgraphs(sg)
        for i in range(sub.OperatorsLength()):
            op=sub.Operators(i); code=model.OperatorCodes(op.OpcodeIndex())
            name=names[code.BuiltinCode()]
            rows.append({'subgraph':sg,'index':i,'operator':name,'custom':code.CustomCode().decode() if code.CustomCode() else None,
                         'inputs':op.InputsAsNumpy().tolist(),'outputs':op.OutputsAsNumpy().tolist(),
                         'target':'U55' if code.CustomCode()==b'ethos-u' else 'CPU'})
    result={'file':str(args.tflite),'sha256':sha(args.tflite),'operators':rows}
    save(args.output/'operator_placement.json',result)
    print(json.dumps(result,indent=2))


def install(args):
    import shutil
    root=HERE.parents[1]/'firmware/proj_cm55/generated'
    provenance=json.loads((args.output/'provenance.json').read_text())
    compiled=args.output/'compiled_2d_pool2'
    for name,filename in [(args.prefix+'_u55','ECGU_vela_int8x8.tflite'),(args.prefix+'_int8','ECGU_int8x8.tflite')]:
        dest=root/name
        dest.mkdir(exist_ok=True)
        blob=(compiled/'model_gen_dir'/filename).read_bytes()
        if name.endswith('_u55'):
            for ext in ('c','h'):
                shutil.copy2(compiled/f'mtb_ml_models/ECGU_tflm_model_int8x8.{ext}',dest)
        else:
            (dest/'ECGU_tflm_model_int8x8.h').write_text('#include <stdint.h>\nextern const uint8_t ECGU_model_bin[];\n'
                    f'#define ECGU_MODEL_BIN_LEN {len(blob)}u\n#define ECGU_ARENA_SIZE 16384u\n',encoding='ascii')
            code='#include <stdint.h>\n__attribute__((aligned(16),section(".cy_socmem_data"))) const uint8_t ECGU_model_bin[] = {\n'
            code+='\n'.join(','.join(f'0x{b:02x}' for b in blob[i:i+16])+',' for i in range(0,len(blob),16))+'\n};\n'
            (dest/'ECGU_tflm_model_int8x8.c').write_text(code,encoding='ascii')
        meta={'parameters':provenance['parameters'],'checkpoint_sha256':provenance['checkpoint_sha256'],
              'npu':name.endswith('_u55'),'source_model_sha256':hashlib.sha256(blob).hexdigest(),
              'contract':provenance,'files':{p.name:sha(p) for p in dest.glob('ECGU*')}}
        save(dest/'manifest.json',meta)
    print('Installed separate U55 and CPU INT8 artifacts; original compact float C preserved')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare','keras','parity','inspect','install'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', type=Path, default=HERE/'data')
    p.add_argument('--checkpoint', type=Path, default=HERE/'artifacts/compact.pth')
    p.add_argument('--seed', type=int, default=20261119)
    p.add_argument('--tflite', type=Path)
    p.add_argument('--prefix', default='compact', help='Generated artifact folder prefix for install')
    a = p.parse_args()
    globals()[a.stage](a)
