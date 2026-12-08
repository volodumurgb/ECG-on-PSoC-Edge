"""Measure the actual CM55 image over existing int16-LE transport.

Requires firmware built with ECG_BENCHMARK=1; stop-and-wait bounds the ring.
Latency is measured on MCU with 8 MHz IMO SysTick, never USB elapsed time.
Peak RAM is a conservative CM55 bound: static allocated sections + observed
newlib heap-break highwater (incl. allocator overhead) + painted stack peak.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
import serial
from elftools.elf.elffile import ELFFile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pc_to_mcu_pipeline as transport

def metrics(y,pred):
    y=np.asarray(y,dtype=int); pred=np.asarray(pred,dtype=int)
    tp=int(((pred==1)&(y==1)).sum()); tn=int(((pred==0)&(y==0)).sum())
    fp=int(((pred==1)&(y==0)).sum()); fn=int(((pred==0)&(y==1)).sum())
    return {"accuracy":float((pred==y).mean()),"f1":2*tp/max(1,2*tp+fp+fn),
            "confusion":{"tp":tp,"tn":tn,"fp":fp,"fn":fn}}

def elf_memory(path):
    with path.open("rb") as file:
        elf=ELFFile(file)
        flash=sum(int(p["p_filesz"]) for p in elf.iter_segments() if
                  p["p_type"]=="PT_LOAD" and 0x60000000<=p["p_paddr"]<0x70000000)
        sections={}
        for s in elf.iter_sections():
            address=int(s["sh_addr"])
            in_ram=(address<0x40000 or 0x20000000<=address<0x20040000 or
                    0x24000000<=address<0x24100000 or 0x26000000<=address<0x26500000)
            if s["sh_flags"]&2 and in_ram and s.name not in (".heap",".stack",".reserved_socmem"):
                sections[s.name]=int(s["sh_size"])
    if flash<=0: raise ValueError("ELF has no CM55 flash load segments")
    return {"flash_load_bytes":flash,"static_ram_bytes":sum(sections.values()),"static_ram_sections":sections}

async def collect(args,data):
    port=serial.Serial(None,115200,timeout=transport.READ_TIMEOUT,write_timeout=transport.WRITE_TIMEOUT)
    port.dtr=port.rts=False; port.port=args.port
    rows=[]; pending=bytearray(); sequence=0
    async def reply():
        deadline=time.monotonic()+args.timeout
        while time.monotonic()<deadline:
            received=await transport.serial_call(transport.read_available,port)
            pending.extend(received)
            if len(pending)>2048: raise ValueError("Overlong benchmark response")
            if b"\r\n" in pending:
                line,_,rest=pending.partition(b"\r\n"); pending[:]=rest
                if not re.fullmatch(rb"BENCH:(?:[0-9]+,){10}[0-9]+",line):
                    raise ValueError(f"Wrong firmware or runtime fault: {line!r}")
                return [int(value) for value in line[6:].split(b",")]
        raise TimeoutError("MCU benchmark reply deadline exceeded")
    try:
        await transport.serial_call(port.open)
        await asyncio.sleep(2)
        await transport.serial_call(port.reset_input_buffer)
        windows=[data["raw"][0]]*args.warmup+list(data["raw"])
        for index,raw in enumerate(windows):
            await transport.serial_call(transport.write_all,port,memoryview(raw.astype("<i2").tobytes()))
            values=await reply(); sequence+=1
            if values[0]!=sequence or values[-1]!={"baseline":1,"deepgate":2,"deepcraft":3}[args.runtime]:
                raise ValueError("Stale reply or selected runtime differs from firmware")
            if values[1] not in (0,1) or values[2]>1000000: raise ValueError("Invalid classifier output")
            if index>=args.warmup: rows.append(values)
    finally:
        if port.is_open:
            try: await transport.serial_call(port.reset_output_buffer)
            finally: await transport.serial_call(port.close)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",default="COM3")
    parser.add_argument("--runtime",choices=("baseline","deepgate","deepcraft"),required=True)
    parser.add_argument("--elf",type=Path,default=ROOT/"proj_cm55/build/APP_KIT_PSE84_AI/Release/proj_cm55.elf")
    parser.add_argument("--data",type=Path,default=ROOT/"optimization/artifacts/evaluation_target.npz")
    parser.add_argument("--warmup",type=int,default=8)
    parser.add_argument("--timeout",type=float,default=3)
    args=parser.parse_args()
    output=ROOT/"optimization/artifacts/results"/args.runtime; output.mkdir(parents=True,exist_ok=True)
    try:
        if args.warmup<0 or not np.isfinite(args.timeout) or args.timeout<=0: raise ValueError("Invalid benchmark parameters")
        data=np.load(args.data)
        rows=asyncio.run(collect(args,data))
        values=np.asarray(rows)
        footprint=elf_memory(args.elf)
        memory_peak=footprint["static_ram_bytes"]+int(values[:,7].max())+int(values[:,8].max())
        report={"status":"measured", "runtime":args.runtime,"board":"KIT_PSE84_AI", "core":"CM55",
                "build":"Release", "sample_count":len(rows), "warmup_count":args.warmup,
                "core_hz":int(values[0,9]),"inference_mean_ms":float(values[:,4].mean()/1000),
                "inference_p50_ms":float(np.median(values[:,4])/1000),
                "inference_p95_ms":float(np.percentile(values[:,4],95)/1000),
                "inference_max_ms":float(values[:,4].max()/1000),
                "preprocess_mean_ms":float(values[:,3].mean()/1000),
                "peak_ram_bound_bytes":memory_peak,"heap_break_highwater_bytes":int(values[:,7].max()),
                "stack_highwater_bytes":int(values[:,8].max()),
                "arena_used_bytes":int(values[:,5].max()),"arena_capacity_bytes":int(values[:,6].max()),
                "memory_scope":"CM55 firmware; static + heap-break highwater + stack highwater; conservative bound",
                "timer":"IMO-clocked 8 MHz SysTick; includes NPU waits; excludes preprocessing/IPC/UART",
                "elf_sha256":hashlib.sha256(args.elf.read_bytes()).hexdigest(),
                "evaluation_file_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),
                **footprint, **metrics(data["y"],values[:,1])}
        if args.runtime=="baseline" and report["heap_break_highwater_bytes"]<report["arena_capacity_bytes"]:
            raise RuntimeError("Heap instrumentation did not account for the TFLM arena")
        (output/"measurements.json").write_text(json.dumps(rows))
        (output/"report.json").write_text(json.dumps(report,indent=2))
        shutil.copyfile(args.elf,output/"firmware.elf")
        print(json.dumps(report,indent=2)); return 0
    except (Exception,KeyboardInterrupt) as error:
        print(f"FAIL: {type(error).__name__}: {error}",file=sys.stderr); return 1

if __name__=="__main__": sys.exit(main())
