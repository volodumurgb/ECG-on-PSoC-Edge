"""Produce a source-linked three-variant report; missing measurements stay null."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/"optimization/artifacts"

def load(path):
    return json.loads(path.read_text()) if path.exists() else None

def main():
    baseline=load(A/"results/baseline/report.json")
    studio=load(A/"results/deepcraft/report.json")
    deepgate=load(A/"results/deepgate/report.json")
    candidate=load(A/"deepgate/tflite_candidate.json")
    dg_status=load(A/"deepgate/status.json")
    npu_status=load(A/"deepcraft_npu_status.json")
    rows=[]
    for name,measurement in (("Baseline TFLM",baseline),("DeepGate Engine",deepgate),("DEEPCRAFT Studio native C",studio)):
        if measurement:
            rows.append({"variant":name,**measurement})
        else:
            rows.append({"variant":name,"status":"not measured", "inference_mean_ms":None,
                         "inference_p95_ms":None,"peak_ram_bound_bytes":None,"flash_load_bytes":None,
                         "accuracy":None,"f1":None,
                         "reason":"No Cortex-M55 compiler artifact. SDK graph export failed; int8 TFLite candidate prepared." if name=="DeepGate Engine" else "No target measurement artifact"})
    valid=[]
    for row in rows:
        if row["status"]!="measured": continue
        if (row["evaluation_file_sha256"]!=baseline["evaluation_file_sha256"] or
            row["core_hz"]!=baseline["core_hz"] or row["build"]!=baseline["build"]):
            raise RuntimeError("Unfair comparison: dataset, clock or build differs")
        if row["accuracy"]>=baseline["accuracy"]-0.001 and row["f1"]>=baseline["f1"]-0.001:
            valid.append(row)
    winner=min(valid,key=lambda r:r["inference_mean_ms"]) if valid else None
    report={"comparison_date":"2026-10-22","variants":rows,
            "best_measured_variant":winner["variant"] if winner else None,
            "all_three_runtimes_measured":all(r["status"]=="measured" for r in rows),
            "quality_gate":"Accuracy/F1 decrease <=0.001 absolute relative to baseline on identical inputs",
            "deepgate_sdk":dg_status,"deepgate_int8_candidate_host_metrics":candidate,
            "deepcraft_npu_codegen":npu_status,"dataset":load(A/"dataset_manifest.json")}
    (A/"runtime_comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    lines=["# ECG runtime benchmark — 2026-10-22","",
           "KIT_PSE84_AI, CM55 400 MHz, GCC ARM 14.2.1, Release. 512 balanced ECG windows, 8 warmups.","",
           "| Variant | Mean / p95 inference (ms) | CM55 peak RAM bound (KiB) | Flash load (KiB) | Accuracy | F1 | Status |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        if row["status"]=="measured":
            lines.append(f"| {row['variant']} | {row['inference_mean_ms']:.3f} / {row['inference_p95_ms']:.3f} | {row['peak_ram_bound_bytes']/1024:.2f} | {row['flash_load_bytes']/1024:.2f} | {100*row['accuracy']:.3f}% | {row['f1']:.6f} | measured on MCU |")
        else: lines.append(f"| {row['variant']} | — | — | — | — | — | {row['reason']} |")
    lines.extend(["","KiB = 1024 bytes. Timing is MCU IMO-clocked SysTick elapsed time, excluding preprocessing, IPC and UART.",
                  "RAM is a conservative CM55 firmware bound: allocated static sections + observed newlib heap-break highwater + painted stack highwater. It includes RAM code/vectors and allocator overhead; other cores are excluded.",
                  "Flash is the sum of file-backed CM55 ELF load segments in external flash, including the 1 KiB image header. The same profiling harness is included in both measured builds.",""])
    if winner:
        lines.append(f"Best **measured** choice: **{winner['variant']}**. The DeepGate engine is not ranked without a compiled target artifact.")
    if baseline and studio:
        lines.extend(["",f"Studio native C is {baseline['inference_mean_ms']/studio['inference_mean_ms']:.2f}× as fast on this model/input set.",
                      f"Baseline allocates {baseline['arena_capacity_bytes']/1024:g} KiB for its arena but reports {baseline['arena_used_bytes']/1024:g} KiB used. Most RAM reduction reflects this existing oversized allocation; it is not solely a compiler memory-planning improvement.",
                      "Studio 5.14 generates standalone CPU C here. Ethos-U55 acceleration was NOT used. The new DEEPCRAFT Model Converter dcmc is absent; its exact NPU workflow is provided separately."])
    if candidate:
        lines.extend(["",f"DeepGate fallback input is fully int8 TFLite. Its **host LiteRT**, not DeepGate-engine, accuracy is {candidate['host_tflite_accuracy']*100:.3f}% and F1 {candidate['host_tflite_f1']:.6f}. These figures are deliberately excluded from the engine table.",
                      "The dg 0.15.2 SDK rejects the unchanged Conv1D/BatchNorm graph with: `"+dg_status["error"]+"`. No dg.Flatten substitution, retraining, or silent baseline fallback was applied."])
    lines.extend(["","The dataset labels mean R present/absent, not arrhythmia types. Evaluation/calibration samples are disjoint, but training-checkpoint split provenance is unavailable; these are dataset-subset metrics, not patient-held-out or clinical accuracy.",
                  "","Artifacts: `optimization/artifacts/results/*/report.json`, `measurements.json`, archived `firmware.elf`, and dataset/model manifests."])
    path=ROOT/"optimization/BENCHMARK_REPORT.md"; path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(path)

if __name__=="__main__": main()
