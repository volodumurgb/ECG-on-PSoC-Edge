<#
.SYNOPSIS
  Runs both detectors on the PC (no board needed) and writes reports to results/<timestamp>/.

.DESCRIPTION
  ECG: Hamilton R-peak detector (the firmware C code) + selected CNN + signal quality on MIT-BIH,
       then run validation and an offline HTML report.
  PPG: the embedded MSPTDfast detector (the firmware C code) on the PTT database, then tables and plots.
  Both C detectors are compiled with GCC, so gcc must be on PATH (MSYS2 UCRT64 was used).

.EXAMPLE
  ./run_pipeline.ps1            # quick: ECG record 200, PPG test subjects with the embedded detector
.EXAMPLE
  ./run_pipeline.ps1 -Full      # ECG all 21 test records, PPG all subjects and all comparison detectors
#>
param(
    [switch]$Full,
    [string[]]$EcgRecords = @('200'),
    [string]$Python
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not $Python) {
    $Python = if (Test-Path '.venv/Scripts/python.exe') { (Resolve-Path '.venv/Scripts/python.exe').Path } else { 'py' }
}
$pyArgs = if ($Python -eq 'py') { @('-3.14') } else { @() }
function Invoke-Py { & $Python @pyArgs @args; if ($LASTEXITCODE) { throw "Step failed (exit $LASTEXITCODE): $args" } }

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'gcc is not on PATH: both detectors are compiled from the firmware C sources.' }
foreach ($file in 'mit-bih-arrhythmia/200.hea', 'ptt/s12_sit.hea') {
    if (-not (Test-Path "data/$file")) { throw "data/$file is missing: download the databases as in data/README.md" }
}

$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$out = "results/$(Get-Date -Format 'yyyyMMdd-HHmmss')"
$model = 'ecg/research/beat_classifier/artifacts/v2'

Write-Host "== ECG -> $out/ecg"
$records = if ($Full) { @() } else { @('--records') + $EcgRecords }
Invoke-Py ecg/research/beat_classifier/pipeline.py --data-dir data/mit-bih-arrhythmia @records `
    --checkpoint "$model/selected.pth" --quality "$model/quality_config.json" --mode hamilton --waveforms --output "$out/ecg"
Invoke-Py ecg/research/beat_classifier/validate_run.py --run "$out/ecg" --require-complete
Invoke-Py ecg/research/beat_classifier/analytics.py --run "$out/ecg" --output "$out/ecg/report.html"

Write-Host "== PPG -> $out/ppg"
$ppgArgs = if ($Full) { @('--set', 'all') } else { @('--set', 'test', '--detectors', 'device') }
Invoke-Py ppg/analysis/evaluate.py @ppgArgs --out "$out/ppg"
Invoke-Py ppg/analysis/report.py --run "$out/ppg"

Write-Host "Done. ECG report: $out/ecg/report.html   PPG tables: $out/ppg/TABLES.md"
