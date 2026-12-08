param(
    [ValidateSet('baseline','deepgate','deepcraft')][string]$Runtime='baseline',
    [string]$Port='COM3',
    [switch]$Benchmark
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot)
try {
    $ecgTools=Get-ChildItem -LiteralPath (Join-Path $env:USERPROFILE 'ModusToolbox') -Directory |
        Where-Object Name -Like 'tools_*' | Sort-Object Name
    $ecgMake=Join-Path $ecgTools[-1].FullName 'modus-shell/bin/make.exe'
    $env:PATH=(Split-Path $ecgMake)+';'+$env:PATH
    $ecgMode=if($Benchmark){'1'}else{'0'}
    & $ecgMake '-j8' 'program' "NN_RUNTIME=$Runtime" "ECG_BENCHMARK=$ecgMode" 'CONFIG=Release'
    if($LASTEXITCODE -ne 0){throw "Firmware build/program failed: $LASTEXITCODE"}
    if($Benchmark){
        & python 'optimization/benchmark_target.py' '--port' $Port '--runtime' $Runtime
    }else{
        & python 'auto_test_pipeline.py' '--port' $Port '--require-cnn'
    }
    if($LASTEXITCODE -ne 0){throw "Target validation failed: $LASTEXITCODE"}
    Write-Output "PASS: $Runtime, benchmark=$ecgMode"
    exit 0
}catch{
    Write-Error -Message $_ -ErrorAction Continue
    exit 1
}
