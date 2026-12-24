param(
    [string]$Port = '',
    [switch]$SkipExport,
    [switch]$TransportOnly,
    [switch]$RequireMlCli
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "FAIL: $Executable exited $LASTEXITCODE" }
}
try {
    $ecgToolRoots = Get-ChildItem -LiteralPath (Join-Path $env:USERPROFILE 'ModusToolbox') -Directory |
        Where-Object Name -Like 'tools_*' | Sort-Object Name
    if (!$ecgToolRoots) { throw 'ModusToolbox tools package missing' }
    $ecgMake = Join-Path $ecgToolRoots[-1].FullName 'modus-shell/bin/make.exe'
    $env:PATH = (Split-Path $ecgMake) + ';' + $env:PATH
    if ($TransportOnly) {
        Set-Content -LiteralPath shared/ecg_model_enabled.h -Encoding ascii -Value @(
            '#ifndef ECG_MODEL_ENABLED_H', '#define ECG_MODEL_ENABLED_H',
            '#define ECG_ENABLE_CNN 0', '#endif')
    } elseif (!$SkipExport) {
        $ecgConverter = Join-Path $PSScriptRoot '.model-converter/Scripts/python.exe'
        if (!(Test-Path -LiteralPath $ecgConverter)) {
            Invoke-Checked 'python' @('-m','pip','install','uv==0.12.23')
            Invoke-Checked 'python' @('-m','uv','venv','--python','3.12.15','.model-converter')
            Invoke-Checked 'python' @('-m','uv','pip','install','--python',$ecgConverter,'-r','optimization/requirements-converter.txt')
        }
        $ecgExportArgs = @('export_model.py','--conversion-python',$ecgConverter)
        if ($RequireMlCli) { $ecgExportArgs += '--require-ml-cli' }
        Invoke-Checked 'python' $ecgExportArgs
    }
    Invoke-Checked $ecgMake @('getlibs')
    # program builds all cores, combines/signs images, flashes, verifies, resets.
    Invoke-Checked $ecgMake @('-j8','program')
    $ecgTestArgs = @('auto_test_pipeline.py')
    if ($Port) { $ecgTestArgs += @('--port',$Port) }
    if (!$TransportOnly) { $ecgTestArgs += '--require-cnn' }
    Invoke-Checked 'python' $ecgTestArgs
    Write-Output 'PASS: model/export, firmware programming, UART/HRV hardware checks completed'
    exit 0
} catch {
    Write-Error -Message $_ -ErrorAction Continue
    exit 1
}
