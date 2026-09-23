#Requires -Version 5.1
# ASCII-only: Windows PowerShell 5.1 parses UTF-8 without BOM as system ANSI.
#
# Repeated probe questions on top of checkpoints\wide_12L_768_sft_facts\model_best.bin.
# New dir: checkpoints\wide_12L_768_sft_core.
#
# GUI reads $LogFile / $EnvFile / $CkptDir below.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$LogFile = Join-Path $Root "training_12L_768_sft_core.log"
$EnvFile = Join-Path $Root "env\12L-768-sft-core.env"
$CkptDir = Join-Path $Root "checkpoints\wide_12L_768_sft_core"

$inner = Join-Path $PSScriptRoot "jgpt-train-12L-768-sft.ps1"
$seed = Join-Path $Root "checkpoints\wide_12L_768_sft_facts\model_best.bin"
if (-not (Test-Path -LiteralPath $seed)) {
    Write-Host "[12L-768-SFT-CORE] ERROR: missing seed $seed" -ForegroundColor Red
    Write-Host "  Finish the facts stage first: .\scripts\windows\jgpt-train-12L-768-sft-facts.cmd --no-build" -ForegroundColor Red
    exit 1
}

$make = Join-Path $Root "scripts\sft-make-core.py"
$data = Join-Path $Root "data\sft\core\core.jsonl"
if (-not (Test-Path -LiteralPath $data)) {
    $py = $null
    foreach ($c in @("python", "py", "python3")) {
        $cmd = Get-Command $c -ErrorAction SilentlyContinue
        if ($cmd) { $py = $cmd.Source; break }
    }
    if (-not $py) {
        Write-Host "[12L-768-SFT-CORE] ERROR: python not found (need it to build $data)" -ForegroundColor Red
        exit 1
    }
    & $py $make --dst $data
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq "--ckpt-dir" -and ($i + 1) -lt $args.Count) {
        $name = [string]$args[$i + 1]
        $blocked = @(
            "wide_12L_768_sft",
            "wide_12L_768_sft_facts",
            "wide_12L_768_16k_1024",
            "wide_28L_sft"
        )
        if ($blocked -contains $name) {
            Write-Host "[12L-768-SFT-CORE] ERROR: --ckpt-dir $name would overwrite another run" -ForegroundColor Red
            exit 1
        }
    }
}

$fwd = New-Object System.Collections.Generic.List[string]
[void]$fwd.Add("--env")
[void]$fwd.Add("env\12L-768-sft-core.env")
[void]$fwd.Add("--data-dir")
[void]$fwd.Add("data\sft\core")
[void]$fwd.Add("--ckpt-dir")
[void]$fwd.Add("wide_12L_768_sft_core")
[void]$fwd.Add("--seed-from")
[void]$fwd.Add($seed)
[void]$fwd.Add("--log")
[void]$fwd.Add($LogFile)
foreach ($a in $args) { [void]$fwd.Add([string]$a) }

& $inner @fwd
exit $LASTEXITCODE
