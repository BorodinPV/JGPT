#Requires -Version 5.1
# ASCII-only: Windows PowerShell 5.1 parses UTF-8 without BOM as system ANSI.
#
# Paragraph-length SFT on many topics.
# Seeds checkpoints\wide_12L_768_sft\model_best.bin (chat SFT, not facts).
# New dir: checkpoints\wide_12L_768_sft_wide.
#
# GUI reads $LogFile / $EnvFile / $CkptDir below.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$LogFile = Join-Path $Root "training_12L_768_sft_wide.log"
$EnvFile = Join-Path $Root "env\12L-768-sft-wide.env"
$CkptDir = Join-Path $Root "checkpoints\wide_12L_768_sft_wide"

$inner = Join-Path $PSScriptRoot "jgpt-train-12L-768-sft.ps1"
$seed = Join-Path $Root "checkpoints\wide_12L_768_sft\model_best.bin"
if (-not (Test-Path -LiteralPath $seed)) {
    Write-Host "[12L-768-SFT-WIDE] ERROR: missing seed $seed" -ForegroundColor Red
    exit 1
}

$data = Join-Path $Root "data\sft\wide"
$jsonl = @(Get-ChildItem -LiteralPath $data -Filter "*.jsonl" -File -ErrorAction SilentlyContinue)
if ($jsonl.Count -eq 0) {
    Write-Host "[12L-768-SFT-WIDE] ERROR: no jsonl in $data" -ForegroundColor Red
    Write-Host "  Build it with scripts\sft-filter-clean.py --dst data\sft\wide (see scripts\README.md)" -ForegroundColor Red
    exit 1
}

for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq "--ckpt-dir" -and ($i + 1) -lt $args.Count) {
        $name = [string]$args[$i + 1]
        $blocked = @(
            "wide_12L_768_sft",
            "wide_12L_768_sft_facts",
            "wide_12L_768_sft_core",
            "wide_12L_768_16k_1024",
            "wide_28L_sft"
        )
        if ($blocked -contains $name) {
            Write-Host "[12L-768-SFT-WIDE] ERROR: --ckpt-dir $name would overwrite another run" -ForegroundColor Red
            exit 1
        }
    }
}

$fwd = New-Object System.Collections.Generic.List[string]
[void]$fwd.Add("--env")
[void]$fwd.Add("env\12L-768-sft-wide.env")
[void]$fwd.Add("--data-dir")
[void]$fwd.Add("data\sft\wide")
[void]$fwd.Add("--ckpt-dir")
[void]$fwd.Add("wide_12L_768_sft_wide")
[void]$fwd.Add("--seed-from")
[void]$fwd.Add($seed)
[void]$fwd.Add("--log")
[void]$fwd.Add($LogFile)
foreach ($a in $args) { [void]$fwd.Add([string]$a) }

& $inner @fwd
exit $LASTEXITCODE
