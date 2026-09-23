#Requires -Version 5.1
# ASCII-only: Windows PowerShell 5.1 parses UTF-8 without BOM as system ANSI.
#
# Short factual SFT on top of checkpoints\wide_12L_768_sft\model_best.bin.
# New dir: checkpoints\wide_12L_768_sft_facts. Does NOT write the chat SFT dir.
#
# GUI reads $LogFile / $EnvFile / $CkptDir below.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$LogFile = Join-Path $Root "training_12L_768_sft_facts.log"
$EnvFile = Join-Path $Root "env\12L-768-sft-facts.env"
$CkptDir = Join-Path $Root "checkpoints\wide_12L_768_sft_facts"

$inner = Join-Path $PSScriptRoot "jgpt-train-12L-768-sft.ps1"
$seed = Join-Path $Root "checkpoints\wide_12L_768_sft\model_best.bin"
if (-not (Test-Path -LiteralPath $seed)) {
    Write-Host "[12L-768-SFT-FACTS] ERROR: missing seed $seed" -ForegroundColor Red
    Write-Host "  Finish the chat SFT first: .\scripts\windows\jgpt-train-12L-768-sft.cmd --no-build" -ForegroundColor Red
    exit 1
}

for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq "--ckpt-dir" -and ($i + 1) -lt $args.Count) {
        $name = [string]$args[$i + 1]
        if ($name -in @("wide_12L_768_sft", "wide_12L_768_16k_1024", "wide_28L_sft")) {
            Write-Host "[12L-768-SFT-FACTS] ERROR: --ckpt-dir $name would overwrite another run" -ForegroundColor Red
            exit 1
        }
    }
}

$fwd = New-Object System.Collections.Generic.List[string]
[void]$fwd.Add("--env")
[void]$fwd.Add("env\12L-768-sft-facts.env")
[void]$fwd.Add("--data-dir")
[void]$fwd.Add("data\sft\facts")
[void]$fwd.Add("--ckpt-dir")
[void]$fwd.Add("wide_12L_768_sft_facts")
[void]$fwd.Add("--seed-from")
[void]$fwd.Add($seed)
[void]$fwd.Add("--log")
[void]$fwd.Add($LogFile)
foreach ($a in $args) { [void]$fwd.Add([string]$a) }

& $inner @fwd
exit $LASTEXITCODE
