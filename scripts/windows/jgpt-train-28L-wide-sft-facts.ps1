#Requires -Version 5.1
# ASCII-only: Windows PowerShell 5.1 parses UTF-8 without BOM as system ANSI.
#
# Short factual SFT on top of the frozen chat SFT (wide_28L_sft_baseline_clean).
# Does NOT overwrite checkpoints\wide_28L_sft.
#
# GUI reads $LogFile / $EnvFile / $CkptDir below.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$LogFile = Join-Path $Root "training_28L_wide_sft_facts.log"
$EnvFile = Join-Path $Root "env\28L-wide-sft-facts.env"
$CkptDir = Join-Path $Root "checkpoints\wide_28L_sft_facts"

$inner = Join-Path $PSScriptRoot "jgpt-train-28L-wide-sft.ps1"
$seed = Join-Path $Root "checkpoints\wide_28L_sft_baseline_clean\model_best.bin"
if (-not (Test-Path -LiteralPath $seed)) {
    $seed = Join-Path $Root "checkpoints\wide_28L_sft\model_best.bin"
}

$fwd = New-Object System.Collections.Generic.List[string]
[void]$fwd.Add("--env")
[void]$fwd.Add("env\28L-wide-sft-facts.env")
[void]$fwd.Add("--data-dir")
[void]$fwd.Add("data\sft\facts")
[void]$fwd.Add("--ckpt-dir")
[void]$fwd.Add("wide_28L_sft_facts")
[void]$fwd.Add("--seed-from")
[void]$fwd.Add($seed)
[void]$fwd.Add("--log")
[void]$fwd.Add($LogFile)
foreach ($a in $args) { [void]$fwd.Add([string]$a) }

& $inner @fwd
exit $LASTEXITCODE
