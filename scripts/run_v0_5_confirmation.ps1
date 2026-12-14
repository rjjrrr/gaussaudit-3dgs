param(
    [string]$RepositoryRoot = (Join-Path $PSScriptRoot ".."),
    [string]$GraphdecoRoot = "",
    [string]$OutputRoot = "artifacts\gaussaudit_v0_5_bonsai_confirmation",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
if (-not $GraphdecoRoot) { throw "Pass -GraphdecoRoot with a separately obtained Graphdeco checkout." }
$env:GAUSSAUDIT_REPO_ROOT = $RepositoryRoot
$env:GAUSSAUDIT_DATA_ROOT = Join-Path $GraphdecoRoot "data"
$env:GAUSSAUDIT_ARTIFACT_ROOT = Join-Path $GraphdecoRoot "output"

$manifestRoot = Join-Path $RepositoryRoot "configs\v0_5\bonsai_confirmation"
$runner = Join-Path $RepositoryRoot "scripts\run_frozen_matrix.py"
$torchHome = Join-Path $GraphdecoRoot "output\.torch_cache"
$progressLog = Join-Path $OutputRoot "confirmation_progress.log"
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

$manifests = Get-ChildItem -Path $manifestRoot -Filter "*.json" -Recurse |
    Where-Object { $_.Name -ne "registry.json" } |
    Sort-Object FullName

# registry.json hashes every cleaned, frozen manifest. verify_release.py checks
# those identities before a publication replay is started.

foreach ($manifest in $manifests) {
    $payload = Get-Content -LiteralPath $manifest.FullName -Raw | ConvertFrom-Json
    $block = "block_$($payload.runtime_block)"
    $action = [string]$payload.action_name
    $target = Join-Path $OutputRoot (Join-Path $block $action)
    $started = Get-Date -Format o
    Add-Content -LiteralPath $progressLog -Value "$started START $block/$action"

    & $Python $runner `
        --manifest $manifest.FullName `
        --python $Python `
        --graphdeco-root $GraphdecoRoot `
        --output-root $target `
        --extended-metrics `
        --torch-home $torchHome

    if ($LASTEXITCODE -ne 0) {
        throw "v0.5 confirmation failed: $block/$action"
    }
    $finished = Get-Date -Format o
    Add-Content -LiteralPath $progressLog -Value "$finished DONE $block/$action"
}

Add-Content -LiteralPath $progressLog -Value "$(Get-Date -Format o) COMPLETE"
