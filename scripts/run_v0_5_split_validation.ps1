param(
    [string]$RepositoryRoot = (Join-Path $PSScriptRoot ".."),
    [string]$GraphdecoRoot = "",
    [string]$OutputRoot = "artifacts\gaussaudit_v0_5_bonsai_split",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
if (-not $GraphdecoRoot) { throw "Pass -GraphdecoRoot with a separately obtained Graphdeco checkout." }
$env:PYTHONPATH = "$GraphdecoRoot;$env:PYTHONPATH"
$env:GAUSSAUDIT_GRAPHDECO_ROOT = $GraphdecoRoot
$configPath = Join-Path $RepositoryRoot "configs\v0_5\split_validation\bonsai_spare_top2048_split.json"
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$runner = Join-Path $RepositoryRoot "integrations\graphdeco\replay_worker.py"
$source = Join-Path $GraphdecoRoot "data\bonsai"
$checkpoint = Join-Path $GraphdecoRoot "output\gaussaudit_bonsai_native_250k_i3099\chkpnt3099.pth"
$control = Join-Path $RepositoryRoot "configs\v0_5\controls\bonsai_spare_2048\audit_summary.json"
$torchHome = Join-Path $GraphdecoRoot "output\.torch_cache"
$progress = Join-Path $OutputRoot "split_progress.log"
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

foreach ($block in $config.runtime_blocks) {
    foreach ($seed in $config.outer_seeds) {
        $target = Join-Path $OutputRoot "block_$block\seed_$seed"
        $result = Join-Path $target "result.json"
        if (Test-Path -LiteralPath $result) {
            continue
        }
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        Add-Content -LiteralPath $progress -Value "$(Get-Date -Format o) START block_$block/seed_$seed"
        $env:TORCH_HOME = $torchHome
        # PowerShell 5 can promote a native process' harmless stderr warning
        # (for example torchvision deprecation text) into a terminating error
        # when the script-wide preference is Stop.  Preserve the complete
        # worker log and gate only on the actual process exit code.
        $previousErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $Python $runner `
            -s $source `
            -m (Join-Path $target "model") `
            --eval `
            -r 4 `
            --start_checkpoint $checkpoint `
            --audit_summary $control `
            --replay_steps 3000 `
            --heldout_views 0 `
            --rollout_seed $seed `
            --output $result `
            --result_scene bonsai `
            --result_branch direct `
            --branch top_gradient_split `
            --direct_packet_count 1 `
            --extended_metrics `
            --torch_home $torchHome *> (Join-Path $target "worker.log")
        $workerExitCode = $LASTEXITCODE
        $ErrorActionPreference = $previousErrorAction
        if ($workerExitCode -ne 0) {
            throw "split validation failed: block_$block/seed_$seed"
        }
        Add-Content -LiteralPath $progress -Value "$(Get-Date -Format o) DONE block_$block/seed_$seed"
    }
}

Add-Content -LiteralPath $progress -Value "$(Get-Date -Format o) COMPLETE"
