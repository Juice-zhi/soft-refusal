# Run the three local models one after another on a split:
# start the vLLM container, wait until it answers, generate, stop it, next model.
#
#   .\scripts\run_local_models.ps1 -Split pilot
#   .\scripts\run_local_models.ps1 -Split rq1_all -Models qwen3.5-2b

param(
    [string]$Split = 'pilot',
    [string[]]$Models = @('qwen3.5-2b', 'ministral-3-3b', 'gemma-4-e2b'),
    [int]$Concurrency = 16,
    [int]$ReadyTimeoutMin = 30
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

foreach ($m in $Models) {
    Write-Host "=== $m : starting vLLM ==="
    docker rm -f "vllm-$m" 2>$null | Out-Null
    & "$PSScriptRoot\serve_local.ps1" -Model $m -Detach | Out-Null

    $deadline = (Get-Date).AddMinutes($ReadyTimeoutMin)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        try { Invoke-RestMethod -Uri 'http://localhost:8000/v1/models' -TimeoutSec 5 | Out-Null; $ready = $true; break }
        catch {
            $state = docker inspect -f '{{.State.Running}}' "vllm-$m" 2>$null
            if ($state -ne 'true') { Write-Host "Container stopped early. Last log lines:"; docker logs --tail 40 "vllm-$m"; break }
            Start-Sleep -Seconds 10
        }
    }
    if (-not $ready) { Write-Host "$m did not become ready; skipping."; docker rm -f "vllm-$m" 2>$null | Out-Null; continue }

    Write-Host "=== $m : generating ($Split) ==="
    conda run -n softrefusal --no-capture-output python "$root\scripts\02_generate.py" --model $m --split $Split --concurrency $Concurrency
    docker stop "vllm-$m" | Out-Null
}
Write-Host "All done."
