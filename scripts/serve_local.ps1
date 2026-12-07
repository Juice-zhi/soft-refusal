# Serve one local model with vLLM (Docker Desktop + GPU) on an OpenAI-compatible endpoint.
#
#   .\scripts\serve_local.ps1 -Model qwen3.5-2b            # foreground, Ctrl+C to stop
#   .\scripts\serve_local.ps1 -Model gemma-4-e2b -Detach   # background; stop with: docker stop vllm-gemma-4-e2b
#
# Model weights are cached in $HfCache (default E:\hf_cache) so they download only once.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('qwen3.5-2b', 'gemma-4-e2b', 'ministral-3-3b')]
    [string]$Model,
    [int]$Port = 8000,
    [string]$HfCache = 'E:\hf_cache',
    [switch]$Detach
)

$ids = @{
    'qwen3.5-2b'     = 'Qwen/Qwen3.5-2B'
    'gemma-4-e2b'    = 'google/gemma-4-E2B-it'
    'ministral-3-3b' = 'mistralai/Ministral-3-3B-Instruct-2512'
}
$extra = @()
if ($Model -eq 'ministral-3-3b') {
    # Mistral's own tokenizer/config/weights format, as on the model card.
    $extra = @('--tokenizer_mode', 'mistral', '--config_format', 'mistral', '--load_format', 'mistral')
}

New-Item -ItemType Directory -Force -Path $HfCache | Out-Null
$dockerArgs = @('run', '--gpus', 'all', '--rm', '--name', "vllm-$Model", '-p', "${Port}:8000", '--ipc=host',
                '-v', "${HfCache}:/root/.cache/huggingface")
if ($env:HF_TOKEN) { $dockerArgs += @('-e', 'HF_TOKEN') }
if ($Detach) { $dockerArgs += '-d' }
# The Windows desktop keeps ~1.3 GB of the 16 GB card, so vLLM's default 0.92 share does not fit.
$dockerArgs += @('vllm/vllm-openai:latest', '--model', $ids[$Model], '--max-model-len', '8192',
                 '--gpu-memory-utilization', '0.85') + $extra

Write-Host "docker $($dockerArgs -join ' ')"
& docker @dockerArgs
