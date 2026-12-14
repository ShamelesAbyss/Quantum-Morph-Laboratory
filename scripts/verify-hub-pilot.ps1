[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$RunDirectory,
    [switch]$ExpectRuntimeOverride
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exe = (Get-Item -LiteralPath $Executable).FullName
$run = [IO.Path]::GetFullPath($RunDirectory)
if (Test-Path -LiteralPath $run) { throw 'Use a new isolated pilot run directory' }
$null = New-Item -ItemType Directory -Path $run
foreach ($var in @('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HUGGINGFACEHUB_API_TOKEN','QML_MODELS_DIR')) {
    [Environment]::SetEnvironmentVariable($var, $null, 'Process')
}
$env:QML_HOME = Join-Path $run 'model-home'
$repo = 'ShamelesAbyss/SmolLM2-360M-Instruct-QMF'
$revision = 'd7a316b17697d152a668d0fdf0c9e5d88e0c5d4a'
$variant = 'int3-general.qmf'
$hash = 'fe5a6c460f7bce09c8a6d519b2d7af8a3db3c33c9b153b7aa0ea1a4c2fe878e8'
$aliasName = 'int3_hadamard:int3-general'
& $exe version --json
if ($LASTEXITCODE -ne 0) { throw 'Packaged CLI cannot start on this host' }
& $exe pull $repo --variant $variant --revision $revision
if ($LASTEXITCODE -ne 0) { throw 'Anonymous pinned pull failed' }
$list = & $exe list --json
if ($LASTEXITCODE -ne 0) { throw 'Cannot read registry' }
$entries = @((($list -join "`n") | ConvertFrom-Json) | Where-Object { $_.id -ceq $aliasName })
if ($entries.Count -ne 1) { throw 'Pilot alias missing or ambiguous' }
$r = $entries[0]
if ($r.revision -cne $revision -or $r.qmf_bytes -ne 147894928 -or $r.qmf_sha256 -cne $hash -or
    (Get-FileHash -LiteralPath $r.qmf_path -Algorithm SHA256).Hash -ine $hash) { throw 'Downloaded model identity mismatch' }
if ($ExpectRuntimeOverride -and ($r.context_limit -ne 2048 -or
    (Get-FileHash -LiteralPath $r.config_path -Algorithm SHA256).Hash -ine '6f5414f3686927c2418f46dc63391ee0c32046cc3163592c15375a50b3be0b3c')) { throw 'Pilot runtime configuration not selected' }
if ((Get-FileHash -LiteralPath $r.tokenizer_path -Algorithm SHA256).Hash -ine '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c') { throw 'Pilot tokenizer identity mismatch' }
$out = & $exe run $aliasName --backend cpu --temperature 0 --max-tokens 4 --prompt 'Say hello.' 2>&1
if ($LASTEXITCODE -ne 0) { throw 'CPU first-token probe failed' }
$out | Out-Host
if (($out -join "`n") -notmatch '\b[1-4] tok\b' -or ($out -join "`n") -notmatch '\bHello\b') { throw 'No expected token or generation telemetry in pilot response' }
[ordered]@{
    platform = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    executable_sha256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
    revision = $revision
    variant = $variant
    qmf_sha256 = $hash
    context_limit = $r.context_limit
    first_token_cpu = $true
    network_isolation_attested = $false
} | ConvertTo-Json | Set-Content -LiteralPath "$run/gate-evidence.json" -Encoding utf8NoBOM
