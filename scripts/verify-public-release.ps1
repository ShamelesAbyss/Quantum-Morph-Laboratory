param(
    [Parameter(Mandatory)][ValidatePattern('^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.-]+)?$')][string]$Tag,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$Commit,
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$')][string]$Repository
)
# CI verification only: no user-facing downloader, proxy, mirror or updater.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$headers = @{ Accept = 'application/vnd.github+json'; 'User-Agent' = 'QML-release-integrity-verification' }
$api = "https://api.github.com/repos/$Repository/releases"
# Shared runner IPs often exhaust the 60/hour unauthenticated REST quota. Retry only rate-limit
# responses (HTTP 403/429), waiting for the advertised quota reset (bounded); every other failure
# stays fatal. Verification remains unauthenticated so it observes what an anonymous user sees.
function Invoke-PublicApi([string]$Uri, [hashtable]$Headers, [string]$OutFile = '') {
    $deadline = [DateTimeOffset]::UtcNow.AddMinutes(70)
    for ($attempt = 1; ; $attempt++) {
        try {
            if ($OutFile) { return Invoke-WebRequest -Uri $Uri -Headers $Headers -OutFile $OutFile }
            return Invoke-RestMethod -Uri $Uri -Headers $Headers
        } catch {
            $response = $_.Exception.Response
            $code = if ($response) { [int]$response.StatusCode } else { 0 }
            if ($code -ne 403 -and $code -ne 429) { throw }
            $wait = [Math]::Min(300, 30 * $attempt)
            $reset = $null
            if ($response.Headers.Contains('X-RateLimit-Reset')) {
                $reset = [long](@($response.Headers.GetValues('X-RateLimit-Reset'))[0])
                $wait = [Math]::Max(5, $reset - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 5)
            }
            if ([DateTimeOffset]::UtcNow.AddSeconds($wait) -gt $deadline) { throw }
            Write-Host "Public API rate-limited (HTTP $code, attempt $attempt); waiting $wait s for quota reset"
            Start-Sleep -Seconds $wait
        }
    }
}
$release = Invoke-PublicApi "$api/tags/$Tag" $headers
if ($release.draft -or $release.tag_name -cne $Tag) { throw 'Public release identity mismatch' }
$expectedPre = $env:ALLOW_PRERELEASE -eq 'true'
if ([bool]$release.prerelease -ne $expectedPre) { throw 'Public release maturity flag mismatch' }
if (-not $expectedPre) {
    $latest = Invoke-PublicApi "$api/latest" $headers
    if ($latest.tag_name -cne $Tag) { throw 'Release is not latest' }
}
$dist = Join-Path $PWD "target/public-verification-$Tag"
if (Test-Path -LiteralPath $dist) { throw 'Verification staging already exists' }
New-Item -ItemType Directory -Path $dist | Out-Null
$names = @(
    "Quantum-Morph-Laboratory-$Tag-Windows-x64.exe",
    "Quantum-Morph-Laboratory-$Tag-Windows-x64-Portable.zip",
    "Quantum-Morph-Laboratory-$Tag-Windows-x64-Compliance.zip",
    "Quantum-Morph-Laboratory-$Tag-Linux-x64.tar.gz",
    "Quantum-Morph-Laboratory-$Tag-Source.tar.gz",
    'RELEASE_MANIFEST.json', 'SHA256SUMS.txt'
)
if ($env:SIGN_RELEASES -eq 'true') { $names += 'RELEASE_MANIFEST.sigstore.json' }
if ($release.assets.Count -ne $names.Count) { throw 'Unexpected public asset coverage' }
foreach ($name in $names) {
    $assets = @($release.assets | Where-Object { $_.name -ceq $name })
    if ($assets.Count -ne 1 -or $assets[0].size -le 0 -or $assets[0].size -gt 1GB) { throw "Missing, duplicate or oversized public asset: $name" }
    # Resolve only native GitHub's asset API internally. Never print or publish asset URLs.
    $assetUri = "https://api.github.com/repos/$Repository/releases/assets/$($assets[0].id)?verification=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())"
    Invoke-PublicApi $assetUri @{Accept='application/octet-stream'; 'User-Agent'='QML-release-integrity-verification'} (Join-Path $dist $name) | Out-Null
    if ((Get-Item -LiteralPath (Join-Path $dist $name)).Length -ne $assets[0].size) { throw "Public asset byte count mismatch: $name" }
}
New-Item -ItemType Directory -Force -Path target | Out-Null
$contract = Join-Path $PWD 'target/public-release-contract'
rustc --edition=2024 -D warnings scripts/release_contract.rs -o $contract
if ($LASTEXITCODE -ne 0) { throw 'Cannot compile independent verifier' }
& $contract verify $dist $Tag $Commit
if ($LASTEXITCODE -ne 0) { throw 'Public provenance or checksum verification failed' }
$portable = Join-Path $dist 'windows-portable'
Expand-Archive -LiteralPath "$dist/Quantum-Morph-Laboratory-$Tag-Windows-x64-Portable.zip" -DestinationPath $portable
$standaloneCompliance = Join-Path $dist 'standalone-compliance'
Expand-Archive -LiteralPath "$dist/Quantum-Morph-Laboratory-$Tag-Windows-x64-Compliance.zip" -DestinationPath $standaloneCompliance
& "$PSScriptRoot/test-release-compliance.ps1" -Target 'x86_64-pc-windows-msvc' -Directory $standaloneCompliance
& "$PSScriptRoot/test-release-compliance.ps1" -Target 'x86_64-pc-windows-msvc' -Directory "$portable/compliance"
if ((Get-FileHash -LiteralPath "$standaloneCompliance/third-party-index.json").Hash -cne (Get-FileHash -LiteralPath "$portable/compliance/third-party-index.json").Hash) { throw 'Standalone and portable compliance inventories differ' }
$standaloneHash = (Get-FileHash -LiteralPath "$dist/Quantum-Morph-Laboratory-$Tag-Windows-x64.exe" -Algorithm SHA256).Hash
$portableHash = (Get-FileHash -LiteralPath "$portable/qml-desktop.exe" -Algorithm SHA256).Hash
if ($standaloneHash -cne $portableHash) { throw 'Public standalone and portable desktop differ' }
& $contract package $portable
if ($LASTEXITCODE -ne 0) { throw 'Public Windows package documentation is incomplete' }
if (-not $IsWindows) {
    tar -xzf "$dist/Quantum-Morph-Laboratory-$Tag-Linux-x64.tar.gz" -C $dist
    if ($LASTEXITCODE -ne 0) { throw 'Public Linux archive cannot be extracted' }
    $linux = Join-Path $dist "Quantum-Morph-Laboratory-$Tag-Linux-x64"
    & "$PSScriptRoot/test-release-compliance.ps1" -Target 'x86_64-unknown-linux-gnu' -Directory "$linux/compliance"
    & $contract package $linux
    if ($LASTEXITCODE -ne 0) { throw 'Public Linux package documentation is incomplete' }
    $version = & "$linux/qml" --version
    if ($LASTEXITCODE -ne 0 -or $version.Trim() -cne "qml $($Tag.Substring(1))") { throw 'Public Linux CLI smoke test failed' }
} else {
    $version = & "$portable/qml.exe" --version
    if ($LASTEXITCODE -ne 0 -or $version.Trim() -cne "qml $($Tag.Substring(1))") { throw 'Public Windows CLI smoke test failed' }
}
$sourceDir = Join-Path $dist "Quantum-Morph-Laboratory-$Tag-Source"
tar -xzf "$dist/Quantum-Morph-Laboratory-$Tag-Source.tar.gz" -C $dist
if ($LASTEXITCODE -ne 0) { throw 'Public source archive cannot be extracted' }
foreach ($triple in @('x86_64-unknown-linux-gnu','x86_64-pc-windows-msvc')) {
    & "$PSScriptRoot/test-release-compliance.ps1" -Target $triple -Directory "$sourceDir/compliance/$triple"
}
if ($env:SIGN_RELEASES -eq 'true') {
    cosign verify-blob --bundle "$dist/RELEASE_MANIFEST.sigstore.json" --certificate-identity "https://github.com/$Repository/.github/workflows/release.yml@refs/tags/$Tag" --certificate-oidc-issuer https://token.actions.githubusercontent.com "$dist/RELEASE_MANIFEST.json"
    if ($LASTEXITCODE -ne 0) { throw 'Public signature identity validation failed' }
}
Write-Output "Verified native public release $Tag : $($names.Count) assets, exact source commit, complete SHA-256 coverage, latest and maturity flags"
