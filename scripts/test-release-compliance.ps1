[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Directory,
    [Parameter(Mandatory)][ValidateSet('x86_64-pc-windows-msvc','x86_64-unknown-linux-gnu')][string]$Target
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$index = Get-Content -LiteralPath "$Directory/third-party-index.json" -Raw | ConvertFrom-Json -AsHashtable
$bom = Get-Content -LiteralPath "$Directory/sbom.cdx.json" -Raw | ConvertFrom-Json -AsHashtable
$policy = Get-Item -LiteralPath "$Directory/THIRD_PARTY_NOTICES.md"
if ($policy.Length -lt 100 -or $index.schema -ne 'qml.release-notices.v1' -or $index.target -ne $Target -or $index.packages.Count -lt 20) { throw 'Incomplete compliance index' }
if ($bom.bomFormat -ne 'CycloneDX' -or $bom.specVersion -ne '1.6' -or $bom.components.Count -ne $index.packages.Count) { throw 'Incomplete CycloneDX SBOM' }
$root = Split-Path -Parent $PSScriptRoot
if ((Get-FileHash -LiteralPath "$root/Cargo.lock" -Algorithm SHA256).Hash -ine $index.cargo_lock_sha256) { throw 'Notice index does not match the release lock' }
$ids = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$paths = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($c in $bom.components) {
    if (-not $ids.Add($c.purl)) { throw "Duplicate SBOM component $($c.purl)" }
}
foreach ($p in $index.packages) {
    if (-not $ids.Remove("pkg:cargo/$($p.name)@$($p.version)")) { throw "No unique SBOM entry for $($p.name) $($p.version)" }
    foreach ($file in $p.notices) {
        if ($file.path -notmatch '^third-party/[a-zA-Z0-9_. /+-]+$' -or $file.path -match '(^|/)\.\.(/|$)' -or -not $paths.Add($file.path)) { throw 'Unsafe or duplicate notice path' }
        $actual = (Get-FileHash -LiteralPath (Join-Path $Directory $file.path) -Algorithm SHA256).Hash
        if ($actual -ine $file.sha256) { throw "Notice SHA-256 mismatch: $($file.path)" }
    }
}
foreach ($base in @('fonts/emoji-icon-font-mit-license.txt','fonts/OFL.txt','fonts/UFL.txt','fonts/Hack-Regular.txt','LICENSE-BoringSSL','LICENSE-other-bits','third_party/fiat/LICENSE','LICENSE-ISC')) {
    if (-not ($paths | Where-Object { $_.EndsWith("/$base",[StringComparison]::Ordinal) })) { throw "Missing known font or crypto notice: $base" }
}
$copied = @(Get-ChildItem -LiteralPath "$Directory/third-party" -File -Recurse)
if ($copied.Count -ne $paths.Count) { throw 'Notice inventory count mismatch' }
Write-Output "Verified ${Target}: $($bom.components.Count) SBOM components and $($copied.Count) notice files."
