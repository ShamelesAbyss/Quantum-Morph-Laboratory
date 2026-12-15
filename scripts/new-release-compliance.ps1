[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('x86_64-pc-windows-msvc','x86_64-unknown-linux-gnu')][string]$Target,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [switch]$RequireComplete
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (Test-Path -LiteralPath $OutputDirectory) { throw "Compliance destination already exists: $OutputDirectory" }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
Push-Location $root
try {
    $raw = cargo metadata --locked --format-version 1 --filter-platform $Target
    if ($LASTEXITCODE -ne 0) { throw "Locked Cargo metadata failed for $Target" }
    $meta = ($raw -join "`n") | ConvertFrom-Json -AsHashtable
    if (-not $meta.resolve.nodes) { throw 'Cargo resolution graph missing' }
    $nodes = @{}; $packages = @{}
    foreach ($node in $meta.resolve.nodes) { $nodes[$node.id] = $node }
    foreach ($pkg in $meta.packages) { $packages[$pkg.id] = $pkg }
    $roots = @($meta.packages | Where-Object { $_.id -in $meta.workspace_members -and $_.name -in @('qml-cli','qml-desktop') })
    if ($roots.Count -ne 2) { throw 'Expected both release binaries in the workspace graph' }
    $pending = [Collections.Generic.Queue[string]]::new()
    $closure = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($pkg in $roots) { $pending.Enqueue($pkg.id) }
    while ($pending.Count) {
        $id = $pending.Dequeue()
        if (-not $closure.Add($id)) { continue }
        if (-not $nodes.ContainsKey($id)) { throw "Missing Cargo graph node: $id" }
        foreach ($dep in $nodes[$id].deps) {
            if (@($dep.dep_kinds | Where-Object { $_.kind -ne 'dev' }).Count) { $pending.Enqueue($dep.pkg) }
        }
    }
    $externals = @($meta.packages | Where-Object { $closure.Contains($_.id) -and $_.source } | Sort-Object name,version)
    if (-not $externals.Count) { throw 'Empty third-party graph' }
    $copy = [Collections.Generic.List[object]]::new()
    $index = [Collections.Generic.List[object]]::new()
    $supplements = @{}
    $supplementRoot = Join-Path $root 'compliance/upstream'
    $supplementIndex = Join-Path $supplementRoot 'index.json'
    if (Test-Path -LiteralPath $supplementIndex) {
        foreach ($record in (Get-Content -LiteralPath $supplementIndex -Raw | ConvertFrom-Json -AsHashtable)) {
            $key = "$($record.name)-$($record.version)"
            if ($supplements.ContainsKey($key)) { throw "Duplicate review record: $key" }
            $supplements[$key] = $record
        }
    }
    $must = @{
        'ring' = @('LICENSE','LICENSE-BoringSSL','LICENSE-other-bits','third_party/fiat/LICENSE')
        'rustls' = @('LICENSE-MIT','LICENSE-ISC','LICENSE-APACHE')
        'epaint_default_fonts' = @('fonts/emoji-icon-font-mit-license.txt','fonts/UFL.txt','fonts/OFL.txt','fonts/Hack-Regular.txt')
    }
    foreach ($required in $must.Keys) {
        if (-not ($externals.name -contains $required)) { throw "Expected reviewed runtime input not found: $required" }
    }
    foreach ($pkg in $externals) {
        if ($pkg.source -ne 'registry+https://github.com/rust-lang/crates.io-index') { throw "Unreviewed source: $($pkg.source)" }
        if ($pkg.name -notmatch '^[a-zA-Z0-9_-]+$' -or $pkg.version -notmatch '^[a-zA-Z0-9.+-]+$') { throw 'Unexpected package coordinates' }
        if (-not ($pkg.license -or $pkg.license_file)) { throw "No declared license: $($pkg.name) $($pkg.version)" }
        $dir = Split-Path -Parent $pkg.manifest_path
        $selected = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        foreach ($item in Get-ChildItem -LiteralPath $dir -File -Recurse) {
            if ($item.Name -match '^(LICEN[CS]E|NOTICE|COPYRIGHT|COPYING|AUTHORS|OFL|UFL|PATENTS)([._-]|$)' -or $item.Name -match '[-_]license\.txt$') {
                $null = $selected.Add([IO.Path]::GetRelativePath($dir,$item.FullName).Replace('\','/'))
            }
        }
        if ($pkg.license_file) { $null = $selected.Add($pkg.license_file.Replace('\','/')) }
        if ($must.ContainsKey($pkg.name)) { foreach ($rel in $must[$pkg.name]) { $null = $selected.Add($rel) } }
        $records = foreach ($rel in @($selected | Sort-Object -CaseSensitive)) {
            if ($rel -notmatch '^[a-zA-Z0-9_. /+-]+$' -or $rel -match '(^|/)\.\.(/|$)' -or $rel.StartsWith('/')) { throw "Unsafe notice path: $rel" }
            $file = Get-Item -LiteralPath (Join-Path $dir $rel)
            if ($file.PSIsContainer -or $file.LinkType -or $file.Length -le 0 -or $file.Length -gt 1048576) { throw "Invalid notice file: $rel" }
            $archivePath = "third-party/$($pkg.name)-$($pkg.version)/$rel"
            $copy.Add(@{source=$file.FullName;path=$archivePath})
            [ordered]@{path=$archivePath;sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
        }
        $records = @($records)
        $key = "$($pkg.name)-$($pkg.version)"
        if ($records.Count -eq 0 -and $supplements.ContainsKey($key)) {
            $review = $supplements[$key]
            if ($review.revision -notmatch '^[0-9a-f]{40}$') { throw "Unpinned supplement: $key" }
            $vcs = Get-Content -LiteralPath "$dir/.cargo_vcs_info.json" -Raw | ConvertFrom-Json
            if ($vcs.git.sha1 -cne $review.revision) { throw "Supplement does not match the published crate VCS revision: $key" }
            foreach ($entry in $review.files) {
                if ($entry.path -notmatch '^[a-zA-Z0-9_.-]+$' -or $entry.path -in @('.','..') -or $entry.url -notmatch "^https://raw[.]githubusercontent[.]com/[^/]+/[^/]+/$($review.revision)/" -or $entry.sha256 -notmatch '^[0-9a-f]{64}$') { throw "Unsafe or invalid supplement: $key" }
                $file = Get-Item -LiteralPath "$supplementRoot/$key/$($entry.path)"
                if ($file.PSIsContainer -or $file.LinkType -or $file.Length -le 0 -or $file.Length -gt 1048576) { throw "Invalid supplement file: $key" }
                if ((Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ine $entry.sha256) { throw "Supplement hash mismatch: $key" }
                $archivePath = "third-party/$key/upstream/$($entry.path)"
                $copy.Add(@{source=$file.FullName;path=$archivePath})
                $records += [ordered]@{path=$archivePath;sha256=$entry.sha256;source_url=$entry.url}
            }
        }
        $index.Add([ordered]@{name=$pkg.name; version=$pkg.version; declared_license=$pkg.license; repository=$pkg.repository; notices=$records})

    }
    $unresolved = @($index | Where-Object { $_.notices.Count -eq 0 } | ForEach-Object { "$($_.name)@$($_.version)" })
    if ($RequireComplete -and $unresolved.Count) { throw "Unresolved third-party notice inputs ($Target): $($unresolved -join ', ')" }
    # This is an input graph, intentionally conservative and not a claim about executable linkage.
    $components = foreach ($item in $index) {
        $purl = "pkg:cargo/$($item.name)@$($item.version)"
        $obj = [ordered]@{type='library';name=$item.name;version=$item.version;purl=$purl;'bom-ref'=$purl}
        if ($item.declared_license) {
            $obj.properties = @(@{name='qml:cargo:declared-license';value=$item.declared_license})
        }
        $obj
    }
    $bom = [ordered]@{bomFormat='CycloneDX';specVersion='1.6';version=1;metadata=@{component=@{type='application';name='Quantum Morph Laboratory';version=$roots[0].version};properties=@(@{name='qml:build:target';value=$Target},@{name='qml:build:scope';value='target-filtered-non-dev-cargo-inputs'})};components=@($components)}
    $null = New-Item -ItemType Directory -Path $OutputDirectory
    foreach ($entry in $copy) {
        $to = Join-Path $OutputDirectory $entry.path
        $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $to)
        Copy-Item -LiteralPath $entry.source -Destination $to
    }
    $lock = (Get-FileHash -LiteralPath 'Cargo.lock' -Algorithm SHA256).Hash.ToLowerInvariant()
    [ordered]@{schema='qml.release-notices.v1';target=$Target;cargo_lock_sha256=$lock;unresolved_notice_inputs=$unresolved;packages=@($index)} | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath "$OutputDirectory/third-party-index.json" -Encoding utf8NoBOM
    $bom | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath "$OutputDirectory/sbom.cdx.json" -Encoding utf8NoBOM
    @"
# QML third-party notices ($Target)

QML itself remains MIT. Read the per-package index and preserved upstream files in third-party/.
The SBOM covers resolved, non-dev target-filtered Cargo inputs, including build inputs, not a measured list of objects linked into the binaries.
Embedded default-font inputs: epaint_default_fonts (Hack, Noto Emoji, Ubuntu Light, and emoji-icon-font). Preserve the version-specific upstream notices as shipped.
Cryptographic inputs include ring (including upstream BoringSSL, other-bits and fiat notices) and rustls.
Package notices not present in a crate tarball are flagged by empty notices arrays for human review, not represented as cleared.
Fonts and cryptography listing is not an artwork ownership opinion. Review the release asset register separately.
"@ | Set-Content -LiteralPath "$OutputDirectory/THIRD_PARTY_NOTICES.md" -Encoding utf8NoBOM
    Write-Output "Generated $Target compliance inventory: $($index.Count) Cargo packages, $($copy.Count) notice files."
}
finally { Pop-Location }
