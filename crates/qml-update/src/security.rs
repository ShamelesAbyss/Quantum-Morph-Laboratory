//! Cryptographic integrity, signature policy, and hardened archive extraction for Q-UPDATE.

use crc32fast::Hasher as Crc32Hasher;
use flate2::read::{DeflateDecoder, GzDecoder};
use qml_core::sha256_reader;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

/// Signature enforcement policy for downloaded release manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SignaturePolicy {
    /// Allow SHA-256-verified unsigned releases (`signature_mode: "not-configured"`),
    /// while disclosing clearly in the UI that checksums do not authenticate the publisher.
    #[default]
    WarnUnsigned,
    /// Fail closed unless an independent verified signature is present.
    /// Never silently downgrades to checksum-only verification.
    RequireSigned,
}

/// Limits applied during untrusted archive extraction.
#[derive(Debug, Clone, Copy)]
pub struct ExtractLimits {
    pub max_files: usize,
    pub max_single_file_bytes: u64,
    pub max_total_bytes: u64,
}

impl Default for ExtractLimits {
    fn default() -> Self {
        Self {
            max_files: 4_096,
            max_single_file_bytes: 256 * 1024 * 1024,
            max_total_bytes: 1024 * 1024 * 1024,
        }
    }
}

/// Outcome of validating a release manifest and checksums file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub asset_name: String,
    pub asset_bytes: u64,
    pub sha256: String,
    pub checksums_verified: bool,
    pub manifest_verified: bool,
    pub signature_mode: String,
    pub signature_verified: bool,
    pub disclosure: String,
}

/// Validate a relative archive or managed-file path, rejecting traversal, drive prefixes,
/// null bytes, absolute roots, symlinks hints, and Windows reserved device names.
pub fn validate_relative_safe_path(raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("empty or null-containing path rejected".into());
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(format!("absolute path rejected: {raw}"));
    }
    // Reject Windows drive prefix like "C:" or UNC "//server".
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!("drive-prefixed path rejected: {raw}"));
    }

    let mut out = PathBuf::new();
    for part in normalized.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            return Err(format!("path traversal rejected: {raw}"));
        }
        let stem = part.split('.').next().unwrap_or(part).to_ascii_uppercase();
        if matches!(
            stem.as_str(),
            "CON"
                | "PRN"
                | "AUX"
                | "NUL"
                | "COM1"
                | "COM2"
                | "COM3"
                | "COM4"
                | "COM5"
                | "COM6"
                | "COM7"
                | "COM8"
                | "COM9"
                | "LPT1"
                | "LPT2"
                | "LPT3"
                | "LPT4"
                | "LPT5"
                | "LPT6"
                | "LPT7"
                | "LPT8"
                | "LPT9"
        ) {
            return Err(format!("reserved Windows device name rejected: {raw}"));
        }
        let candidate = Path::new(part);
        match candidate.components().next() {
            Some(Component::Normal(_)) => out.push(part),
            _ => return Err(format!("unsafe path component rejected: {raw}")),
        }
    }
    if out.as_os_str().is_empty() {
        return Err(format!("empty normalized path rejected: {raw}"));
    }
    Ok(out)
}

/// Verify `target_filename` against `SHA256SUMS.txt` content (`<64-hex>  <filename>`).
/// Rejects malformed lines, conflicting duplicate entries, and digest mismatches.
pub fn verify_sha256_sums_text(
    sums_text: &str,
    target_filename: &str,
    actual_sha256: &str,
) -> Result<(), String> {
    let want = actual_sha256.to_ascii_lowercase();
    if want.len() != 64 || !want.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("actual SHA-256 digest is malformed".into());
    }
    let mut found: Option<String> = None;
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(hash) = parts.next() else {
            continue;
        };
        let Some(name_raw) = parts.next() else {
            return Err(format!("malformed SHA256SUMS line: {trimmed}"));
        };
        let name = name_raw.trim_start_matches('*');
        if name == target_filename {
            let hash_l = hash.to_ascii_lowercase();
            if hash_l.len() != 64 || !hash_l.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("invalid checksum format for {target_filename}"));
            }
            if let Some(prev) = &found
                && prev != &hash_l
            {
                return Err(format!(
                    "conflicting duplicate SHA256SUMS entries for {target_filename}"
                ));
            }
            found = Some(hash_l);
        }
    }
    match found {
        Some(expected) if expected == want => Ok(()),
        Some(expected) => Err(format!(
            "SHA-256 mismatch for {target_filename}: expected {expected}, got {want}"
        )),
        None => Err(format!("{target_filename} missing from SHA256SUMS.txt")),
    }
}

/// Verify `RELEASE_MANIFEST.json` identity, byte length, SHA-256, and signature policy.
pub fn verify_release_manifest(
    manifest_json: &str,
    expected_tag: &str,
    asset_name: &str,
    actual_bytes: u64,
    actual_sha256: &str,
    policy: SignaturePolicy,
) -> Result<VerificationReport, String> {
    let val: serde_json::Value = serde_json::from_str(manifest_json)
        .map_err(|e| format!("invalid RELEASE_MANIFEST.json: {e}"))?;
    let tag = val
        .get("tag")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "RELEASE_MANIFEST.json missing tag".to_string())?;
    if tag != expected_tag {
        return Err(format!(
            "manifest tag mismatch: expected {expected_tag}, got {tag}"
        ));
    }
    let sig_mode = val
        .get("signature_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("not-configured")
        .to_string();
    let sig_verified = sig_mode != "not-configured"
        && val
            .get("signature_verified")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
    if policy == SignaturePolicy::RequireSigned && !sig_verified {
        return Err(format!(
            "signature policy requires a verified signature (manifest reports signature_mode={sig_mode})"
        ));
    }
    let assets = val
        .get("assets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "RELEASE_MANIFEST.json missing assets array".to_string())?;
    let entry = assets
        .iter()
        .find(|a| a.get("name").and_then(|n| n.as_str()) == Some(asset_name))
        .ok_or_else(|| format!("asset {asset_name} missing from RELEASE_MANIFEST.json"))?;
    let manifest_bytes = entry
        .get("bytes")
        .and_then(|b| b.as_u64())
        .ok_or_else(|| format!("asset {asset_name} missing byte length in manifest"))?;
    let manifest_sha = entry
        .get("sha256")
        .and_then(|s| s.as_str())
        .ok_or_else(|| format!("asset {asset_name} missing sha256 in manifest"))?
        .to_ascii_lowercase();
    if manifest_bytes != actual_bytes {
        return Err(format!(
            "byte length mismatch for {asset_name}: manifest={manifest_bytes}, actual={actual_bytes}"
        ));
    }
    let actual_l = actual_sha256.to_ascii_lowercase();
    if manifest_sha != actual_l {
        return Err(format!(
            "manifest SHA-256 mismatch for {asset_name}: expected {manifest_sha}, got {actual_l}"
        ));
    }
    let disclosure = if sig_verified {
        format!("Verified release signature ({sig_mode}) and SHA-256 manifest.")
    } else {
        "Unsigned release (signature_mode: not-configured). SHA-256 verifies integrity against downloaded manifest/checksums, NOT independent publisher authentication.".to_string()
    };
    Ok(VerificationReport {
        asset_name: asset_name.to_string(),
        asset_bytes: actual_bytes,
        sha256: actual_l,
        checksums_verified: true,
        manifest_verified: true,
        signature_mode: sig_mode,
        signature_verified: sig_verified,
        disclosure,
    })
}

/// Compute lowercase SHA-256 hex digest of a file using `qml_core`.
pub fn hash_file_sha256(path: &Path) -> Result<(u64, String), String> {
    let f = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let len = f
        .metadata()
        .map_err(|e| format!("stat {} failed: {e}", path.display()))?
        .len();
    let hex = sha256_reader(f).map_err(|e| format!("sha256 {} failed: {e}", path.display()))?;
    Ok((len, hex))
}

fn read_le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn read_le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Hardened pure-Rust ZIP extractor (central-directory driven, Store + Deflate only).
/// Rejects path traversal, symlinks, encrypted entries, duplicates, CRC mismatches,
/// and expansion exceeding `limits`.
pub fn extract_zip_safe(
    zip_path: &Path,
    dest_dir: &Path,
    limits: ExtractLimits,
) -> Result<Vec<PathBuf>, String> {
    let mut file = File::open(zip_path).map_err(|e| format!("open zip failed: {e}"))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("stat zip failed: {e}"))?
        .len();
    if total_len < 22 {
        return Err("zip file too small to contain EOCD".into());
    }
    let search_len = total_len.min(65_557);
    let mut tail = vec![0u8; search_len as usize];
    file.seek(SeekFrom::Start(total_len - search_len))
        .map_err(|e| format!("seek zip tail failed: {e}"))?;
    file.read_exact(&mut tail)
        .map_err(|e| format!("read zip tail failed: {e}"))?;

    let eocd_rel = (0..=tail.len().saturating_sub(22))
        .rev()
        .find(|&i| &tail[i..i + 4] == b"PK\x05\x06")
        .ok_or_else(|| "zip EOCD signature not found".to_string())?;
    let eocd = &tail[eocd_rel..];
    let entry_count = read_le_u16(&eocd[10..12]) as usize;
    let cd_size = read_le_u32(&eocd[12..16]) as u64;
    let cd_offset = read_le_u32(&eocd[16..20]) as u64;
    if entry_count == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF {
        return Err("ZIP64 archives are not supported by hardened extractor".into());
    }
    if entry_count > limits.max_files {
        return Err(format!(
            "zip entry count {entry_count} exceeds limit {}",
            limits.max_files
        ));
    }
    if cd_offset
        .checked_add(cd_size)
        .is_none_or(|end| end > total_len)
    {
        return Err("zip central directory bounds invalid".into());
    }

    let mut cd = vec![0u8; cd_size as usize];
    file.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("seek central directory failed: {e}"))?;
    file.read_exact(&mut cd)
        .map_err(|e| format!("read central directory failed: {e}"))?;

    fs::create_dir_all(dest_dir).map_err(|e| format!("create extract dir failed: {e}"))?;
    let mut pos = 0usize;
    let mut total_written = 0u64;
    let mut seen = HashSet::<String>::new();
    let mut extracted = Vec::new();

    for _ in 0..entry_count {
        if pos + 46 > cd.len() || &cd[pos..pos + 4] != b"PK\x01\x02" {
            return Err("invalid central directory entry".into());
        }
        let version_made = read_le_u16(&cd[pos + 4..pos + 6]);
        let flags = read_le_u16(&cd[pos + 8..pos + 10]);
        let method = read_le_u16(&cd[pos + 10..pos + 12]);
        let expected_crc = read_le_u32(&cd[pos + 16..pos + 20]);
        let comp_size = read_le_u32(&cd[pos + 20..pos + 24]) as u64;
        let uncomp_size = read_le_u32(&cd[pos + 24..pos + 28]) as u64;
        let name_len = read_le_u16(&cd[pos + 28..pos + 30]) as usize;
        let extra_len = read_le_u16(&cd[pos + 30..pos + 32]) as usize;
        let comment_len = read_le_u16(&cd[pos + 32..pos + 34]) as usize;
        let ext_attr = read_le_u32(&cd[pos + 38..pos + 42]);
        let local_offset = read_le_u32(&cd[pos + 42..pos + 46]) as u64;
        if pos + 46 + name_len + extra_len + comment_len > cd.len() {
            return Err("truncated central directory entry metadata".into());
        }
        let raw_name = std::str::from_utf8(&cd[pos + 46..pos + 46 + name_len])
            .map_err(|_| "non-UTF-8 zip entry name rejected".to_string())?;
        pos += 46 + name_len + extra_len + comment_len;

        if (flags & 1) != 0 {
            return Err(format!("encrypted zip entry rejected: {raw_name}"));
        }
        // Check Unix symlink bit when created on Unix (high byte == 3).
        let unix_mode = ext_attr >> 16;
        if (version_made >> 8) == 3 && (unix_mode & 0o170000) == 0o120000 {
            return Err(format!("symlink zip entry rejected: {raw_name}"));
        }
        let is_dir = raw_name.ends_with('/') || raw_name.ends_with('\\');
        if is_dir {
            if raw_name.contains("..") {
                return Err(format!("path traversal directory rejected: {raw_name}"));
            }
            continue;
        }
        let rel = validate_relative_safe_path(raw_name)?;
        let norm_key = rel
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        if !seen.insert(norm_key) {
            return Err(format!("duplicate zip entry rejected: {raw_name}"));
        }
        if uncomp_size > limits.max_single_file_bytes {
            return Err(format!(
                "zip entry {raw_name} exceeds single-file limit ({uncomp_size} > {})",
                limits.max_single_file_bytes
            ));
        }

        // Read local file header.
        if local_offset + 30 > total_len {
            return Err("zip local header out of bounds".into());
        }
        let mut lh = [0u8; 30];
        file.seek(SeekFrom::Start(local_offset))
            .map_err(|e| format!("seek local header failed: {e}"))?;
        file.read_exact(&mut lh)
            .map_err(|e| format!("read local header failed: {e}"))?;
        if &lh[0..4] != b"PK\x03\x04" {
            return Err("invalid zip local file header".into());
        }
        let lh_name_len = read_le_u16(&lh[26..28]) as u64;
        let lh_extra_len = read_le_u16(&lh[28..30]) as u64;
        let data_start = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lh_name_len))
            .and_then(|v| v.checked_add(lh_extra_len))
            .ok_or_else(|| "zip data offset overflow".to_string())?;
        if data_start
            .checked_add(comp_size)
            .is_none_or(|end| end > cd_offset)
        {
            return Err("zip compressed payload bounds invalid".into());
        }
        file.seek(SeekFrom::Start(data_start))
            .map_err(|e| format!("seek zip payload failed: {e}"))?;
        let target_path = dest_dir.join(&rel);
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create parent dir {} failed: {e}", parent.display()))?;
        }
        let mut out_file = File::create(&target_path)
            .map_err(|e| format!("create {} failed: {e}", target_path.display()))?;
        let bounded = (&mut file).take(comp_size);
        let written = match method {
            0 => copy_and_crc_bounded(
                bounded,
                &mut out_file,
                limits.max_single_file_bytes,
                expected_crc,
            )?,
            8 => {
                let dec = DeflateDecoder::new(bounded);
                copy_and_crc_bounded(
                    dec,
                    &mut out_file,
                    limits.max_single_file_bytes,
                    expected_crc,
                )?
            }
            other => {
                return Err(format!(
                    "unsupported zip compression method {other} for {raw_name}"
                ));
            }
        };
        if written != uncomp_size {
            return Err(format!(
                "zip uncompressed size mismatch for {raw_name}: header={uncomp_size}, actual={written}"
            ));
        }
        total_written = total_written
            .checked_add(written)
            .ok_or_else(|| "zip total extracted byte overflow".to_string())?;
        if total_written > limits.max_total_bytes {
            return Err(format!(
                "zip total extracted size {total_written} exceeds limit {}",
                limits.max_total_bytes
            ));
        }
        extracted.push(rel);
    }
    Ok(extracted)
}

fn copy_and_crc_bounded<R: Read, W: Write>(
    mut reader: R,
    writer: &mut W,
    max_bytes: u64,
    expected_crc: u32,
) -> Result<u64, String> {
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    let mut crc = Crc32Hasher::new();
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("archive stream read error: {e}"))?;
        if n == 0 {
            break;
        }
        total = total
            .checked_add(n as u64)
            .ok_or_else(|| "archive byte count overflow".to_string())?;
        if total > max_bytes {
            return Err(format!(
                "archive expansion exceeded limit ({total} > {max_bytes})"
            ));
        }
        crc.update(&buf[..n]);
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("archive output write error: {e}"))?;
    }
    let got_crc = crc.finalize();
    if got_crc != expected_crc {
        return Err(format!(
            "CRC-32 mismatch in archive entry: expected {expected_crc:#010x}, got {got_crc:#010x}"
        ));
    }
    Ok(total)
}

/// Hardened pure-Rust `.tar.gz` extractor rejecting symlinks, hardlinks, device nodes,
/// traversal, duplicate normalized paths, and excessive expansion.
pub fn extract_tar_gz_safe(
    tgz_path: &Path,
    dest_dir: &Path,
    limits: ExtractLimits,
) -> Result<Vec<PathBuf>, String> {
    let file = File::open(tgz_path).map_err(|e| format!("open tar.gz failed: {e}"))?;
    let mut gz = GzDecoder::new(file);
    fs::create_dir_all(dest_dir).map_err(|e| format!("create extract dir failed: {e}"))?;

    let mut header = [0u8; 512];
    let mut seen = HashSet::<String>::new();
    let mut extracted = Vec::new();
    let mut total_written = 0u64;
    let mut count = 0usize;

    loop {
        match read_exact_or_eof(&mut gz, &mut header)? {
            false => break,
            true if header.iter().all(|&b| b == 0) => break,
            true => {}
        }
        let stored_sum = parse_tar_octal(&header[148..156])?;
        let mut calc_sum = 0u64;
        for (i, &b) in header.iter().enumerate() {
            if (148..156).contains(&i) {
                calc_sum += b' ' as u64;
            } else {
                calc_sum += b as u64;
            }
        }
        if stored_sum != calc_sum {
            return Err("tar header checksum mismatch".into());
        }
        let name_raw = parse_tar_cstr(&header[0..100])?;
        let prefix = parse_tar_cstr(&header[345..500])?;
        let full_raw = if prefix.is_empty() {
            name_raw
        } else {
            format!("{prefix}/{name_raw}")
        };
        let typeflag = header[156];
        let size = parse_tar_octal(&header[124..136])?;
        if size > limits.max_single_file_bytes {
            return Err(format!("tar entry {full_raw} exceeds single-file limit"));
        }
        match typeflag {
            b'5' => {
                if full_raw.contains("..") {
                    return Err(format!("path traversal tar dir rejected: {full_raw}"));
                }
                continue;
            }
            b'0' | 0 => {}
            b'1' | b'2' => return Err(format!("tar symlink/hardlink rejected: {full_raw}")),
            other => return Err(format!("unsupported tar entry type {other} for {full_raw}")),
        }
        count += 1;
        if count > limits.max_files {
            return Err(format!(
                "tar entry count exceeds limit {}",
                limits.max_files
            ));
        }
        let rel = validate_relative_safe_path(&full_raw)?;
        let norm_key = rel
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        if !seen.insert(norm_key) {
            return Err(format!("duplicate tar entry rejected: {full_raw}"));
        }
        let target_path = dest_dir.join(&rel);
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create parent dir {} failed: {e}", parent.display()))?;
        }
        let mut out_file = File::create(&target_path)
            .map_err(|e| format!("create {} failed: {e}", target_path.display()))?;
        let copied = io::copy(&mut (&mut gz).take(size), &mut out_file)
            .map_err(|e| format!("extract tar entry failed: {e}"))?;
        if copied != size {
            return Err(format!("truncated tar entry: {full_raw}"));
        }
        let pad = (512 - (size % 512)) % 512;
        if pad > 0 {
            let mut trash = [0u8; 512];
            gz.read_exact(&mut trash[..pad as usize])
                .map_err(|e| format!("tar padding read error: {e}"))?;
        }
        total_written = total_written
            .checked_add(copied)
            .ok_or_else(|| "tar total extracted byte overflow".to_string())?;
        if total_written > limits.max_total_bytes {
            return Err("tar total extracted size exceeds limit".into());
        }
        extracted.push(rel);
    }
    Ok(extracted)
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut got = 0usize;
    while got < buf.len() {
        let n = r
            .read(&mut buf[got..])
            .map_err(|e| format!("tar read error: {e}"))?;
        if n == 0 {
            if got == 0 {
                return Ok(false);
            }
            return Err("unexpected EOF inside tar header".into());
        }
        got += n;
    }
    Ok(true)
}

fn parse_tar_cstr(bytes: &[u8]) -> Result<String, String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end])
        .map(|s| s.to_string())
        .map_err(|_| "non-UTF-8 tar entry path rejected".into())
}

fn parse_tar_octal(bytes: &[u8]) -> Result<u64, String> {
    let s = std::str::from_utf8(bytes)
        .map_err(|_| "invalid tar octal field".to_string())?
        .trim_matches(|c: char| c == '\0' || c == ' ');
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| format!("invalid tar octal value: {s}"))
}
