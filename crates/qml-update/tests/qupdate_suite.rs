use crc32fast::Hasher as Crc32Hasher;
use flate2::Compression;
use flate2::write::GzEncoder;
use qml_update::{
    ExtractLimits, GitHubAsset, GitHubRelease, MANAGED_FILES_FILENAME, ManagedFileEntry,
    ManagedFilesManifest, SignaturePolicy, TransactionState, UpdateCheckOutcome, UpdateLock,
    check_no_active_workloads, evaluate_release, execute_transaction, extract_tar_gz_safe,
    extract_zip_safe, hash_file_sha256, is_compatible_upgrade, parse_semver_tag,
    prepare_transaction, validate_official_url, validate_relative_safe_path,
    verify_release_manifest, verify_sha256_sums_text,
};
use semver::Version;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use tempfile::TempDir;

fn build_stored_zip(entries: &[(&str, &[u8], u16, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, version_made, ext_attr) in entries {
        let local_offset = out.len() as u32;
        let mut crc_h = Crc32Hasher::new();
        crc_h.update(data);
        let crc = crc_h.finalize();
        let name_b = name.as_bytes();
        // Local header
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // store
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);
        // Central directory header
        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&version_made.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&ext_attr.to_le_bytes());
        cd.extend_from_slice(&local_offset.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    // EOCD
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn build_tar_gz(name: &str, typeflag: u8, data: &[u8]) -> Vec<u8> {
    let mut header = [0u8; 512];
    let nb = name.as_bytes();
    header[..nb.len()].copy_from_slice(nb);
    header[100..108].copy_from_slice(b"0000755\0");
    header[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
    header[148..156].copy_from_slice(b"        ");
    header[156] = typeflag;
    header[257..263].copy_from_slice(b"ustar\0");
    let sum: u64 = header.iter().map(|&b| b as u64).sum();
    header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    let mut tar = Vec::new();
    tar.extend_from_slice(&header);
    tar.extend_from_slice(data);
    let pad = (512 - (data.len() % 512)) % 512;
    tar.resize(tar.len() + pad + 1024, 0);
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&tar).unwrap();
    enc.finish().unwrap()
}

fn make_release(tag: &str, draft: bool, prerelease: bool) -> GitHubRelease {
    GitHubRelease {
        tag_name: tag.into(),
        name: Some(format!("{tag} | LUMINA")),
        body: Some("Concise notes".into()),
        draft,
        prerelease,
        html_url: None,
        published_at: None,
        assets: vec![
            GitHubAsset {
                name: format!("Quantum-Morph-Laboratory-{tag}-Windows-x64-Portable.zip"),
                browser_download_url: format!(
                    "https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/download/{tag}/Quantum-Morph-Laboratory-{tag}-Windows-x64-Portable.zip"
                ),
                size: 1234,
            },
            GitHubAsset {
                name: "SHA256SUMS.txt".into(),
                browser_download_url: format!(
                    "https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/download/{tag}/SHA256SUMS.txt"
                ),
                size: 200,
            },
            GitHubAsset {
                name: "RELEASE_MANIFEST.json".into(),
                browser_download_url: format!(
                    "https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/download/{tag}/RELEASE_MANIFEST.json"
                ),
                size: 400,
            },
        ],
    }
}

#[test]
fn semver_and_prerelease_rules() {
    let cur = Version::parse("0.12.4").unwrap();
    let newer = parse_semver_tag("v0.13.0").unwrap();
    let equal = parse_semver_tag("v0.12.4").unwrap();
    let older = parse_semver_tag("v0.11.0").unwrap();
    let pre = parse_semver_tag("v0.13.0-rc.1").unwrap();
    assert!(is_compatible_upgrade(&cur, &newer, false, false));
    assert!(!is_compatible_upgrade(&cur, &equal, false, false));
    assert!(!is_compatible_upgrade(&cur, &older, false, false));
    assert!(!is_compatible_upgrade(&cur, &newer, true, false));
    assert!(!is_compatible_upgrade(&cur, &newer, false, true));
    assert!(!is_compatible_upgrade(&cur, &pre, false, false));

    match evaluate_release(
        &make_release("v0.13.0", false, false),
        &cur,
        "windows",
        "x86_64",
    )
    .unwrap()
    {
        UpdateCheckOutcome::Available(r) => assert_eq!(r.codename, "LUMINA"),
        other => panic!("expected Available, got {other:?}"),
    }
    assert!(matches!(
        evaluate_release(
            &make_release("v0.13.0", false, true),
            &cur,
            "windows",
            "x86_64"
        )
        .unwrap(),
        UpdateCheckOutcome::SkippedPrereleaseOrDraft { .. }
    ));
    assert!(matches!(
        evaluate_release(
            &make_release("v0.12.4", false, false),
            &cur,
            "windows",
            "x86_64"
        )
        .unwrap(),
        UpdateCheckOutcome::UpToDate { .. }
    ));
}

#[test]
fn origin_allowlist_and_signature_policy_never_downgrade() {
    assert!(
        validate_official_url("https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases")
            .is_ok()
    );
    assert!(validate_official_url("https://objects.githubusercontent.com/abc").is_ok());
    assert!(validate_official_url("http://github.com/a").is_err());
    assert!(validate_official_url("https://evil.example.com/pkg.zip").is_err());
    assert!(validate_official_url("https://user:pass@github.com/a").is_err());

    let digest = "a".repeat(64);
    let manifest = format!(
        r#"{{"tag":"v0.13.0","signature_mode":"not-configured","assets":[{{"name":"pkg.zip","bytes":10,"sha256":"{digest}"}}]}}"#
    );
    // WarnUnsigned succeeds with explicit disclosure.
    let rep = verify_release_manifest(
        &manifest,
        "v0.13.0",
        "pkg.zip",
        10,
        &digest,
        SignaturePolicy::WarnUnsigned,
    )
    .unwrap();
    assert!(!rep.signature_verified);
    assert!(rep.disclosure.contains("Unsigned"));
    // RequireSigned fails closed — never downgrades silently.
    assert!(
        verify_release_manifest(
            &manifest,
            "v0.13.0",
            "pkg.zip",
            10,
            &digest,
            SignaturePolicy::RequireSigned,
        )
        .is_err()
    );

    assert!(verify_sha256_sums_text(&format!("{digest}  pkg.zip\n"), "pkg.zip", &digest).is_ok());
    assert!(
        verify_sha256_sums_text(
            &format!("{}  pkg.zip\n", "b".repeat(64)),
            "pkg.zip",
            &digest
        )
        .is_err()
    );
}

#[test]
fn archive_extractors_reject_traversal_symlinks_duplicates_and_bombs() {
    let tmp = TempDir::new().unwrap();
    for bad in ["../evil", "C:/win", "/abs", "a\\..\\b", "CON.txt", "a\0b"] {
        assert!(
            validate_relative_safe_path(bad).is_err(),
            "should reject {bad}"
        );
    }

    // Valid zip
    let ok_zip = tmp.path().join("ok.zip");
    fs::write(
        &ok_zip,
        build_stored_zip(&[("bin/qml.exe", b"hello", 0, 0)]),
    )
    .unwrap();
    let files = extract_zip_safe(
        &ok_zip,
        &tmp.path().join("out_ok"),
        ExtractLimits::default(),
    )
    .unwrap();
    assert_eq!(files.len(), 1);

    // Traversal zip
    let trav_zip = tmp.path().join("trav.zip");
    fs::write(&trav_zip, build_stored_zip(&[("../pwn.exe", b"x", 0, 0)])).unwrap();
    assert!(
        extract_zip_safe(
            &trav_zip,
            &tmp.path().join("out_trav"),
            ExtractLimits::default()
        )
        .is_err()
    );

    // Unix symlink zip
    let sym_zip = tmp.path().join("sym.zip");
    fs::write(
        &sym_zip,
        build_stored_zip(&[("link", b"/etc/passwd", 3 << 8, 0o120777 << 16)]),
    )
    .unwrap();
    assert!(
        extract_zip_safe(
            &sym_zip,
            &tmp.path().join("out_sym"),
            ExtractLimits::default()
        )
        .is_err()
    );

    // Duplicate zip
    let dup_zip = tmp.path().join("dup.zip");
    fs::write(
        &dup_zip,
        build_stored_zip(&[("App.exe", b"1", 0, 0), ("app.exe", b"2", 0, 0)]),
    )
    .unwrap();
    assert!(
        extract_zip_safe(
            &dup_zip,
            &tmp.path().join("out_dup"),
            ExtractLimits::default()
        )
        .is_err()
    );

    // Size limit bomb zip
    let bomb_zip = tmp.path().join("bomb.zip");
    fs::write(
        &bomb_zip,
        build_stored_zip(&[("big.bin", b"0123456789", 0, 0)]),
    )
    .unwrap();
    let tiny = ExtractLimits {
        max_files: 10,
        max_single_file_bytes: 4,
        max_total_bytes: 4,
    };
    assert!(extract_zip_safe(&bomb_zip, &tmp.path().join("out_bomb"), tiny).is_err());

    // Tar symlink rejected
    let sym_tgz = tmp.path().join("sym.tar.gz");
    fs::write(&sym_tgz, build_tar_gz("badlink", b'2', b"")).unwrap();
    assert!(
        extract_tar_gz_safe(
            &sym_tgz,
            &tmp.path().join("out_tarsym"),
            ExtractLimits::default()
        )
        .is_err()
    );

    // Tar valid
    let ok_tgz = tmp.path().join("ok.tar.gz");
    fs::write(&ok_tgz, build_tar_gz("pkg/qml", b'0', b"bin")).unwrap();
    assert_eq!(
        extract_tar_gz_safe(
            &ok_tgz,
            &tmp.path().join("out_tarok"),
            ExtractLimits::default()
        )
        .unwrap()
        .len(),
        1
    );
}

#[test]
fn workload_lock_toctou_and_rollback_preserve_user_data() {
    let tmp = TempDir::new().unwrap();
    assert!(check_no_active_workloads(false, false, false, false).is_ok());
    assert!(check_no_active_workloads(true, false, false, false).is_err());
    assert!(check_no_active_workloads(false, true, false, false).is_err());

    let lock1 = UpdateLock::acquire(tmp.path()).unwrap();
    assert!(UpdateLock::acquire(tmp.path()).is_err());
    drop(lock1);
    assert!(UpdateLock::acquire(tmp.path()).is_ok());

    let install_dir = tmp.path().join("QML Install With Spaces");
    let staging_dir = tmp.path().join("staging");
    let backup_dir = tmp.path().join("backup");
    fs::create_dir_all(install_dir.join("models")).unwrap();
    fs::create_dir_all(&staging_dir).unwrap();

    fs::write(install_dir.join("app.bin"), b"OLD_V1").unwrap();
    fs::write(
        install_dir.join("models/user.qmf"),
        b"USER_MODEL_DO_NOT_TOUCH",
    )
    .unwrap();
    fs::write(staging_dir.join("app.bin"), b"NEW_V2").unwrap();
    let (sz, sha) = hash_file_sha256(&staging_dir.join("app.bin")).unwrap();
    let manifest = ManagedFilesManifest {
        schema: "qml-managed-files-v1".into(),
        version: "0.13.0".into(),
        primary_executable: "app.bin".into(),
        files: vec![ManagedFileEntry {
            relative_path: "app.bin".into(),
            size_bytes: sz,
            sha256: sha,
        }],
    };
    fs::write(
        staging_dir.join(MANAGED_FILES_FILENAME),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Test forced startup failure -> automatic rollback + user data intact.
    let (_, journal) = prepare_transaction(
        "0.12.4",
        "0.13.0",
        &install_dir,
        &staging_dir,
        &backup_dir,
        "app.bin",
        0,
    )
    .unwrap();
    let tx_rb = execute_transaction(&journal, |_exe, _tx| Err("simulated crash".into())).unwrap();
    assert_eq!(tx_rb.state, TransactionState::RolledBack);
    assert_eq!(fs::read(install_dir.join("app.bin")).unwrap(), b"OLD_V1");
    assert_eq!(
        fs::read(install_dir.join("models/user.qmf")).unwrap(),
        b"USER_MODEL_DO_NOT_TOUCH"
    );

    // Test TOCTOU tampering detection before commit.
    fs::write(staging_dir.join("app.bin"), b"TAMPERED").unwrap();
    assert!(execute_transaction(&journal, |_exe, _tx| Ok(())).is_err());
    assert_eq!(fs::read(install_dir.join("app.bin")).unwrap(), b"OLD_V1");

    // Test clean commit when staged file matches manifest.
    fs::write(staging_dir.join("app.bin"), b"NEW_V2").unwrap();
    let (_, journal2) = prepare_transaction(
        "0.12.4",
        "0.13.0",
        &install_dir,
        &staging_dir,
        &backup_dir,
        "app.bin",
        0,
    )
    .unwrap();
    let tx_ok = execute_transaction(&journal2, |exe, _tx| {
        assert_eq!(fs::read(exe).unwrap(), b"NEW_V2");
        Ok(())
    })
    .unwrap();
    assert_eq!(tx_ok.state, TransactionState::Committed);
    assert_eq!(fs::read(install_dir.join("app.bin")).unwrap(), b"NEW_V2");
    assert_eq!(
        fs::read(install_dir.join("models/user.qmf")).unwrap(),
        b"USER_MODEL_DO_NOT_TOUCH"
    );
}

#[allow(dead_code)]
fn touch_file(p: &Path, data: &[u8]) {
    let mut f = File::create(p).unwrap();
    f.write_all(data).unwrap();
}
