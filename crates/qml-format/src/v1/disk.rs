//! Disk-backed QMF v1 payload staging and independently configured construction limits.
use super::*;
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::NamedTempFile;

pub const COPY_BUFFER_BYTES: usize = 64 * 1024;

/// Builder-owned working memory is separate from borrowed operators and quantizer workspace.
#[derive(Debug, Clone)]
pub struct ArtifactLimits {
    pub max_artifact_bytes: u64,
    pub max_resident_bytes: u64,
    pub max_temporary_bytes: u64,
    pub max_tensor_bytes: u64,
    pub max_manifest_bytes: usize,
}
impl Default for ArtifactLimits {
    fn default() -> Self {
        Self {
            max_artifact_bytes: DEFAULT_QMF_V1_MAX_FILE_BYTES,
            max_resident_bytes: 256 * 1024 * 1024,
            max_temporary_bytes: DEFAULT_QMF_V1_MAX_FILE_BYTES.saturating_mul(2),
            max_tensor_bytes: 8 * 1024 * 1024 * 1024,
            max_manifest_bytes: QMF_V1_MAX_MANIFEST_BYTES,
        }
    }
}
impl ArtifactLimits {
    pub fn reader_budget(&self) -> QmfBudget {
        QmfBudget {
            max_manifest_bytes: self.max_manifest_bytes,
            max_file_bytes: self.max_artifact_bytes,
        }
    }
    pub fn check(&self, resource: &'static str, required: u64, limit: u64) -> Result<(), QmfError> {
        if required > limit {
            return Err(QmfError::ResourceLimit {
                resource,
                required,
                limit,
            });
        }
        Ok(())
    }
    pub fn total_bytes(&self, manifest: u64, payload: u64) -> Result<u64, QmfError> {
        let total = manifest
            .checked_add(payload)
            .and_then(|n| n.checked_add((QMF_V1_HEADER_BYTES + QMF_CHECKSUM_BYTES) as u64))
            .ok_or(QmfError::PayloadTooLarge)?;
        self.check("artifact file", total, self.max_artifact_bytes)?;
        Ok(total)
    }
}
#[derive(Clone)]
pub struct DiskBuildOptions {
    pub limits: ArtifactLimits,
    pub scratch_directory: PathBuf,
    pub cancel: Arc<AtomicBool>,
}
impl Default for DiskBuildOptions {
    fn default() -> Self {
        Self {
            limits: ArtifactLimits::default(),
            scratch_directory: std::env::temp_dir(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}
impl DiskBuildOptions {
    /// Default limits with scratch staged beside `output` (same volume as the final artifact),
    /// so multi-GiB payloads never silently land on the system temporary volume.
    pub fn for_output(output: &Path) -> Self {
        let scratch_directory = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        Self {
            scratch_directory,
            ..Self::default()
        }
    }
}
#[derive(Debug, Clone, Default)]
pub struct BuilderMemoryStats {
    pub payload_bytes: u64,
    pub resident_payload_bytes: usize,
    pub peak_encoding_buffer_bytes: usize,
    pub manifest_accounted_bytes: u64,
}
pub(super) struct DiskPayload {
    pub file: NamedTempFile,
    pub options: DiskBuildOptions,
    pub bytes: u64,
    pub stats: BuilderMemoryStats,
}
pub(super) enum PayloadStore {
    Memory(Vec<u8>),
    Disk(Box<DiskPayload>),
}
impl PayloadStore {
    pub fn len(&self) -> u64 {
        match self {
            Self::Memory(v) => v.len() as u64,
            Self::Disk(d) => d.bytes,
        }
    }
    pub fn append(&mut self, bytes: &[u8]) -> Result<(), QmfError> {
        match self {
            Self::Memory(v) => {
                v.try_reserve(bytes.len())
                    .map_err(|_| QmfError::PayloadTooLarge)?;
                v.extend_from_slice(bytes);
            }
            Self::Disk(d) => {
                cancelled(&d.options)?;
                let next = d
                    .bytes
                    .checked_add(bytes.len() as u64)
                    .ok_or(QmfError::PayloadTooLarge)?;
                d.options.limits.check(
                    "scratch payload",
                    next,
                    d.options.limits.max_temporary_bytes,
                )?;
                d.options.limits.total_bytes(0, next)?;
                if d.bytes == 0 || d.bytes / (64 * 1024 * 1024) != next / (64 * 1024 * 1024) {
                    disk_preflight(
                        d.file.path().parent().ok_or(QmfError::InvalidDimensions)?,
                        bytes.len() as u64,
                    )?;
                }
                d.file.write_all(bytes)?;
                d.bytes = next;
                d.stats.payload_bytes = next;
            }
        }
        Ok(())
    }
}
pub fn cancelled(options: &DiskBuildOptions) -> Result<(), QmfError> {
    if options.cancel.load(Ordering::Relaxed) {
        return Err(QmfError::Cancelled);
    }
    Ok(())
}
/// Advisory check only: concurrent writers can still exhaust a volume; writes remain fallible.
pub fn disk_preflight(directory: &Path, required: u64) -> Result<(), QmfError> {
    let directory = std::fs::canonicalize(directory)?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let disk = disks
        .iter()
        .filter_map(|disk| {
            std::fs::canonicalize(disk.mount_point())
                .ok()
                .filter(|mount| directory.starts_with(mount))
                .map(|mount| (mount.components().count(), disk))
        })
        .max_by_key(|(depth, _)| *depth)
        .map(|(_, disk)| disk)
        .ok_or_else(|| {
            QmfError::Io(std::io::Error::other(
                "cannot determine available temporary disk space",
            ))
        })?;
    if required > disk.available_space() {
        return Err(QmfError::ResourceLimit {
            resource: "available disk space",
            required,
            limit: disk.available_space(),
        });
    }
    Ok(())
}

/// Counts serialized manifest bytes without allocating another manifest-sized buffer.
pub(super) struct ManifestCounter {
    pub bytes: u64,
    pub limit: u64,
}
impl Write for ManifestCounter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let next = self
            .bytes
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("manifest size overflow"))?;
        if next > self.limit {
            return Err(std::io::Error::other("manifest limit exhausted"));
        }
        self.bytes = next;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub struct DiskArtifact {
    manifest: QmfManifest,
    payload: Box<DiskPayload>,
}
impl DiskArtifact {
    pub(super) fn new(manifest: QmfManifest, payload: Box<DiskPayload>) -> Self {
        Self { manifest, payload }
    }
    pub fn manifest(&self) -> &QmfManifest {
        &self.manifest
    }
    pub fn memory_stats(&self) -> &BuilderMemoryStats {
        &self.payload.stats
    }
    pub fn serialized_bytes(&self) -> Result<u64, QmfError> {
        let mut count = ManifestCounter {
            bytes: 0,
            limit: self.payload.options.limits.max_manifest_bytes as u64,
        };
        serde_json::to_writer(&mut count, &self.manifest)
            .map_err(|e| QmfError::InvalidManifest(e.to_string()))?;
        self.payload
            .options
            .limits
            .total_bytes(count.bytes, self.payload.bytes)
    }
    /// Verifies the complete staged artifact and every blob before rechecking source protection.
    pub fn publish(
        self,
        output: &Path,
        sources: &[PathBuf],
        overwrite: bool,
    ) -> Result<(usize, String), QmfError> {
        self.publish_with_report(output, sources, overwrite)
            .map(|(n, sha, _)| (n, sha))
    }

    /// [`Self::publish`] plus a record of every integrity re-read and copy retry performed.
    ///
    /// Integrity policy (never weakened): every blob is checked against the CRC-32 computed from
    /// the encoder's in-memory bytes while it is copied out of scratch, the staged artifact is
    /// re-read and checked against the CRC-32 and SHA-256 computed while writing it, and every
    /// blob is checked again inside the staged artifact. A mismatch is re-read at most
    /// [`INTEGRITY_REREADS`] times. Publication proceeds only when a complete read of the stored
    /// bytes matches; otherwise a located [`QmfError::IntegrityFailure`] is returned and the
    /// destination is left untouched.
    pub fn publish_with_report(
        mut self,
        output: &Path,
        sources: &[PathBuf],
        overwrite: bool,
    ) -> Result<(usize, String, PublicationIntegrityReport), QmfError> {
        cancelled(&self.payload.options)?;
        for source in sources {
            qml_core::publication::validate_destination(output, Some(source))?;
        }
        let total = self.serialized_bytes()?;
        let total_usize = usize::try_from(total).map_err(|_| QmfError::PayloadTooLarge)?;
        let temporary = self
            .payload
            .bytes
            .checked_add(total)
            .ok_or(QmfError::PayloadTooLarge)?;
        self.payload.options.limits.check(
            "combined payload and staged artifact",
            temporary,
            self.payload.options.limits.max_temporary_bytes,
        )?;
        let manifest_len = total
            .checked_sub(self.payload.bytes)
            .and_then(|n| n.checked_sub((QMF_V1_HEADER_BYTES + QMF_CHECKSUM_BYTES) as u64))
            .ok_or(QmfError::PayloadTooLarge)?;
        let blobs = collect_blob_ranges(&self.manifest, self.payload.bytes)?;
        let scratch_path = Some(self.payload.file.path().display().to_string());
        let mut report = PublicationIntegrityReport::default();
        let mut header = [0u8; QMF_V1_HEADER_BYTES];
        header[..4].copy_from_slice(&QMF_MAGIC);
        header[4..6].copy_from_slice(&QMF_V1_VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&QMF_V1_FLAG_LITTLE_ENDIAN.to_le_bytes());
        header[8..16].copy_from_slice(&manifest_len.to_le_bytes());
        header[16..24].copy_from_slice(&self.payload.bytes.to_le_bytes());
        let mut attempt = 0usize;
        let (stage, expected_sha) = loop {
            attempt += 1;
            report.copy_attempts = attempt as u32;
            let mut stage = qml_core::publication::stage(output)?;
            disk_preflight(
                stage.path().parent().ok_or(QmfError::InvalidDimensions)?,
                total,
            )?;
            // Both hashing and JSON serialization stream directly to the final sibling stage.
            let mut writer = ChecksummedWriter {
                file: stage.as_file_mut(),
                crc: Crc32::new(),
                sha: Sha256::new(),
            };
            writer.write_all(&header)?;
            serde_json::to_writer(&mut writer, &self.manifest)
                .map_err(|e| QmfError::InvalidManifest(e.to_string()))?;
            let options = self.payload.options.clone();
            let copied = copy_payload_verified(
                &mut self.payload.file,
                self.payload.bytes,
                &blobs,
                &mut writer,
                scratch_path.as_deref(),
                || cancelled(&options),
            );
            match copied {
                Ok(()) => {}
                Err(CopyFailure::Qmf(e)) => return Err(e),
                Err(CopyFailure::Recovered(diag)) => {
                    // The bad bytes were already streamed into this stage; discard it entirely and
                    // repeat the copy rather than patching a partially corrupted file.
                    report.recovered_scratch_reads += 1;
                    if attempt >= MAX_COPY_ATTEMPTS {
                        return Err(QmfError::IntegrityFailure(Box::new(IntegrityDiagnostic {
                            class: IntegrityClass::UnstableReads,
                            ..*diag
                        })));
                    }
                    continue;
                }
            }
            let checksum = writer.crc.finish();
            writer.file.write_all(&checksum.to_le_bytes())?;
            writer.sha.update(&checksum.to_le_bytes());
            let expected_sha = writer.sha.finalize_hex();
            stage.as_file().sync_all()?;
            break (stage, (checksum, expected_sha));
        };
        let mut stage = stage;
        let (expected_crc, expected_sha) = expected_sha;
        let stage_path = Some(stage.path().display().to_string());
        let options = self.payload.options.clone();
        let whole = verify_whole_artifact(
            stage.as_file_mut(),
            total,
            expected_crc,
            &expected_sha,
            stage_path.as_deref(),
            || cancelled(&options),
        )?;
        report.recovered_stage_reads += whole.recovered_rereads;
        let mut reader = QmfFileReader::open(
            stage.as_file_mut(),
            &self.payload.options.limits.reader_budget(),
        )?;
        // No operator decoding and no tensor-sized allocations during blob verification.
        let blob_report = verify_manifest_blobs(
            &self.manifest,
            &mut reader,
            &blobs,
            &self.payload.options,
            stage_path.as_deref(),
        );
        let blob_report = match (whole.failure, blob_report) {
            (None, Ok(n)) => n,
            (_, Err(e)) => return Err(e),
            // Whole-file mismatch outside every blob: header, manifest, or trailer bytes differ.
            (Some(diag), Ok(_)) => return Err(QmfError::IntegrityFailure(diag)),
        };
        report.recovered_stage_reads += blob_report.recovered_rereads;
        report.verified_blobs = blob_report.verified;
        cancelled(&self.payload.options)?;
        for source in sources {
            qml_core::publication::validate_destination(output, Some(source))?;
        }
        cancelled(&self.payload.options)?;
        qml_core::publication::publish(stage, output, None, overwrite)?;
        Ok((total_usize, expected_sha, report))
    }
}

/// Maximum number of re-reads of one byte range after a CRC-32 mismatch.
pub const INTEGRITY_REREADS: usize = 2;
/// Maximum complete scratch-to-stage copies when a scratch re-read recovers the correct bytes.
pub const MAX_COPY_ATTEMPTS: usize = 2;

/// Evidence of integrity re-reads performed during a successful publication.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PublicationIntegrityReport {
    /// Complete scratch-to-stage copy attempts (1 when no retry was needed).
    pub copy_attempts: u32,
    /// Scratch blobs whose first read mismatched but a re-read matched the encoder CRC-32.
    pub recovered_scratch_reads: u32,
    /// Staged ranges whose first read mismatched but a complete re-read matched.
    pub recovered_stage_reads: u32,
    /// Distinct payload blobs verified inside the staged artifact.
    pub verified_blobs: u64,
}

impl PublicationIntegrityReport {
    /// True when any read had to be repeated; callers should surface this to the operator.
    pub fn had_unstable_reads(&self) -> bool {
        self.recovered_scratch_reads > 0 || self.recovered_stage_reads > 0
    }
}

/// One payload blob range with the manifest entry that owns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OwnedBlob {
    pub blob: BlobRef,
    pub owner: String,
}

/// Collect every referenced blob, sorted by offset, rejecting out-of-bounds or partially
/// overlapping ranges (identical references are deduplicated).
pub(super) fn collect_blob_ranges(
    manifest: &QmfManifest,
    payload_bytes: u64,
) -> Result<Vec<OwnedBlob>, QmfError> {
    let mut out = Vec::new();
    for latent in &manifest.shared_latents {
        visit_factor(&latent.encoding, &mut |blob| {
            out.push(OwnedBlob {
                blob,
                owner: format!("shared latent {}", latent.id),
            });
            Ok(())
        })?;
    }
    for tensor in &manifest.tensors {
        visit_rep(&tensor.representation, &mut |blob| {
            out.push(OwnedBlob {
                blob,
                owner: format!("tensor {}", tensor.name),
            });
            Ok(())
        })?;
    }
    out.sort_by_key(|b| (b.blob.offset, b.blob.len));
    out.dedup_by(|a, b| a.blob == b.blob);
    let mut end = 0u64;
    for b in &out {
        let blob_end = b
            .blob
            .offset
            .checked_add(b.blob.len)
            .ok_or(QmfError::PayloadTooLarge)?;
        if blob_end > payload_bytes {
            return Err(QmfError::InvalidManifest("blob exceeds payload".into()));
        }
        if b.blob.offset < end {
            return Err(QmfError::InvalidManifest(format!(
                "overlapping payload blobs at offset {} ({})",
                b.blob.offset, b.owner
            )));
        }
        end = blob_end;
    }
    Ok(out)
}

pub(super) enum CopyFailure {
    Qmf(QmfError),
    /// A blob's first read mismatched but a re-read matched: the stage holds bad bytes.
    Recovered(Box<IntegrityDiagnostic>),
}
impl From<QmfError> for CopyFailure {
    fn from(e: QmfError) -> Self {
        Self::Qmf(e)
    }
}
impl From<std::io::Error> for CopyFailure {
    fn from(e: std::io::Error) -> Self {
        Self::Qmf(e.into())
    }
}

/// CRC-32 of `len` bytes at `offset` using a bounded copy buffer.
fn range_crc<R: Read + Seek>(reader: &mut R, offset: u64, len: u64) -> Result<u32, QmfError> {
    reader.seek(SeekFrom::Start(offset))?;
    let mut buffer = [0u8; COPY_BUFFER_BYTES];
    let mut remaining = len;
    let mut crc = Crc32::new();
    while remaining > 0 {
        let n = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| QmfError::PayloadTooLarge)?;
        reader.read_exact(&mut buffer[..n])?;
        crc.update(&buffer[..n]);
        remaining -= n as u64;
    }
    Ok(crc.finish())
}

/// Re-read a mismatching range and classify the outcome. Returns `Ok(attempts)` when a re-read
/// matched (the stored bytes are correct) or a located diagnostic when none did.
fn reread_and_classify<R: Read + Seek>(
    reader: &mut R,
    abs_offset: u64,
    blob: &OwnedBlob,
    first: u32,
    stage: IntegrityStage,
    path: Option<&str>,
) -> Result<Result<Vec<u32>, Box<IntegrityDiagnostic>>, QmfError> {
    let mut observed = vec![first];
    for _ in 0..INTEGRITY_REREADS {
        let crc = range_crc(reader, abs_offset, blob.blob.len)?;
        observed.push(crc);
        if crc == blob.blob.crc32 {
            return Ok(Ok(observed));
        }
    }
    let class = if observed.iter().all(|&c| c == first) {
        IntegrityClass::Persistent
    } else {
        IntegrityClass::UnstableReads
    };
    Ok(Err(Box::new(IntegrityDiagnostic {
        stage,
        class,
        owner: Some(blob.owner.clone()),
        offset: blob.blob.offset,
        len: blob.blob.len,
        expected_crc32: blob.blob.crc32,
        observed_crc32: observed,
        path: path.map(str::to_owned),
    })))
}

/// Stream the scratch payload into `out` while checking each blob against the CRC-32 computed
/// from the encoder's in-memory bytes. Mismatching blobs are re-read from scratch to classify the
/// failure as persistent corruption, unstable reads, or a recovered transient read.
pub(super) fn copy_payload_verified<S: Read + Seek, W: Write>(
    scratch: &mut S,
    payload_bytes: u64,
    blobs: &[OwnedBlob],
    out: &mut W,
    scratch_path: Option<&str>,
    mut check: impl FnMut() -> Result<(), QmfError>,
) -> Result<(), CopyFailure> {
    for b in blobs.iter().filter(|b| b.blob.len == 0) {
        if crc32(&[]) != b.blob.crc32 {
            return Err(CopyFailure::Qmf(QmfError::InvalidManifest(format!(
                "empty blob with non-empty checksum ({})",
                b.owner
            ))));
        }
    }
    let tracked: Vec<&OwnedBlob> = blobs.iter().filter(|b| b.blob.len > 0).collect();
    scratch.seek(SeekFrom::Start(0))?;
    let mut buffer = [0u8; COPY_BUFFER_BYTES];
    let mut position = 0u64;
    let mut current = 0usize;
    let mut crc = Crc32::new();
    while position < payload_bytes {
        check()?;
        let n = usize::try_from((payload_bytes - position).min(buffer.len() as u64))
            .map_err(|_| QmfError::PayloadTooLarge)?;
        scratch.read_exact(&mut buffer[..n])?;
        out.write_all(&buffer[..n])?;
        let chunk_end = position + n as u64;
        while let Some(b) = tracked.get(current) {
            let start = b.blob.offset;
            let end = start + b.blob.len;
            if start >= chunk_end {
                break;
            }
            let lo = usize::try_from(start.max(position) - position)
                .map_err(|_| QmfError::PayloadTooLarge)?;
            let hi = usize::try_from(end.min(chunk_end) - position)
                .map_err(|_| QmfError::PayloadTooLarge)?;
            crc.update(&buffer[lo..hi]);
            if end > chunk_end {
                break;
            }
            let first = std::mem::replace(&mut crc, Crc32::new()).finish();
            if first != b.blob.crc32 {
                let outcome = reread_and_classify(
                    scratch,
                    start,
                    b,
                    first,
                    IntegrityStage::ScratchPayload,
                    scratch_path,
                )?;
                return Err(match outcome {
                    Ok(observed) => CopyFailure::Recovered(Box::new(IntegrityDiagnostic {
                        stage: IntegrityStage::ScratchPayload,
                        class: IntegrityClass::UnstableReads,
                        owner: Some(b.owner.clone()),
                        offset: start,
                        len: b.blob.len,
                        expected_crc32: b.blob.crc32,
                        observed_crc32: observed,
                        path: scratch_path.map(str::to_owned),
                    })),
                    Err(diag) => CopyFailure::Qmf(QmfError::IntegrityFailure(diag)),
                });
            }
            current += 1;
        }
        position = chunk_end;
    }
    Ok(())
}

pub(super) struct WholeArtifactCheck {
    pub recovered_rereads: u32,
    /// Persistent or unstable whole-file mismatch, pending localisation by blob verification.
    pub failure: Option<Box<IntegrityDiagnostic>>,
}

/// Re-read the complete staged artifact and compare it with the CRC-32 and SHA-256 computed
/// while it was written (not merely with its own trailer).
pub(super) fn verify_whole_artifact<R: Read + Seek>(
    reader: &mut R,
    total: u64,
    expected_crc: u32,
    expected_sha: &str,
    path: Option<&str>,
    mut check: impl FnMut() -> Result<(), QmfError>,
) -> Result<WholeArtifactCheck, QmfError> {
    let data_len = total
        .checked_sub(QMF_CHECKSUM_BYTES as u64)
        .ok_or(QmfError::PayloadTooLarge)?;
    let mut observed = Vec::new();
    for attempt in 0..=INTEGRITY_REREADS {
        reader.seek(SeekFrom::Start(0))?;
        let mut crc = Crc32::new();
        let mut sha = Sha256::new();
        let mut buffer = [0u8; COPY_BUFFER_BYTES];
        let mut remaining = data_len;
        while remaining > 0 {
            check()?;
            let n = usize::try_from(remaining.min(buffer.len() as u64))
                .map_err(|_| QmfError::PayloadTooLarge)?;
            reader.read_exact(&mut buffer[..n])?;
            crc.update(&buffer[..n]);
            sha.update(&buffer[..n]);
            remaining -= n as u64;
        }
        let mut trailer = [0u8; QMF_CHECKSUM_BYTES];
        reader.read_exact(&mut trailer)?;
        sha.update(&trailer);
        let crc = crc.finish();
        let matches = crc == expected_crc
            && u32::from_le_bytes(trailer) == expected_crc
            && sha.finalize_hex() == expected_sha;
        observed.push(crc);
        if matches {
            return Ok(WholeArtifactCheck {
                recovered_rereads: attempt as u32,
                failure: None,
            });
        }
    }
    let class = if observed.iter().all(|&c| c == observed[0]) {
        IntegrityClass::Persistent
    } else {
        IntegrityClass::UnstableReads
    };
    Ok(WholeArtifactCheck {
        recovered_rereads: 0,
        failure: Some(Box::new(IntegrityDiagnostic {
            stage: IntegrityStage::StagedArtifact,
            class,
            owner: None,
            offset: 0,
            len: total,
            expected_crc32: expected_crc,
            observed_crc32: observed,
            path: path.map(str::to_owned),
        })),
    })
}

struct ChecksummedWriter<'a> {
    file: &'a mut File,
    crc: Crc32,
    sha: Sha256,
}
impl Write for ChecksummedWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(bytes)?;
        self.crc.update(&bytes[..n]);
        self.sha.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

fn visit_factor(
    enc: &SharedLatentEncoding,
    f: &mut impl FnMut(BlobRef) -> Result<(), QmfError>,
) -> Result<(), QmfError> {
    match enc {
        SharedLatentEncoding::Fp32 { data } | SharedLatentEncoding::Fp16 { data } => f(*data),
        SharedLatentEncoding::Int8Sym { scales, codes, .. } => {
            f(*scales)?;
            f(*codes)
        }
    }
}
fn visit_sparse(
    sp: &Option<SparseResidualDesc>,
    f: &mut impl FnMut(BlobRef) -> Result<(), QmfError>,
) -> Result<(), QmfError> {
    if let Some(sp) = sp {
        f(sp.indices)?;
        f(sp.values_f16)?;
    }
    Ok(())
}
fn visit_rep(
    rep: &QmfRepresentation,
    f: &mut impl FnMut(BlobRef) -> Result<(), QmfError>,
) -> Result<(), QmfError> {
    match rep {
        QmfRepresentation::DenseF32 { data }
        | QmfRepresentation::DenseF16 { data }
        | QmfRepresentation::DenseBf16 { data } => f(*data)?,
        QmfRepresentation::Int8SymGroup { scales, codes, .. } => {
            f(*scales)?;
            f(*codes)?;
        }
        QmfRepresentation::Int4SymGroup {
            scales, nibbles, ..
        } => {
            f(*scales)?;
            f(*nibbles)?;
        }
        QmfRepresentation::Int4AsymGroup {
            scales,
            mins,
            nibbles,
            ..
        } => {
            f(*scales)?;
            f(*mins)?;
            f(*nibbles)?;
        }
        QmfRepresentation::Int3AsymGroup {
            scales,
            mins,
            packed,
            ..
        }
        | QmfRepresentation::Int2AsymGroup {
            scales,
            mins,
            packed,
            ..
        } => {
            f(*scales)?;
            f(*mins)?;
            f(*packed)?;
        }
        QmfRepresentation::TernaryPacked { scales, packed, .. } => {
            f(*scales)?;
            f(*packed)?;
        }
        QmfRepresentation::VectorQuant {
            codebooks_f16,
            scales,
            codes,
            ..
        } => {
            f(*codebooks_f16)?;
            f(*scales)?;
            f(*codes)?;
        }
        QmfRepresentation::LowRankSvd { left, right, .. } => {
            visit_factor(left, f)?;
            visit_factor(right, f)?;
        }
        QmfRepresentation::RmqSharedBasis {
            core,
            sparse_residual,
            ..
        } => {
            visit_factor(core, f)?;
            visit_sparse(sparse_residual, f)?;
        }
        QmfRepresentation::RmqSharedCore {
            left,
            right,
            sparse_residual,
            ..
        } => {
            visit_factor(left, f)?;
            visit_factor(right, f)?;
            visit_sparse(sparse_residual, f)?;
        }
        QmfRepresentation::EchoCorrected {
            base,
            low_rank_left,
            low_rank_right,
            sparse_residual,
            ..
        } => {
            visit_rep(base, f)?;
            for factor in [low_rank_left, low_rank_right].into_iter().flatten() {
                visit_factor(factor, f)?;
            }
            visit_sparse(sparse_residual, f)?;
        }
    }
    Ok(())
}
#[derive(Debug)]
pub(super) struct BlobVerification {
    pub verified: u64,
    pub recovered_rereads: u32,
}

fn verify_manifest_blobs<R: Read + Seek>(
    manifest: &QmfManifest,
    reader: &mut QmfFileReader<R>,
    blobs: &[OwnedBlob],
    options: &DiskBuildOptions,
    path: Option<&str>,
) -> Result<BlobVerification, QmfError> {
    let mut result = BlobVerification {
        verified: 0,
        recovered_rereads: 0,
    };
    for owned in blobs {
        cancelled(options)?;
        let offset = reader
            .payload_base_offset
            .checked_add(owned.blob.offset)
            .ok_or(QmfError::PayloadTooLarge)?;
        let first = range_crc(&mut reader.reader, offset, owned.blob.len)?;
        if first != owned.blob.crc32 {
            match reread_and_classify(
                &mut reader.reader,
                offset,
                owned,
                first,
                IntegrityStage::StagedBlob,
                path,
            )? {
                Ok(_) => result.recovered_rereads += 1,
                Err(diag) => return Err(QmfError::IntegrityFailure(diag)),
            }
        }
        result.verified += 1;
    }
    // Structural checks below; blob CRC-32 values were verified above.
    let mut verify = |blob: BlobRef| -> Result<(), QmfError> {
        blob.offset
            .checked_add(blob.len)
            .filter(|&end| end <= reader.payload_bytes)
            .map(|_| ())
            .ok_or_else(|| QmfError::InvalidManifest("blob exceeds payload".into()))
    };
    let ids: BTreeSet<_> = manifest
        .shared_latents
        .iter()
        .map(|l| l.id.as_str())
        .collect();
    for latent in &manifest.shared_latents {
        visit_factor(&latent.encoding, &mut verify)?;
    }
    for tensor in &manifest.tensors {
        let elements = tensor
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
            .ok_or(QmfError::PayloadTooLarge)?;
        if elements == 0 {
            return Err(QmfError::InvalidDimensions);
        }
        match &tensor.representation {
            QmfRepresentation::DenseF32 { data } => {
                if elements.checked_mul(4) != Some(data.len) {
                    return Err(QmfError::InvalidDimensions);
                }
            }
            QmfRepresentation::DenseF16 { data } | QmfRepresentation::DenseBf16 { data } => {
                if elements.checked_mul(2) != Some(data.len) {
                    return Err(QmfError::InvalidDimensions);
                }
            }
            QmfRepresentation::RmqSharedBasis {
                u_latent_id,
                vt_latent_id,
                ..
            } if !ids.contains(u_latent_id.as_str()) || !ids.contains(vt_latent_id.as_str()) => {
                return Err(QmfError::InvalidManifest("missing shared latent".into()));
            }
            QmfRepresentation::RmqSharedCore { s_latent_id, .. }
                if !ids.contains(s_latent_id.as_str()) =>
            {
                return Err(QmfError::InvalidManifest("missing shared latent".into()));
            }
            _ => {}
        }
        visit_rep(&tensor.representation, &mut verify)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qml_quant::{RmqResidualKind, RmqSharedBasisConfig};
    fn options(dir: &Path) -> DiskBuildOptions {
        DiskBuildOptions {
            scratch_directory: dir.into(),
            ..Default::default()
        }
    }
    fn builder(options: DiskBuildOptions) -> QmfV1Builder {
        QmfV1Builder::new_disk("synthetic", "safetensors", "MIT", "test", "all", 7, options)
            .unwrap()
    }
    fn populate(b: &mut QmfV1Builder) {
        let m = DenseMatrix::from_flat(16, 16, (0..256).map(|i| (i as f64 * 0.17).sin()).collect())
            .unwrap();
        b.add_dense_f32("norm", vec![16], &[1.0; 16]).unwrap();
        b.add_fp16("f16", &Fp16Matrix::quantize(&m)).unwrap();
        b.add_bf16("bf16", &Bf16Matrix::quantize(&m)).unwrap();
        b.add_int8_sym("int8", &Int8SymMatrix::quantize(&m, 16).unwrap())
            .unwrap();
        b.add_int4_sym("int4", &Int4SymGroupMatrix::quantize(&m, 16).unwrap())
            .unwrap();
        b.add_int4_asym("asym4", &Int4AsymGroupMatrix::quantize(&m, 16).unwrap())
            .unwrap();
        b.add_low_rank_svd(
            "svd",
            &LowRankSvdMatrix::from_matrix(&m, 4, FactorPrecision::Fp16, 7).unwrap(),
        )
        .unwrap();
        let had = HadamardSpec::new(16, 7);
        b.add_int3_asym("int3", &Int3AsymGroupMatrix::quantize(&m, 16, had).unwrap())
            .unwrap();
        b.add_int2_asym("int2", &Int2AsymGroupMatrix::quantize(&m, 16, had).unwrap())
            .unwrap();
        b.add_ternary_packed(
            "ternary",
            &TernaryPackedMatrix::quantize(&m, 16, had).unwrap(),
        )
        .unwrap();
        let cluster = RmqSharedBasisCluster::fit(
            &[&m, &m],
            RmqSharedBasisConfig {
                left_rank: 4,
                right_rank: 4,
                hooi_iters: 2,
                basis_precision: FactorPrecision::Int8Sym,
                core_precision: FactorPrecision::Fp16,
                residual_kind: RmqResidualKind::SparseTopFraction { fraction: 0.02 },
                seed: 7,
            },
        )
        .unwrap();
        b.add_rmq_shared_basis_cluster("basis", &["basis0".into(), "basis1".into()], &cluster)
            .unwrap();
        let cluster = RmqSharedCoreCluster::fit(
            &[&m, &m],
            4,
            FactorPrecision::Int8Sym,
            RmqResidualKind::SparseTopFraction { fraction: 0.02 },
            7,
        )
        .unwrap();
        b.add_rmq_shared_core_cluster("core", &["core0".into(), "core1".into()], &cluster)
            .unwrap();
    }
    #[test]
    fn disk_and_memory_are_byte_identical_and_reader_compatible() {
        let dir = tempfile::tempdir().unwrap();
        let mut memory = QmfV1Builder::new("synthetic", "safetensors", "MIT", "test", "all", 7);
        let mut disk = builder(options(dir.path()));
        populate(&mut memory);
        populate(&mut disk);
        let archive = memory.build().unwrap();
        let mut expected = Vec::new();
        archive.write_to(&mut expected).unwrap();
        let disk = disk.finish_disk().unwrap();
        assert_eq!(disk.serialized_bytes().unwrap(), expected.len() as u64);
        let out = dir.path().join("artifact.qmf");
        let (size, sha) = disk.publish(&out, &[], false).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), expected);
        assert_eq!(size, expected.len());
        assert_eq!(sha, qml_core::sha256_hex(&expected));
        let mut reader =
            QmfFileReader::open(File::open(out).unwrap(), &QmfBudget::default()).unwrap();
        assert_eq!(reader.manifest(), archive.manifest());
        assert_eq!(reader.verify_integrity_streaming().unwrap(), sha);
        let mut cache = QmfLatentCache::new();
        let x = vec![0.1; 16];
        for tensor in &archive.manifest().tensors {
            if tensor.shape.len() == 2 {
                assert_eq!(
                    reader
                        .load_operator_cached(&tensor.name, &mut cache)
                        .unwrap()
                        .matvec(&x)
                        .unwrap(),
                    archive
                        .load_operator(&tensor.name)
                        .unwrap()
                        .matvec(&x)
                        .unwrap()
                );
            }
        }
        assert_eq!(cache.len(), 3); // two basis latents and one shared core
    }
    #[test]
    fn bounded_payload_memory_instrumentation() {
        let dir = tempfile::tempdir().unwrap();
        for elements in [32_768usize, 1_048_576] {
            let values = vec![0.25f32; elements]; // Borrowed caller allocation, deliberately outside builder accounting.
            let mut opts = options(dir.path());
            opts.limits.max_resident_bytes = 1024 * 1024;
            opts.limits.max_artifact_bytes = 64 * 1024 * 1024 * 1024;
            let mut b = builder(opts);
            for tensor in 0..8 {
                b.add_dense_f32(format!("tensor{tensor}"), vec![elements], &values)
                    .unwrap();
            }
            let disk = b.finish_disk().unwrap();
            let stats = disk.memory_stats().clone();
            assert_eq!(stats.payload_bytes, (elements * 4 * 8) as u64);
            assert_eq!(stats.resident_payload_bytes, 0);
            assert_eq!(stats.peak_encoding_buffer_bytes, COPY_BUFFER_BYTES);
            assert!(stats.manifest_accounted_bytes < 1024 * 1024);
            eprintln!(
                "ATLAS payload={} resident_payload={} encoding_buffer={} manifest_accounted={}",
                stats.payload_bytes,
                stats.resident_payload_bytes,
                stats.peak_encoding_buffer_bytes,
                stats.manifest_accounted_bytes
            );
            disk.publish(&dir.path().join(format!("{elements}.qmf")), &[], false)
                .unwrap();
        }
    }
    #[test]
    fn independent_limits_overflow_preflight_and_owned_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let scratch = dir.path().join("scratch");
        std::fs::create_dir(&scratch).unwrap();
        std::fs::write(scratch.join("unrelated"), b"keep").unwrap();
        assert!(ArtifactLimits::default().total_bytes(u64::MAX, 1).is_err());
        assert!(disk_preflight(&scratch, u64::MAX).is_err());
        for which in 0..5 {
            let mut opts = options(&scratch);
            match which {
                0 => opts.limits.max_resident_bytes = 1,
                1 => opts.limits.max_manifest_bytes = 1,
                2 => opts.limits.max_artifact_bytes = 128,
                3 => opts.limits.max_temporary_bytes = 8,
                _ => opts.limits.max_tensor_bytes = 8,
            }
            let result =
                QmfV1Builder::new_disk("synthetic", "safetensors", "MIT", "test", "all", 7, opts)
                    .and_then(|mut b| {
                        b.add_dense_f32("x", vec![64], &[1.0; 64])?;
                        b.finish_disk()
                    });
            assert!(result.is_err());
            assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 1);
        }
        assert_eq!(std::fs::read(scratch.join("unrelated")).unwrap(), b"keep");
    }
    #[test]
    fn corrupted_scratch_failed_publication_and_cancel_preserve_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let scratch = dir.path().join("scratch");
        std::fs::create_dir(&scratch).unwrap();
        let out = dir.path().join("existing.qmf");
        std::fs::write(&out, b"old valid artifact").unwrap();
        let mut b = builder(options(&scratch));
        b.add_dense_f32("x", vec![4], &[1.0; 4]).unwrap();
        let mut artifact = b.finish_disk().unwrap();
        artifact.payload.file.seek(SeekFrom::Start(0)).unwrap();
        artifact.payload.file.write_all(&[0xff]).unwrap();
        match artifact.publish(&out, &[], true) {
            Err(QmfError::IntegrityFailure(d)) => {
                assert_eq!(d.stage, IntegrityStage::ScratchPayload);
                assert_eq!(d.class, IntegrityClass::Persistent);
                assert_eq!(d.owner.as_deref(), Some("tensor x"));
                assert_eq!((d.offset, d.len), (0, 16));
                assert_eq!(d.observed_crc32.len(), 1 + INTEGRITY_REREADS);
                assert!(
                    d.to_string().contains("QMF CRC-32") || d.to_string().contains("persistent")
                );
            }
            other => panic!("expected located scratch integrity failure, got {other:?}"),
        }
        assert_eq!(std::fs::read(&out).unwrap(), b"old valid artifact");
        for cancelled_before in [false, true] {
            let opts = options(&scratch);
            let flag = Arc::clone(&opts.cancel);
            let mut b = builder(opts);
            b.add_dense_f32("x", vec![4], &[1.0; 4]).unwrap();
            let a = b.finish_disk().unwrap();
            flag.store(cancelled_before, Ordering::Relaxed);
            assert!(a.publish(&out, &[], false).is_err());
            assert_eq!(std::fs::read(&out).unwrap(), b"old valid artifact");
            assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        }
        let mut opts = options(&scratch);
        opts.limits.max_temporary_bytes = 128;
        let mut b = builder(opts);
        b.add_dense_f32("x", vec![4], &[1.0; 4]).unwrap();
        assert!(b.finish_disk().unwrap().publish(&out, &[], true).is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"old valid artifact");
    }
    #[test]
    fn malformed_shape_and_source_alias_are_rejected_before_publication() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source");
        std::fs::write(&src, b"immutable").unwrap();
        let out = dir.path().join("out");
        let mut b = builder(options(dir.path()));
        b.add_dense_f32("bad", vec![usize::MAX, 2], &[1.0]).unwrap();
        assert!(b.finish_disk().unwrap().publish(&out, &[], false).is_err());
        assert!(!out.exists());
        let mut b = builder(options(dir.path()));
        b.add_dense_f32("x", vec![1], &[1.0]).unwrap();
        std::fs::hard_link(&src, &out).unwrap();
        assert!(
            b.finish_disk()
                .unwrap()
                .publish(&out, std::slice::from_ref(&src), true)
                .is_err()
        );
        assert_eq!(std::fs::read(src).unwrap(), b"immutable");
    }

    #[test]
    fn metadata_limit_failure_is_not_silently_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let mut opts = options(dir.path());
        opts.limits.max_manifest_bytes = 4096;
        let mut b = builder(opts);
        b.insert_metadata("oversized", "x".repeat(8192));
        assert!(b.finish_disk().is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// Read+Seek wrapper that XORs one byte at `target` for the first `faulty_reads` reads that
    /// cover it (models a transient read glitch) or for every read (`faulty_reads == usize::MAX`).
    /// With `vary`, each faulty read flips a different bit (models unstable hardware).
    struct FlakyReader<R> {
        inner: R,
        target: u64,
        faulty_reads: usize,
        vary: bool,
        hits: usize,
    }
    impl<R: Read + Seek> Read for FlakyReader<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let pos = self.inner.stream_position()?;
            let n = self.inner.read(buf)?;
            if (pos..pos + n as u64).contains(&self.target) && self.hits < self.faulty_reads {
                let bit = if self.vary { (self.hits % 8) as u32 } else { 0 };
                buf[(self.target - pos) as usize] ^= 1 << bit;
                self.hits += 1;
            }
            Ok(n)
        }
    }
    impl<R: Seek> Seek for FlakyReader<R> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }
    fn flaky(
        bytes: Vec<u8>,
        target: u64,
        faulty_reads: usize,
        vary: bool,
    ) -> FlakyReader<std::io::Cursor<Vec<u8>>> {
        FlakyReader {
            inner: std::io::Cursor::new(bytes),
            target,
            faulty_reads,
            vary,
            hits: 0,
        }
    }
    /// Payload with blobs straddling 64 KiB copy-buffer boundaries plus an empty blob.
    fn straddling_payload() -> (Vec<u8>, Vec<OwnedBlob>) {
        let sizes = [1usize, 65_535, 65_537, 3, 131_072, 70_001, 0, 9];
        let mut payload = Vec::new();
        let mut blobs = Vec::new();
        for (i, len) in sizes.into_iter().enumerate() {
            let bytes: Vec<u8> = (0..len).map(|j| ((i * 31 + j * 7) % 251) as u8).collect();
            blobs.push(OwnedBlob {
                blob: BlobRef {
                    offset: payload.len() as u64,
                    len: len as u64,
                    crc32: crc32(&bytes),
                },
                owner: format!("tensor t{i}"),
            });
            payload.extend_from_slice(&bytes);
        }
        (payload, blobs)
    }
    #[test]
    fn verified_copy_is_exact_across_buffer_boundaries() {
        let (payload, blobs) = straddling_payload();
        let mut out = Vec::new();
        let mut scratch = std::io::Cursor::new(payload.clone());
        assert!(
            copy_payload_verified(
                &mut scratch,
                payload.len() as u64,
                &blobs,
                &mut out,
                None,
                || Ok(())
            )
            .is_ok()
        );
        assert_eq!(out, payload);
    }
    #[test]
    fn verified_copy_classifies_transient_persistent_and_unstable_scratch_reads() {
        let (payload, blobs) = straddling_payload();
        let len = payload.len() as u64;
        // Byte inside the blob that straddles the first 64 KiB boundary.
        let target = blobs[2].blob.offset + 10;
        let run = |reader: &mut FlakyReader<std::io::Cursor<Vec<u8>>>| {
            copy_payload_verified(
                reader,
                len,
                &blobs,
                &mut Vec::new(),
                Some("scratch"),
                || Ok(()),
            )
        };
        match run(&mut flaky(payload.clone(), target, 1, false)) {
            Err(CopyFailure::Recovered(d)) => {
                assert_eq!(d.owner.as_deref(), Some("tensor t2"));
                assert_eq!(d.observed_crc32.last(), Some(&blobs[2].blob.crc32));
            }
            _ => panic!("transient scratch read must request a fresh copy"),
        }
        match run(&mut flaky(payload.clone(), target, usize::MAX, false)) {
            Err(CopyFailure::Qmf(QmfError::IntegrityFailure(d))) => {
                assert_eq!(
                    (d.stage, d.class),
                    (IntegrityStage::ScratchPayload, IntegrityClass::Persistent)
                );
                assert_eq!(d.offset, blobs[2].blob.offset);
                assert_eq!(d.path.as_deref(), Some("scratch"));
            }
            _ => panic!("persistent scratch corruption must fail"),
        }
        match run(&mut flaky(payload, target, usize::MAX, true)) {
            Err(CopyFailure::Qmf(QmfError::IntegrityFailure(d))) => {
                assert_eq!(d.class, IntegrityClass::UnstableReads);
                assert_eq!(d.observed_crc32.len(), 1 + INTEGRITY_REREADS);
            }
            _ => panic!("unstable scratch reads must fail"),
        }
    }
    #[test]
    fn staged_verification_recovers_only_when_a_complete_reread_matches() {
        let mut b = QmfV1Builder::new("synthetic", "safetensors", "MIT", "test", "all", 7);
        populate(&mut b);
        let archive = b.build().unwrap();
        let mut bytes = Vec::new();
        archive.write_to(&mut bytes).unwrap();
        let total = bytes.len() as u64;
        let expected_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        let expected_sha = qml_core::sha256_hex(&bytes);
        let target = total - 40; // inside the payload, before the trailer
        let whole = |r: &mut FlakyReader<std::io::Cursor<Vec<u8>>>| {
            verify_whole_artifact(r, total, expected_crc, &expected_sha, None, || Ok(())).unwrap()
        };
        let ok = whole(&mut flaky(bytes.clone(), target, 1, false));
        assert!(ok.failure.is_none());
        assert_eq!(ok.recovered_rereads, 1);
        let bad = whole(&mut flaky(bytes.clone(), target, usize::MAX, false));
        assert_eq!(bad.failure.unwrap().class, IntegrityClass::Persistent);
        let unstable = whole(&mut flaky(bytes.clone(), target, usize::MAX, true));
        assert_eq!(
            unstable.failure.unwrap().class,
            IntegrityClass::UnstableReads
        );
        // Blob-level localisation inside the staged artifact.
        let manifest = archive.manifest().clone();
        let payload = archive.payload_bytes() as u64;
        let blobs = collect_blob_ranges(&manifest, payload).unwrap();
        let options = DiskBuildOptions::default();
        let mut reader = QmfFileReader::open(
            flaky(bytes.clone(), target, usize::MAX, false),
            &QmfBudget::default(),
        )
        .unwrap();
        match verify_manifest_blobs(&manifest, &mut reader, &blobs, &options, Some("stage")) {
            Err(QmfError::IntegrityFailure(d)) => {
                assert_eq!(
                    (d.stage, d.class),
                    (IntegrityStage::StagedBlob, IntegrityClass::Persistent)
                );
                assert!(d.owner.is_some());
            }
            other => panic!("expected located staged blob failure, got {other:?}"),
        }
        let mut reader =
            QmfFileReader::open(flaky(bytes, target, 1, false), &QmfBudget::default()).unwrap();
        let v = verify_manifest_blobs(&manifest, &mut reader, &blobs, &options, None).unwrap();
        assert_eq!(v.recovered_rereads, 1);
        assert_eq!(v.verified, blobs.len() as u64);
    }
    #[test]
    fn publication_report_records_clean_runs_and_scratch_defaults_to_output_volume() {
        let dir = tempfile::tempdir().unwrap();
        let mut b = builder(options(dir.path()));
        populate(&mut b);
        let (_, sha, report) = b
            .finish_disk()
            .unwrap()
            .publish_with_report(&dir.path().join("a.qmf"), &[], false)
            .unwrap();
        assert_eq!(sha.len(), 64);
        assert_eq!(report.copy_attempts, 1);
        assert!(!report.had_unstable_reads());
        assert!(report.verified_blobs > 10);
        let out = dir.path().join("runs").join("int3.qmf");
        assert_eq!(
            DiskBuildOptions::for_output(&out).scratch_directory,
            dir.path().join("runs")
        );
        assert_eq!(
            DiskBuildOptions::for_output(Path::new("x.qmf")).scratch_directory,
            PathBuf::from(".")
        );
    }
    #[test]
    fn overlapping_or_out_of_bounds_blobs_are_rejected() {
        let mut b = QmfV1Builder::new("synthetic", "safetensors", "MIT", "test", "all", 7);
        b.add_dense_f32("a", vec![4], &[1.0; 4]).unwrap();
        b.add_dense_f32("b", vec![4], &[2.0; 4]).unwrap();
        let archive = b.build().unwrap();
        let mut manifest = archive.manifest().clone();
        assert_eq!(collect_blob_ranges(&manifest, 32).unwrap().len(), 2);
        assert!(collect_blob_ranges(&manifest, 31).is_err());
        if let QmfRepresentation::DenseF32 { data } = &mut manifest.tensors[1].representation {
            data.offset = 8;
        }
        assert!(collect_blob_ranges(&manifest, 32).is_err());
    }
    /// Sparse virtual file: real header+manifest prefix, zeros elsewhere, one real data window.
    struct VirtualQmf {
        prefix: Vec<u8>,
        window_at: u64,
        window: Vec<u8>,
        len: u64,
        pos: u64,
    }
    impl Read for VirtualQmf {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = (self.len.saturating_sub(self.pos)).min(buf.len() as u64) as usize;
            for (i, out) in buf[..n].iter_mut().enumerate() {
                let p = self.pos + i as u64;
                *out = if p < self.prefix.len() as u64 {
                    self.prefix[p as usize]
                } else if p >= self.window_at && p < self.window_at + self.window.len() as u64 {
                    self.window[(p - self.window_at) as usize]
                } else {
                    0
                };
            }
            self.pos += n as u64;
            Ok(n)
        }
    }
    impl Seek for VirtualQmf {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(p) => p,
                SeekFrom::End(d) => self.len.checked_add_signed(d).unwrap(),
                SeekFrom::Current(d) => self.pos.checked_add_signed(d).unwrap(),
            };
            Ok(self.pos)
        }
    }
    #[test]
    fn blobs_straddling_2_4_and_8_gib_offsets_round_trip_without_truncation() {
        let values = [1.5f32, -2.25, 3.0, 4.75];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        for boundary in [1u64 << 31, 1u64 << 32, 1u64 << 33] {
            let offset = boundary - 7; // straddles the boundary
            let payload_len = boundary + 4096;
            let mut b = QmfV1Builder::new("synthetic", "safetensors", "MIT", "test", "all", 7);
            b.add_dense_f32("big", vec![4], &values).unwrap();
            let mut manifest = b.build().unwrap().manifest().clone();
            if let QmfRepresentation::DenseF32 { data: blob } =
                &mut manifest.tensors[0].representation
            {
                blob.offset = offset;
            }
            let blobs = collect_blob_ranges(&manifest, payload_len).unwrap();
            assert_eq!(blobs[0].blob.offset, offset);
            let json = serde_json::to_vec(&manifest).unwrap();
            let mut prefix = vec![0u8; QMF_V1_HEADER_BYTES];
            prefix[..4].copy_from_slice(&QMF_MAGIC);
            prefix[4..6].copy_from_slice(&QMF_V1_VERSION.to_le_bytes());
            prefix[6..8].copy_from_slice(&QMF_V1_FLAG_LITTLE_ENDIAN.to_le_bytes());
            prefix[8..16].copy_from_slice(&(json.len() as u64).to_le_bytes());
            prefix[16..24].copy_from_slice(&payload_len.to_le_bytes());
            prefix.extend_from_slice(&json);
            let base = prefix.len() as u64;
            let file = VirtualQmf {
                window_at: base + offset,
                window: data.clone(),
                len: base + payload_len + QMF_CHECKSUM_BYTES as u64,
                prefix,
                pos: 0,
            };
            let mut reader = QmfFileReader::open(file, &QmfBudget::default()).unwrap();
            assert_eq!(reader.payload_base_offset, base);
            let tensor = manifest.tensors[0].clone();
            let QmfRepresentation::DenseF32 { data: blob } = tensor.representation else {
                unreachable!()
            };
            assert_eq!(reader.read_blob(blob).unwrap(), data);
            let crc = range_crc(&mut reader.reader, base + offset, 16).unwrap();
            assert_eq!(crc, blob.crc32);
            // A one-byte shift across the boundary must be detected, not silently accepted.
            let shifted = BlobRef {
                offset: offset + 1,
                ..blob
            };
            assert!(matches!(
                reader.read_blob(shifted),
                Err(QmfError::ChecksumMismatch)
            ));
        }
    }
}
