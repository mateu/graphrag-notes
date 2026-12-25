//! Portable logical backup creation, verification, and fresh-target restore.
//!
//! Archives are a manifest plus a streaming JSONL payload. They intentionally
//! contain application records, never a copied live database directory.

use anyhow::{bail, Context, Result};
use graphrag_core::{PortableBackupManifest, PortableEmbeddingIdentity, PortableRecord};
#[cfg(test)]
use graphrag_db::init_persistent;
use graphrag_db::{migrations, Repository, PORTABLE_TABLES};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const MANIFEST_FILE: &str = "manifest.json";
const RECORDS_FILE: &str = "records.jsonl";
const EXPORT_PAGE_SIZE: usize = 256;
/// Upper bound for the staged engine's shutdown before activation.
const STAGED_RELEASE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct BackupSummary {
    pub path: PathBuf,
    pub schema_version: u32,
    pub records: u64,
    pub record_counts: BTreeMap<String, u64>,
    pub includes_embeddings: bool,
    pub dry_run: bool,
}

/// Create a new portable archive. `path` must not already exist: replacing an
/// existing backup in place could turn an interrupted export into a plausible
/// but incomplete recovery artifact.
pub async fn create_backup(
    repo: &Repository,
    path: &Path,
    include_embeddings: bool,
) -> Result<BackupSummary> {
    if path.exists() {
        bail!(
            "refusing to overwrite existing backup {}; choose a new path",
            path.display()
        );
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        bail!("backup parent {} does not exist", parent.display());
    }
    let staging = sibling_staging_path(path, "backup")?;
    fs::create_dir(&staging)
        .with_context(|| format!("create backup staging directory {}", staging.display()))?;

    let created = async {
        let mut manifest =
            PortableBackupManifest::new(migrations::latest_version(), include_embeddings);
        if include_embeddings {
            let metadata = repo
                .portable_embedding_metadata()
                .await?
                .context("--include-embeddings requires initialized embedding model metadata")?;
            manifest.embedding_identity = Some(PortableEmbeddingIdentity {
                provider: metadata.embedding.provider,
                model: metadata.embedding.model,
                dimension: metadata.embedding.dimension,
            });
        }

        let records_path = staging.join(RECORDS_FILE);
        let payload = write_records(repo, &records_path, include_embeddings).await?;
        manifest.payload = payload;
        manifest.record_counts = count_records(&records_path)?;
        manifest.validate_format().map_err(anyhow::Error::msg)?;
        write_manifest(&staging.join(MANIFEST_FILE), &manifest)?;
        Ok::<_, anyhow::Error>(manifest)
    }
    .await;

    match created {
        Ok(manifest) => {
            // Verify the finalized artifact before exposing it at the requested
            // path. A failed verification leaves no completed backup behind.
            verify_backup(&staging)?;
            fs::rename(&staging, path).with_context(|| {
                format!(
                    "publish verified backup from {} to {}",
                    staging.display(),
                    path.display()
                )
            })?;
            Ok(summary_from_manifest(path, &manifest, false))
        }
        Err(error) => {
            let _ = fs::remove_dir_all(&staging);
            Err(error)
        }
    }
}

/// Validate an archive without opening or changing a database.
pub fn verify_backup(path: &Path) -> Result<BackupSummary> {
    let manifest = read_manifest(path)?;
    validate_manifest_schema(&manifest)?;
    let payload_path = path.join(&manifest.payload.path);
    verify_payload(&payload_path, &manifest)?;
    Ok(summary_from_manifest(path, &manifest, false))
}

/// Export the portable record stream as a standalone JSONL file with a
/// sidecar `<path>.manifest.json`. This is the same validated logical format
/// as `backup create`, merely packaged for tooling that expects a JSONL file.
pub async fn export_jsonl(repo: &Repository, path: &Path) -> Result<BackupSummary> {
    if path.exists() || jsonl_manifest_path(path).exists() {
        bail!(
            "refusing to overwrite existing export {} or its manifest sidecar",
            path.display()
        );
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        bail!("export parent {} does not exist", parent.display());
    }
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("export path must have a UTF-8 file name")?;
    let staging = sibling_staging_path(path, "export")?;
    fs::create_dir(&staging)?;
    let result = async {
        let staged_payload = staging.join(filename);
        let mut manifest = PortableBackupManifest::new(migrations::latest_version(), false);
        manifest.payload = write_records(repo, &staged_payload, false).await?;
        manifest.payload.path = filename.to_string();
        manifest.record_counts = count_records(&staged_payload)?;
        manifest.validate_format().map_err(anyhow::Error::msg)?;
        verify_payload(&staged_payload, &manifest)?;
        write_manifest(&staging.join(MANIFEST_FILE), &manifest)?;
        Ok::<_, anyhow::Error>(manifest)
    }
    .await;
    match result {
        Ok(manifest) => {
            fs::rename(staging.join(filename), path)?;
            fs::rename(staging.join(MANIFEST_FILE), jsonl_manifest_path(path))?;
            fs::remove_dir(&staging)?;
            Ok(summary_from_manifest(path, &manifest, false))
        }
        Err(error) => {
            let _ = fs::remove_dir_all(&staging);
            Err(error)
        }
    }
}

/// Verify a standalone JSONL export and its sidecar manifest without opening
/// a database.
#[cfg(test)]
pub fn verify_jsonl(path: &Path) -> Result<BackupSummary> {
    let manifest = read_manifest_file(&jsonl_manifest_path(path))?;
    validate_manifest_schema(&manifest)?;
    let name = path.file_name().and_then(|name| name.to_str());
    if name != Some(manifest.payload.path.as_str()) {
        bail!("JSONL manifest payload name does not match the export path");
    }
    verify_payload(path, &manifest)?;
    Ok(summary_from_manifest(path, &manifest, false))
}

fn verify_payload(payload_path: &Path, manifest: &PortableBackupManifest) -> Result<()> {
    if !payload_path.is_file() {
        bail!(
            "portable backup payload {} is missing",
            payload_path.display()
        );
    }

    let validation = inspect_records(payload_path, manifest)?;
    if validation.bytes != manifest.payload.bytes {
        bail!(
            "portable backup byte count mismatch: manifest {}, payload {}",
            manifest.payload.bytes,
            validation.bytes
        );
    }
    if validation.sha256 != manifest.payload.sha256 {
        bail!("portable backup checksum mismatch");
    }
    if validation.records != manifest.payload.records {
        bail!(
            "portable backup record count mismatch: manifest {}, payload {}",
            manifest.payload.records,
            validation.records
        );
    }
    if validation.record_counts != manifest.record_counts {
        bail!("portable backup table counts do not match the manifest");
    }
    validate_references(&validation.ids, &validation.references)?;
    Ok(())
}

/// Restore a verified backup into a newly created database directory. Restore
/// always stages a sibling database and renames it into place only after all
/// records have loaded and their counts validate; the requested target remains
/// untouched on any failure.
pub async fn restore_backup(
    backup_path: &Path,
    target_db_path: &Path,
    dry_run: bool,
) -> Result<BackupSummary> {
    let manifest = read_manifest(backup_path)?;
    validate_manifest_schema(&manifest)?;
    let payload_path = backup_path.join(&manifest.payload.path);
    verify_payload(&payload_path, &manifest)?;
    restore_verified_payload(&manifest, &payload_path, target_db_path, dry_run).await
}

/// Restore a verified standalone JSONL export into a fresh staged database.
pub async fn import_jsonl(
    path: &Path,
    target_db_path: &Path,
    dry_run: bool,
) -> Result<BackupSummary> {
    let manifest = read_manifest_file(&jsonl_manifest_path(path))?;
    validate_manifest_schema(&manifest)?;
    if path.file_name().and_then(|name| name.to_str()) != Some(manifest.payload.path.as_str()) {
        bail!("JSONL manifest payload name does not match the import path");
    }
    verify_payload(path, &manifest)?;
    restore_verified_payload(&manifest, path, target_db_path, dry_run).await
}

async fn restore_verified_payload(
    manifest: &PortableBackupManifest,
    payload_path: &Path,
    target_db_path: &Path,
    dry_run: bool,
) -> Result<BackupSummary> {
    let verified = summary_from_manifest(payload_path, manifest, false);
    ensure_absent_target(target_db_path)?;
    if dry_run {
        return Ok(BackupSummary {
            path: target_db_path.to_path_buf(),
            dry_run: true,
            ..verified
        });
    }

    let staging = sibling_staging_path(target_db_path, "restore")?;
    let restore_result = async {
        let db = graphrag_db::init_staged(&staging)
            .await
            .with_context(|| format!("open fresh staged restore database {}", staging.display()))?;
        let repo = Repository::new(db);
        restore_records(&repo, payload_path).await?;
        let restored = count_repository_records(&repo).await?;
        if restored != verified.record_counts {
            bail!("restored table counts do not match the verified backup manifest");
        }
        drop(repo);
        // Dropping the client only starts the engine's asynchronous shutdown,
        // which still flushes memtables into the staging directory. Renaming
        // it before the engine has closed lets a same-process reopen of the
        // target run a second engine on the same files (the path-keyed lock
        // no longer matches), corrupting SSTs. A fixed 50 ms grace period was
        // not enough on loaded CI runners.
        graphrag_db::wait_for_persistent_release(&staging, STAGED_RELEASE_TIMEOUT)
            .await
            .with_context(|| {
                format!(
                    "wait for staged restore database {} to close",
                    staging.display()
                )
            })?;
        // The load skipped per-commit syncs; make it durable before the rename.
        graphrag_db::sync_staged_store(&staging)
            .with_context(|| format!("sync staged restore database {}", staging.display()))?;
        Ok::<_, anyhow::Error>(())
    }
    .await;

    match restore_result {
        Ok(()) => {
            fs::rename(&staging, target_db_path).with_context(|| {
                format!(
                    "activate staged restore from {} to {}",
                    staging.display(),
                    target_db_path.display()
                )
            })?;
            Ok(BackupSummary {
                path: target_db_path.to_path_buf(),
                dry_run: false,
                ..verified
            })
        }
        Err(error) => {
            // The requested target was never created. Leave only the staging
            // path when cleanup itself fails, making the recovery location
            // explicit instead of silently deleting diagnostic evidence.
            let _ = fs::remove_dir_all(&staging);
            Err(error)
        }
    }
}

async fn write_records(
    repo: &Repository,
    path: &Path,
    include_embeddings: bool,
) -> Result<graphrag_core::PortablePayload> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create portable payload {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let mut hasher = Sha256::new();
    let mut bytes = 0_u64;
    let mut records = 0_u64;

    for table in PORTABLE_TABLES {
        // Compatibility metadata describes vector generations. Restoring it
        // without the vectors would falsely advertise a usable corpus, so it
        // travels only with an explicitly identified vector export.
        if *table == "graphrag_metadata" && !include_embeddings {
            continue;
        }
        let mut offset = 0_usize;
        loop {
            let page = repo
                .portable_records_page(table, offset, EXPORT_PAGE_SIZE)
                .await?;
            if page.is_empty() {
                break;
            }
            offset = offset.saturating_add(page.len());
            for mut record in page {
                sanitize_portable_record(table, &mut record, include_embeddings);
                if *table == "source" {
                    strip_source_title_path(&mut record);
                }
                let line = serde_json::to_vec(&PortableRecord {
                    table: (*table).to_string(),
                    record,
                })?;
                writer.write_all(&line)?;
                writer.write_all(b"\n")?;
                hasher.update(&line);
                hasher.update(b"\n");
                bytes = bytes.saturating_add(u64::try_from(line.len() + 1)?);
                records = records.saturating_add(1);
            }
        }
    }
    writer.flush()?;
    Ok(graphrag_core::PortablePayload {
        path: RECORDS_FILE.to_string(),
        sha256: format!("{:x}", hasher.finalize()),
        bytes,
        records,
    })
}

/// Immutable capture outcomes and caller provenance are user content, like
/// note bodies. Walking them would change the identity of a committed request
/// and make its original response unrecoverable after restore. Authentication
/// credentials are never part of these database fields. Upload processing
/// snapshots are also preserved: their `embedding` member describes provider
/// configuration rather than a stored vector.
fn opaque_client_fields(
    table: &str,
    record: &serde_json::Value,
) -> &'static [(&'static str, &'static str)] {
    match table {
        "remote_capture_receipt" | "remote_mutation_receipt" => &[("", "payload"), ("", "result")],
        "processing_job" if record["remote_instance_id"].is_string() => &[
            ("", "remote_input"),
            ("", "remote_admission"),
            ("", "remote_result"),
        ],
        "source"
            if record["source_type"] == "markdown"
                && record["uri"]
                    .as_str()
                    .is_some_and(|uri| uri.starts_with("mcp://upload/")) =>
        {
            &[
                ("/metadata/remote_upload", "source"),
                ("/metadata/remote_upload", "processing_options"),
                ("/metadata/remote_upload_pending", "source"),
                ("/metadata/remote_upload_pending", "processing_options"),
                ("/metadata/entity_enrichment_v1", "plan"),
                ("/metadata/entity_enrichment_v1/prior_origin", "source"),
                (
                    "/metadata/entity_enrichment_v1/prior_origin",
                    "processing_options",
                ),
                ("/metadata/entity_enrichment_v1/current_origin", "source"),
                (
                    "/metadata/entity_enrichment_v1/current_origin",
                    "processing_options",
                ),
            ]
        }
        "source"
            if record["source_type"] == "manual"
                && record["uri"]
                    .as_str()
                    .is_some_and(|uri| uri.starts_with("mcp://capture/")) =>
        {
            &[("/metadata/remote_capture", "source")]
        }
        _ => &[],
    }
}

fn take_opaque_client_fields(
    table: &str,
    record: &mut serde_json::Value,
) -> Vec<(&'static str, &'static str, serde_json::Value)> {
    opaque_client_fields(table, record)
        .iter()
        .filter_map(|&(parent, key)| {
            record
                .pointer_mut(parent)?
                .as_object_mut()?
                .remove(key)
                .map(|value| (parent, key, value))
        })
        .collect()
}

fn sanitize_portable_record(table: &str, record: &mut serde_json::Value, include_embeddings: bool) {
    // Entity extraction persists an empty array when no vector was computed.
    // Match Entity's portable serialization: absence is not a dimension-zero
    // vector. Normalize only this owned field; caller metadata stays intact.
    if table == "entity"
        && record
            .get("embedding")
            .and_then(serde_json::Value::as_array)
            .is_some_and(Vec::is_empty)
    {
        record.as_object_mut().unwrap().remove("embedding");
    }
    // Private enrichment checkpoints contain optional extracted entity vectors.
    // Empty extraction vectors are absence, just like top-level entity records.
    if table == "source" {
        if let Some(items) = record
            .pointer_mut("/metadata/entity_enrichment_v1/items")
            .and_then(serde_json::Value::as_array_mut)
        {
            for item in items {
                if let Some(entities) = item
                    .get_mut("entities")
                    .and_then(serde_json::Value::as_array_mut)
                {
                    for entity in entities {
                        if entity
                            .get("embedding")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(Vec::is_empty)
                        {
                            entity.as_object_mut().unwrap().remove("embedding");
                        }
                    }
                }
            }
        }
    }
    let opaque = take_opaque_client_fields(table, record);
    sanitize_record(record, include_embeddings);
    for (parent, key, value) in opaque {
        // These known parent fields are retained by the generic sanitizer.
        if let Some(object) = record
            .pointer_mut(parent)
            .and_then(serde_json::Value::as_object_mut)
        {
            object.insert(key.into(), value);
        }
    }
}

fn sanitize_record(value: &mut serde_json::Value, include_embeddings: bool) {
    match value {
        serde_json::Value::Array(values) => {
            for value in values {
                sanitize_record(value, include_embeddings);
            }
        }
        serde_json::Value::Object(values) => {
            values.retain(|key, value| {
                let lower = key.to_ascii_lowercase();
                if (!include_embeddings
                    && matches!(key.as_str(), "embedding" | "summary_embedding"))
                    // Staging vectors are transient implementation state and
                    // must never leak into a portable archive, even when a
                    // caller elects to include a labelled active vector set.
                    || matches!(key.as_str(), "reindex_embedding" | "reindex_summary_embedding")
                    || matches!(lower.as_str(), "secret" | "api_key" | "token" | "password")
                {
                    return false;
                }
                if matches!(key.as_str(), "uri" | "normalized_uri" | "source_uri")
                    && value.as_str().is_some_and(is_local_absolute_path)
                {
                    return false;
                }
                sanitize_record(value, include_embeddings);
                true
            });
        }
        _ => {}
    }
}

fn is_local_absolute_path(value: &str) -> bool {
    value.starts_with("file://")
        || Path::new(value).is_absolute()
        || (value.len() >= 3
            && value.as_bytes()[1] == b':'
            && matches!(value.as_bytes()[2], b'/' | b'\\'))
}

fn strip_source_title_path(record: &mut serde_json::Value) {
    // Uploaded titles are caller-supplied text, even when they resemble a
    // filesystem path. Only locally derived source titles need path removal.
    if record["source_type"] == "markdown"
        && record["uri"]
            .as_str()
            .is_some_and(|uri| uri.starts_with("mcp://upload/"))
    {
        return;
    }
    let Some(object) = record.as_object_mut() else {
        return;
    };
    if object
        .get("title")
        .and_then(serde_json::Value::as_str)
        .is_some_and(is_local_absolute_path)
    {
        object.remove("title");
    }
}

fn read_manifest(path: &Path) -> Result<PortableBackupManifest> {
    read_manifest_file(&path.join(MANIFEST_FILE))
}

fn read_manifest_file(manifest_path: &Path) -> Result<PortableBackupManifest> {
    let reader = File::open(manifest_path)
        .with_context(|| format!("open portable backup manifest {}", manifest_path.display()))?;
    serde_json::from_reader(reader)
        .with_context(|| format!("parse portable backup manifest {}", manifest_path.display()))
}

fn write_manifest(path: &Path, manifest: &PortableBackupManifest) -> Result<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(BufWriter::new(file), manifest)?;
    Ok(())
}

fn validate_manifest_schema(manifest: &PortableBackupManifest) -> Result<()> {
    manifest.validate_format().map_err(anyhow::Error::msg)?;
    if manifest.schema_version > migrations::latest_version() {
        bail!(
            "portable backup requires application schema {}, but this binary supports {}",
            manifest.schema_version,
            migrations::latest_version()
        );
    }
    Ok(())
}

#[derive(Default)]
struct RecordInspection {
    bytes: u64,
    sha256: String,
    records: u64,
    record_counts: BTreeMap<String, u64>,
    ids: BTreeSet<String>,
    references: Vec<(String, String)>,
}

fn inspect_records(path: &Path, manifest: &PortableBackupManifest) -> Result<RecordInspection> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut inspection = RecordInspection::default();
    let mut hasher = Sha256::new();
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        if read == 0 {
            break;
        }
        hasher.update(&line);
        inspection.bytes = inspection.bytes.saturating_add(u64::try_from(read)?);
        let payload = line.strip_suffix(b"\n").unwrap_or(&line);
        if payload.is_empty() {
            bail!("portable payload contains an empty JSONL record");
        }
        let record: PortableRecord =
            serde_json::from_slice(payload).context("portable payload contains invalid JSONL")?;
        if !PORTABLE_TABLES.contains(&record.table.as_str()) {
            bail!(
                "portable payload contains unsupported table {}",
                record.table
            );
        }
        validate_record_embeddings(&record.table, &record.record, manifest)?;
        let id = canonical_record_id(record.record.get("id"))
            .context("portable payload record is missing a usable id")?;
        if !id.starts_with(&format!("{}:", record.table)) {
            bail!(
                "portable payload record {id} is not in table {}",
                record.table
            );
        }
        if !inspection.ids.insert(id.clone()) {
            bail!("portable payload contains duplicate logical record id {id}");
        }
        inspection
            .references
            .extend(record_references(&record.table, &record.record)?);
        *inspection.record_counts.entry(record.table).or_default() += 1;
        inspection.records = inspection.records.saturating_add(1);
    }
    inspection.sha256 = format!("{:x}", hasher.finalize());
    Ok(inspection)
}

fn validate_record_embeddings(
    table: &str,
    record: &serde_json::Value,
    manifest: &PortableBackupManifest,
) -> Result<()> {
    fn visit(value: &serde_json::Value, dimension: Option<usize>) -> Result<()> {
        match value {
            serde_json::Value::Array(values) => {
                for value in values {
                    visit(value, dimension)?;
                }
            }
            serde_json::Value::Object(values) => {
                for (key, value) in values {
                    if matches!(key.as_str(), "embedding" | "summary_embedding") {
                        let expected = dimension.context(
                            "portable payload contains embeddings without a manifest identity",
                        )?;
                        let vector = value.as_array().context("embedding is not an array")?;
                        if vector.len() != expected {
                            bail!(
                                "portable payload embedding dimension {} does not match manifest {}",
                                vector.len(),
                                expected
                            );
                        }
                    } else {
                        visit(value, dimension)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
    // A caller metadata key named `embedding` is opaque text, not a stored
    // vector. Apply vector validation only to application-owned fields.
    let mut owned_fields = record.clone();
    take_opaque_client_fields(table, &mut owned_fields);
    visit(
        &owned_fields,
        manifest
            .embedding_identity
            .as_ref()
            .map(|identity| identity.dimension),
    )
}

fn canonical_record_id(value: Option<&serde_json::Value>) -> Option<String> {
    let value = value?;
    if let Some(value) = value.as_str() {
        return Some(value.to_string());
    }
    let object = value.as_object()?;
    let table = object.get("tb").or_else(|| object.get("table"))?.as_str()?;
    let key = object.get("id").or_else(|| object.get("key"))?;
    let key = key
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| key.to_string());
    Some(format!("{table}:{key}"))
}

fn record_references(table: &str, record: &serde_json::Value) -> Result<Vec<(String, String)>> {
    let expected: &[(&str, Option<&str>)] = match table {
        "note" => &[("source_id", Some("source"))],
        "message" => &[("conversation_id", Some("conversation"))],
        "supports" | "contradicts" | "derived_from" | "related_to" => &[
            ("in", Some("note")),
            ("out", Some("note")),
            ("proposal_id", Some("proposed_edge")),
        ],
        "proposed_edge" => &[
            ("in", Some("note")),
            ("out", Some("note")),
            ("resulting_edge_id", None),
        ],
        "mentions" => &[("in", Some("note")), ("out", Some("entity"))],
        "note_from_conversation" => &[("in", Some("note")), ("out", Some("conversation"))],
        "note_from_message" => &[("in", Some("note")), ("out", Some("message"))],
        "remote_capture_receipt" => &[("note_id", Some("note")), ("source_id", Some("source"))],
        "remote_mutation_receipt" => &[("target", None)],
        "processing_job" => &[("remote_source_id", Some("source"))],
        _ => &[],
    };
    let object = record
        .as_object()
        .context("portable record must be a JSON object")?;
    let historical_proposal = table == "proposed_edge"
        && matches!(
            object.get("status").and_then(serde_json::Value::as_str),
            Some("rejected" | "superseded")
        );
    let mut references = Vec::new();
    if table == "processing_job" {
        if object.get("job_type").and_then(serde_json::Value::as_str) != Some("remote_upload")
            || object
                .get("remote_instance_id")
                .and_then(serde_json::Value::as_str)
                .is_none()
        {
            bail!("portable processing_job must be a remote-owned upload job");
        }
        let items = object
            .get("item_ids")
            .and_then(serde_json::Value::as_array)
            .context("portable uploaded job item_ids must be an array")?;
        for value in items
            .iter()
            .chain(object.get("checkpoint").filter(|value| !value.is_null()))
        {
            let id = value
                .as_str()
                .context("portable uploaded job items/checkpoint must be canonical note IDs")?;
            graphrag_db::parse_portable_record_id(id, Some("note")).context(
                "portable uploaded job has a malformed or wrong-table historical note ID",
            )?;
        }
    }
    for (field, expected_table) in expected {
        let Some(value) = object.get(*field) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        let id = canonical_record_id(Some(value))
            .with_context(|| format!("portable {table} record has invalid reference in {field}"))?;
        if expected_table
            .is_some_and(|expected_table| !id.starts_with(&format!("{expected_table}:")))
        {
            bail!(
                "portable {table}.{field} must reference a {} record",
                expected_table.expect("checked above")
            );
        }
        if (historical_proposal && matches!(*field, "in" | "out"))
            || table == "remote_capture_receipt"
            || table == "remote_mutation_receipt"
            || table == "processing_job"
        {
            // Terminal proposals and successful capture receipts retain IDs
            // after source/note cleanup. Validate their shape without requiring
            // retired records to exist or recreating them during restore.
            // Resulting edges and every active proposal remain strict.
            graphrag_db::parse_portable_record_id(&id, *expected_table).with_context(|| {
                format!("portable {table} record has invalid reference in {field}")
            })?;
            continue;
        }
        references.push((format!("{table}.{field}"), id));
    }
    Ok(references)
}

fn validate_references(ids: &BTreeSet<String>, references: &[(String, String)]) -> Result<()> {
    for (field, id) in references {
        if !ids.contains(id) {
            bail!("portable backup has dangling reference {field} -> {id}");
        }
    }
    Ok(())
}

async fn restore_records(repo: &Repository, backup_path: &Path) -> Result<()> {
    // Schema23 derives a missing durable remote-job family marker from its
    // immutable mutation receipt. Restore receipts before processing jobs so a
    // legacy archive can make that determination without retaining records.
    for processing_jobs in [false, true] {
        let file = File::open(backup_path)?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let line = line?;
            let record: PortableRecord = serde_json::from_str(&line)?;
            if (record.table == "processing_job") != processing_jobs {
                continue;
            }
            repo.restore_portable_record(&record.table, record.record)
                .await?;
        }
    }
    Ok(())
}

fn jsonl_manifest_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.manifest.json", path.display()))
}

async fn count_repository_records(repo: &Repository) -> Result<BTreeMap<String, u64>> {
    let mut counts = BTreeMap::new();
    for table in PORTABLE_TABLES {
        let mut offset = 0;
        loop {
            let page = repo
                .portable_records_page(table, offset, EXPORT_PAGE_SIZE)
                .await?;
            if page.is_empty() {
                break;
            }
            offset += page.len();
        }
        if offset != 0 {
            counts.insert((*table).to_string(), u64::try_from(offset)?);
        }
    }
    Ok(counts)
}

fn count_records(path: &Path) -> Result<BTreeMap<String, u64>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut counts = BTreeMap::new();
    for line in reader.lines() {
        let record: PortableRecord = serde_json::from_str(&line?)?;
        *counts.entry(record.table).or_default() += 1;
    }
    Ok(counts)
}

fn ensure_absent_target(path: &Path) -> Result<()> {
    if path.exists() {
        bail!(
            "refusing to restore over existing target {}; choose a fresh, nonexistent --db-path",
            path.display()
        );
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        bail!("restore target parent {} does not exist", parent.display());
    }
    Ok(())
}

fn sibling_staging_path(path: &Path, operation: &str) -> Result<PathBuf> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("backup path must have a UTF-8 file name")?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the Unix epoch")?
        .as_nanos();
    Ok(parent.join(format!(".{name}.{operation}-{nonce}")))
}

fn summary_from_manifest(
    path: &Path,
    manifest: &PortableBackupManifest,
    dry_run: bool,
) -> BackupSummary {
    BackupSummary {
        path: path.to_path_buf(),
        schema_version: manifest.schema_version,
        records: manifest.payload.records,
        record_counts: manifest.record_counts.clone(),
        includes_embeddings: manifest.includes_embeddings,
        dry_run,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphrag_core::{
        record_id_to_string, ChatConversation, ChatMessage, EdgeType, Entity, EntityType, Note,
        ProposedEdgeStatus, Source, SourceType,
    };
    use graphrag_db::{init_memory, repository::EdgeProposalDraft};
    use tempfile::tempdir;

    async fn populated_repo() -> Repository {
        let repo = Repository::new(init_memory().await.unwrap());
        let source = repo
            .create_source(Source::manual().with_title("portable fixture"))
            .await
            .unwrap();
        let first = repo
            .create_note(Note::new("portable first note").with_source(source.id.unwrap()))
            .await
            .unwrap();
        let second = repo
            .create_note(Note::new("portable second note"))
            .await
            .unwrap();
        let mut entity = Entity::new("Portable Entity", EntityType::Concept);
        entity.metadata = serde_json::json!({});
        let entity = repo.upsert_entity(entity).await.unwrap();
        repo.link_note_to_entity(first.id.as_ref().unwrap(), entity.id.as_ref().unwrap())
            .await
            .unwrap();
        repo.create_edge(
            first.id.as_ref().unwrap(),
            second.id.as_ref().unwrap(),
            EdgeType::Supports,
            Some(0.9),
        )
        .await
        .unwrap();
        repo
    }

    #[tokio::test]
    async fn portable_backup_round_trip_is_streamed_verified_and_restorable() {
        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("backup");
        let repo = populated_repo().await;
        let created = create_backup(&repo, &backup_path, false).await.unwrap();
        assert_eq!(created.records, 6);
        assert!(!created.includes_embeddings);
        let payload = fs::read_to_string(backup_path.join(RECORDS_FILE)).unwrap();
        assert!(!payload.contains("\"embedding\""));
        assert_eq!(verify_backup(&backup_path).unwrap(), created);

        let restored = Repository::new(init_memory().await.unwrap());
        restore_records(&restored, &backup_path.join(RECORDS_FILE))
            .await
            .unwrap();
        assert_eq!(
            count_repository_records(&restored).await.unwrap(),
            created.record_counts
        );
        assert_eq!(
            restored
                .fulltext_search("portable", 10)
                .await
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn typed_relation_evidence_survives_archives_replay_and_undo() {
        use graphrag_agents::{
            DeterministicEmbedder, FixtureEntityExtractor, LibrarianRuntimeConfig, SearchAgent,
        };
        use graphrag_application::*;
        use std::sync::Arc;
        fn app(repo: &Repository) -> EmbeddedApplication {
            let embedder = Arc::new(DeterministicEmbedder::default());
            EmbeddedApplication::new(
                repo.clone(),
                SearchAgent::new(repo.clone(), embedder.clone()),
                embedder,
                Arc::new(FixtureEntityExtractor::default()),
                LibrarianRuntimeConfig::default(),
            )
        }
        async fn typed_request(
            repo: &Repository,
            request_id: &str,
            endpoints: [&str; 2],
            relationship: EndpointRelationship,
            evidence_mode: EvidenceMode,
            direction: RelationDirection,
        ) -> RemoteEndpointProposalRequest {
            let from = repo.inspect_record(endpoints[0], 0).await.unwrap();
            let to = repo.inspect_record(endpoints[1], 0).await.unwrap();
            RemoteEndpointProposalRequest {
                request_id: request_id.into(),
                from: EndpointProposalEvidence {
                    id: from.id,
                    revision: from.revision,
                    quote: from.content,
                },
                to: EndpointProposalEvidence {
                    id: to.id,
                    revision: to.revision,
                    quote: to.content,
                },
                relationship,
                rationale: "Fictional typed review".into(),
                assessment: Some(EvidenceAssessmentRequest {
                    evidence_mode,
                    direction,
                    lineage: DeclaredLineage::Unknown,
                    from_support: vec![],
                    to_support: vec![],
                    link: None,
                    candidate: None,
                    proposer: None,
                    alternative_explanation: Some("Fictional alternative".into()),
                    scope: Some("Fictional scope".into()),
                }),
                confirmed: true,
            }
        }
        fn decision(card: ProposalCard, id: &str, action: ProposalAction) -> RemoteDecisionRequest {
            RemoteDecisionRequest {
                request_id: id.into(),
                id: card.id,
                revision: card.revision,
                action,
                reason: None,
                confirmed: true,
            }
        }
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let caller = CallerIdentity {
            instance_id: "typed-backup".into(),
        };
        let mut ids = Vec::new();
        for body in [
            "Fictional claim: the canary gates release.",
            "Fictional evidence: canary 7 passed.",
            "Fictional hunch about cache churn.",
        ] {
            let note = repo.create_note(Note::new(body)).await.unwrap();
            ids.push(record_id_to_string(note.id.as_ref().unwrap()));
        }
        let application = app(&repo);
        let supports = typed_request(
            &repo,
            "typed-supports",
            [&ids[0], &ids[1]],
            EndpointRelationship::Supports,
            EvidenceMode::ExplicitStatement,
            RelationDirection::FromTo,
        )
        .await;
        let accepted = application
            .propose_endpoint_remote(caller.clone(), supports.clone())
            .await
            .unwrap();
        let card = application.proposal(&accepted.outcome.id).await.unwrap();
        application
            .decide_remote(
                caller.clone(),
                decision(card, "typed-accept", ProposalAction::Accept),
            )
            .await
            .unwrap();
        let speculative = typed_request(
            &repo,
            "typed-hypothesis",
            [&ids[1], &ids[2]],
            EndpointRelationship::RelatedTo,
            EvidenceMode::Hypothesis,
            RelationDirection::Symmetric,
        )
        .await;
        let pending = application
            .propose_endpoint_remote(caller.clone(), speculative)
            .await
            .unwrap();
        let tables = [
            "proposed_edge",
            "supports",
            "related_to",
            "remote_mutation_receipt",
        ];
        let mut before = Vec::new();
        for table in tables {
            before.push(repo.portable_records_page(table, 0, 100).await.unwrap());
        }
        assert_eq!(before[0].len(), 2);
        assert!(before[1][0]["evidence_assessment"].is_object());
        assert!(before[2].is_empty());
        for (name, jsonl) in [("typed-archive", false), ("typed-jsonl", true)] {
            let archive = temp.path().join(name);
            let target = temp.path().join(format!("restored-{name}"));
            if jsonl {
                export_jsonl(&repo, &archive).await.unwrap();
                verify_jsonl(&archive).unwrap();
                import_jsonl(&archive, &target, false).await.unwrap();
            } else {
                create_backup(&repo, &archive, false).await.unwrap();
                verify_backup(&archive).unwrap();
                restore_backup(&archive, &target, false).await.unwrap();
            }
            let restored = Repository::new(init_persistent(&target).await.unwrap());
            for (table, rows) in tables.iter().zip(&before) {
                assert_eq!(
                    &restored.portable_records_page(table, 0, 100).await.unwrap(),
                    rows,
                    "{table} changed in {name}"
                );
            }
            let restored_app = app(&restored);
            let replay = restored_app
                .propose_endpoint_remote(caller.clone(), supports.clone())
                .await
                .unwrap();
            assert!(replay.replayed);
            assert_eq!(replay.outcome, accepted.outcome);
            let card = restored_app.proposal(&pending.outcome.id).await.unwrap();
            assert!(!card.accept_allowed);
            assert_eq!(card.evidence.evidence_mode, Some(EvidenceMode::Hypothesis));
            let card = restored_app.proposal(&accepted.outcome.id).await.unwrap();
            assert_eq!(card.evidence.status, EvidenceStatus::Assessed);
            restored_app
                .decide_remote(
                    caller.clone(),
                    decision(card, "typed-undo", ProposalAction::Undo),
                )
                .await
                .unwrap();
            assert!(restored
                .portable_records_page("supports", 0, 10)
                .await
                .unwrap()
                .is_empty());
        }
        // A tampered archive cannot place speculative evidence in the graph.
        let original = before[1][0].clone();
        let mut tampered = original.clone();
        tampered["evidence_assessment"]["evidence_mode"] = "analogy".into();
        for (record, accepted) in [(original, true), (tampered, false)] {
            let fresh = Repository::new(init_memory().await.unwrap());
            assert_eq!(
                fresh
                    .restore_portable_record("supports", record)
                    .await
                    .is_ok(),
                accepted
            );
        }
    }

    #[tokio::test]
    async fn uploaded_path_like_titles_survive_archives_without_changing_refresh_identity() {
        use graphrag_agents::{
            DeterministicEmbedder, FixtureEntityExtractor, LibrarianRuntimeConfig, SearchAgent,
        };
        use graphrag_application::{
            ActionCancellation, CallerIdentity, EmbeddedApplication, RemoteApplicationOperations,
            UploadSourceRequest,
        };
        use std::sync::Arc;

        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let application = |repo: &Repository| {
            let embedder = Arc::new(DeterministicEmbedder::default());
            EmbeddedApplication::new(
                repo.clone(),
                SearchAgent::new(repo.clone(), embedder.clone()),
                embedder,
                Arc::new(FixtureEntityExtractor::default()),
                LibrarianRuntimeConfig {
                    min_chunk_size: 1,
                    skip_entity_extraction: true,
                    ..Default::default()
                },
            )
        };
        let caller = CallerIdentity {
            instance_id: "uploaded-title-backup".into(),
        };
        let request = |id: &str| UploadSourceRequest {
            request_id: id.into(),
            document_key: "title-document".into(),
            content: "# Supplied document\r\n\r\nSynthetic portable notes.\r\n".into(),
            title: Some("/Projects/supplied-topic".into()),
            provenance: None,
            extract_entities: false,
            preserve_unchanged: false,
            create_only: false,
            expected_source_revision: None,
            policy_migration: None,
        };
        let app = application(&repo);
        let admission = app
            .upload_source(caller.clone(), request("original"))
            .await
            .unwrap();
        let execution = app
            .claim_remote_job("original-epoch", "original-worker")
            .await
            .unwrap()
            .unwrap();
        app.execute_remote_job(execution, ActionCancellation::new())
            .await
            .unwrap();
        let original = app.get_uploaded_source(&admission.source_id).await.unwrap();
        let original_job = app
            .get_remote_job(caller.clone(), &admission.job_id)
            .await
            .unwrap();
        let host_source =
            Source::from_file("/private/server/host-notes.md", SourceType::Markdown).unwrap();
        let host = repo.create_source(host_source).await.unwrap();

        for (name, include_embeddings, jsonl) in [
            ("vectorless", false, false),
            ("vectors", true, false),
            ("jsonl", false, true),
        ] {
            let archive = temp.path().join(name);
            let target = temp.path().join(format!("restored-{name}"));
            if jsonl {
                export_jsonl(&repo, &archive).await.unwrap();
                verify_jsonl(&archive).unwrap();
                import_jsonl(&archive, &target, false).await.unwrap();
            } else {
                create_backup(&repo, &archive, include_embeddings)
                    .await
                    .unwrap();
                verify_backup(&archive).unwrap();
                restore_backup(&archive, &target, false).await.unwrap();
            }
            let restored_repo = Repository::new(init_persistent(&target).await.unwrap());
            let restored_app = application(&restored_repo);
            let restored = restored_app
                .get_uploaded_source(&admission.source_id)
                .await
                .unwrap();
            assert_eq!(
                restored, original,
                "uploaded title/revision changed in {name}"
            );
            assert!(restored_repo
                .get_source(&record_id_to_string(host.id.as_ref().unwrap()))
                .await
                .unwrap()
                .unwrap()
                .title
                .is_none());
            let replay = restored_app
                .upload_source(caller.clone(), request("original"))
                .await
                .unwrap();
            assert!(replay.replayed);
            assert_eq!(replay.job_id, admission.job_id);
            let refresh = restored_app
                .upload_source(caller.clone(), request("refresh"))
                .await
                .unwrap();
            let execution = restored_app
                .claim_remote_job("restored-epoch", "restored-worker")
                .await
                .unwrap()
                .unwrap();
            restored_app
                .execute_remote_job(execution, ActionCancellation::new())
                .await
                .unwrap();
            let refreshed = restored_app
                .get_remote_job(caller.clone(), &refresh.job_id)
                .await
                .unwrap();
            assert_eq!(refreshed.generation, Some(original.generation));
            let result = refreshed.result.unwrap();
            assert_eq!(result["action"], "unchanged");
            assert_eq!(
                result["note_ids"],
                original_job.result.as_ref().unwrap()["note_ids"]
            );
        }
    }

    #[tokio::test]
    async fn uploaded_job_backup_preserves_replay_input_and_private_client_provenance() {
        use graphrag_db::{ProcessingJobStatus, RemoteJobLease, RemoteUploadInput};
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let input = RemoteUploadInput {
            authenticated_instance_id: "hermes-backup".into(),
            request_id: "upload-backup".into(),
            payload_fingerprint: "d".repeat(64),
            document_key: "logical-document".into(),
            markdown: "# Synthetic uploaded source\n\nportableuploadlexeme".into(),
            title: Some("Uploaded backup".into()),
            source_provenance: serde_json::json!({"uri":"file:///client-only/daily.md","metadata":{"token":"client vocabulary","embedding":"user label"}}),
            extract_entities: false,
            preserve_unchanged: false,
            create_only: false,
            expected_source_revision: None,
            policy_migration: None,
            enrichment: None,
            processing_options: serde_json::json!({"provider":"fixture","chunk_size":200}),
        };
        let admitted = repo.admit_remote_upload(input.clone()).await.unwrap();
        let id = admitted.result["job_id"].as_str().unwrap();
        let claimed = repo
            .claim_remote_upload_job(&input.authenticated_instance_id, id, "old-epoch", "worker")
            .await
            .unwrap();
        let lease = RemoteJobLease {
            job_id: claimed.job.id.clone().unwrap(),
            instance_id: input.authenticated_instance_id.clone(),
            service_epoch: "old-epoch".into(),
            worker_token: "worker".into(),
        };
        let source = repo.begin_remote_upload_generation(&lease).await.unwrap();
        repo.stage_remote_upload_notes(&lease, vec![Note::new(input.markdown.clone())])
            .await
            .unwrap();
        repo.reconcile_remote_upload(&lease, &[]).await.unwrap();
        let original = repo.finish_remote_upload_job(&lease, ProcessingJobStatus::Completed, None, Some(serde_json::json!({"source_id":record_id_to_string(source.id.as_ref().unwrap())}))).await.unwrap();
        // A second version prunes the original generated note; the first
        // completed job's immutable item IDs remain historical audit data.
        let mut next_input = input.clone();
        next_input.request_id = "upload-backup-new".into();
        next_input.payload_fingerprint = "e".repeat(64);
        next_input.markdown = "# Refreshed uploaded source\n\nnewportableuploadlexeme".into();
        let next = repo.admit_remote_upload(next_input.clone()).await.unwrap();
        let next_claim = repo
            .claim_remote_upload_job(
                &input.authenticated_instance_id,
                next.result["job_id"].as_str().unwrap(),
                "new-epoch",
                "new-worker",
            )
            .await
            .unwrap();
        let next_lease = RemoteJobLease {
            job_id: next_claim.job.id.unwrap(),
            instance_id: input.authenticated_instance_id.clone(),
            service_epoch: "new-epoch".into(),
            worker_token: "new-worker".into(),
        };
        repo.begin_remote_upload_generation(&next_lease)
            .await
            .unwrap();
        repo.stage_remote_upload_notes(&next_lease, vec![Note::new(next_input.markdown.clone())])
            .await
            .unwrap();
        repo.reconcile_remote_upload(&next_lease, &[])
            .await
            .unwrap();
        repo.finish_remote_upload_job(
            &next_lease,
            ProcessingJobStatus::Completed,
            None,
            Some(serde_json::json!({"refreshed":true})),
        )
        .await
        .unwrap();
        for old_id in &original.job.item_ids {
            assert!(repo.get_note(old_id).await.unwrap().is_none());
        }
        let mut host = Source::manual();
        host.uri = Some("file:///private/server/hidden.md".into());
        host.normalized_uri = host.uri.clone();
        host.metadata = serde_json::json!({"token":"real-host-secret"});
        repo.create_source(host).await.unwrap();
        let archive = temp.path().join("remote-jobs");
        let summary = create_backup(&repo, &archive, false).await.unwrap();
        assert_eq!(verify_backup(&archive).unwrap(), summary);
        let payload = fs::read_to_string(archive.join(RECORDS_FILE)).unwrap();
        assert!(payload.contains("file:///client-only/daily.md"));
        assert!(payload.contains("client vocabulary"));
        assert!(!payload.contains("/private/server"));
        assert!(!payload.contains("real-host-secret"));
        assert!(!payload.contains("token_sha256"));
        let target = temp.path().join("restored-jobs");
        restore_backup(&archive, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        let replay = restored
            .find_remote_upload_admission(
                &input.authenticated_instance_id,
                &input.request_id,
                &input.payload_fingerprint,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(replay.replayed);
        assert_eq!(replay.result, admitted.result);
        let job = restored
            .get_remote_upload_job(&input.authenticated_instance_id, id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job.input, input);
        assert_eq!(job.result, original.result);
        assert!(job.service_epoch.is_none());
        assert!(job.worker_token.is_none());
        for (case, wrong) in ["source:wrong-table", "note:⟨broken", "note:u'invalid-uuid'"]
            .into_iter()
            .enumerate()
        {
            for field in ["item_ids", "checkpoint"] {
                let invalid_archive = temp.path().join(format!("invalid-upload-{case}-{field}"));
                fs::create_dir(&invalid_archive).unwrap();
                let mut records = payload
                    .lines()
                    .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
                    .collect::<Vec<_>>();
                let record = &mut records
                    .iter_mut()
                    .find(|record| record.table == "processing_job")
                    .unwrap()
                    .record;
                record[field] = if field == "item_ids" {
                    serde_json::json!([wrong])
                } else {
                    serde_json::json!(wrong)
                };
                let invalid_payload = records
                    .iter()
                    .map(|record| format!("{}\n", serde_json::to_string(record).unwrap()))
                    .collect::<String>();
                fs::write(invalid_archive.join(RECORDS_FILE), &invalid_payload).unwrap();
                let mut manifest = read_manifest(&archive).unwrap();
                manifest.payload.bytes = invalid_payload.len() as u64;
                manifest.payload.sha256 =
                    format!("{:x}", Sha256::digest(invalid_payload.as_bytes()));
                write_manifest(&invalid_archive.join(MANIFEST_FILE), &manifest).unwrap();
                assert!(
                    verify_backup(&invalid_archive).is_err(),
                    "verify accepted malformed upload {field}"
                );
                let invalid_target = temp.path().join(format!("invalid-restore-{case}-{field}"));
                assert!(restore_backup(&invalid_archive, &invalid_target, false)
                    .await
                    .is_err());
                assert!(!invalid_target.exists());
            }
        }
        let restored_source = restored
            .get_source(&record_id_to_string(source.id.as_ref().unwrap()))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            restored_source.metadata["remote_upload"]["source"],
            input.source_provenance
        );
    }

    #[tokio::test]
    async fn uploaded_processing_snapshots_survive_vector_and_vectorless_exports() {
        use graphrag_agents::{
            DeterministicEmbedder, FixtureEntityExtractor, LibrarianRuntimeConfig, SearchAgent,
        };
        use graphrag_application::{
            ActionCancellation, CallerIdentity, EmbeddedApplication, RemoteApplicationOperations,
            UploadSourceRequest,
        };
        use graphrag_db::RemoteJobLease;
        use std::sync::Arc;

        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let embedder = Arc::new(DeterministicEmbedder::default());
        let extractor = Arc::new(FixtureEntityExtractor::default());
        let caller = CallerIdentity {
            instance_id: "snapshot-backup".into(),
        };
        let application = |target_chunk_size| {
            EmbeddedApplication::new(
                repo.clone(),
                SearchAgent::new(repo.clone(), embedder.clone()),
                embedder.clone(),
                extractor.clone(),
                LibrarianRuntimeConfig {
                    target_chunk_size,
                    skip_entity_extraction: true,
                    ..Default::default()
                },
            )
        };
        let request = |request_id: &str, content: &str| UploadSourceRequest {
            request_id: request_id.into(),
            document_key: "snapshot-document".into(),
            content: content.into(),
            title: Some("Processing snapshots".into()),
            provenance: None,
            extract_entities: false,
            preserve_unchanged: false,
            create_only: false,
            expected_source_revision: None,
            policy_migration: None,
        };
        let active_app = application(500);
        let admission = active_app
            .upload_source(
                caller.clone(),
                request(
                    "active",
                    "# Active generation\n\nOriginal source with actual vectors.",
                ),
            )
            .await
            .unwrap();
        let execution = active_app
            .claim_remote_job("active-epoch", "active-worker")
            .await
            .unwrap()
            .unwrap();
        active_app
            .execute_remote_job(execution, ActionCancellation::new())
            .await
            .unwrap();
        let active_source = repo
            .get_source(&admission.source_id)
            .await
            .unwrap()
            .unwrap();
        let active_options = active_source.metadata["remote_upload"]["processing_options"].clone();
        assert!(active_options["embedding"].is_object());

        let pending_app = application(300);
        let pending = pending_app
            .upload_source(
                caller.clone(),
                request(
                    "pending",
                    "# Pending generation\n\nChanged source with different chunk configuration.",
                ),
            )
            .await
            .unwrap();
        let claimed = repo
            .claim_remote_upload_job(
                &caller.instance_id,
                &pending.job_id,
                "pending-epoch",
                "pending-worker",
            )
            .await
            .unwrap();
        let lease = RemoteJobLease {
            job_id: claimed.job.id.unwrap(),
            instance_id: caller.instance_id.clone(),
            service_epoch: "pending-epoch".into(),
            worker_token: "pending-worker".into(),
        };
        let source = repo.begin_remote_upload_generation(&lease).await.unwrap();
        let pending_options =
            source.metadata["remote_upload_pending"]["processing_options"].clone();
        assert!(pending_options["embedding"].is_object());
        assert_ne!(active_options, pending_options);

        for include_embeddings in [false, true] {
            let archive = temp.path().join(format!("snapshots-{include_embeddings}"));
            let summary = create_backup(&repo, &archive, include_embeddings)
                .await
                .unwrap();
            assert_eq!(verify_backup(&archive).unwrap(), summary);
            let target = temp
                .path()
                .join(format!("restored-snapshots-{include_embeddings}"));
            restore_backup(&archive, &target, false).await.unwrap();
            let restored = Repository::new(init_persistent(&target).await.unwrap());
            let restored_source = restored
                .get_source(&admission.source_id)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                restored_source.metadata["remote_upload"]["processing_options"],
                active_options
            );
            assert_eq!(
                restored_source.metadata["remote_upload_pending"]["processing_options"],
                pending_options
            );
            let restored_job = restored
                .get_remote_upload_job(&caller.instance_id, &pending.job_id)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(restored_job.input.processing_options, pending_options);
            let records = fs::read_to_string(archive.join(RECORDS_FILE))
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
                .collect::<Vec<_>>();
            let notes: Vec<_> = records
                .iter()
                .filter(|record| record.table == "note")
                .collect();
            assert!(!notes.is_empty());
            for note in notes {
                assert_eq!(note.record.get("embedding").is_some(), include_embeddings);
            }
        }
        let path = temp.path().join("snapshots.jsonl");
        let summary = export_jsonl(&repo, &path).await.unwrap();
        assert_eq!(verify_jsonl(&path).unwrap(), summary);
        let records = fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        let archived_source = records
            .iter()
            .find(|record| record.table == "source" && record.record["uri"] == admission.source_uri)
            .unwrap();
        assert_eq!(
            archived_source.record["metadata"]["remote_upload"]["processing_options"],
            active_options
        );
        assert_eq!(
            archived_source.record["metadata"]["remote_upload_pending"]["processing_options"],
            pending_options
        );
    }

    fn remote_capture_fixture() -> graphrag_db::RemoteCaptureInput {
        graphrag_db::RemoteCaptureInput {
            authenticated_instance_id: "openclaw-office".into(),
            request_id: "backup-retry".into(),
            payload_fingerprint: "a".repeat(64),
            content: "Portable shared capture body.".into(),
            title: Some("Shared capture".into()),
            tags: vec!["shared".into()],
            source_provenance: serde_json::json!({
                "uri": "file:///client-owned/notes.md",
                "label": "Client document",
                "metadata": {
                    "token": "opaque client vocabulary",
                    "embedding": "a user label, not a vector",
                },
            }),
        }
    }

    #[tokio::test]
    async fn near_bound_private_migration_checkpoint_round_trips_and_promotes_without_reextraction()
    {
        use graphrag_db::{
            ProcessingJobStatus, ProcessingJobUpdate, RemoteJobLease, RemoteUploadInput,
        };
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let old_options = serde_json::json!({
            "runtime":"fictional bounded chunks",
            "embedding":{"provider":"fixture","model":"fixture","cache_identity":"fixture","endpoint_identity":"fixture"},
            "extraction":{"provider":"fixture","model":"fixture","cache_identity":"legacy","endpoint_identity":"fixture"}
        });
        let original = RemoteUploadInput {
            authenticated_instance_id: "fixture-owner".into(),
            request_id: "original".into(),
            payload_fingerprint: "a".repeat(64),
            document_key: "selected".into(),
            markdown: "Fictional Atlas migration checkpoint".into(),
            title: None,
            source_provenance: serde_json::json!({"uri":"file:///fictional/atlas.md","metadata":{"collection_id":"fictional-memory"}}),
            extract_entities: true,
            preserve_unchanged: false,
            create_only: false,
            expected_source_revision: None,
            policy_migration: None,
            enrichment: None,
            processing_options: old_options.clone(),
        };
        let admission = repo.admit_remote_upload(original.clone()).await.unwrap();
        let job = repo
            .claim_remote_upload_job(
                "fixture-owner",
                admission.result["job_id"].as_str().unwrap(),
                "old-epoch",
                "worker",
            )
            .await
            .unwrap();
        let lease = RemoteJobLease {
            job_id: job.job.id.unwrap(),
            instance_id: "fixture-owner".into(),
            service_epoch: "old-epoch".into(),
            worker_token: "worker".into(),
        };
        let source = repo.begin_remote_upload_generation(&lease).await.unwrap();
        let staged = repo
            .stage_remote_upload_notes(&lease, vec![Note::new(original.markdown.clone())])
            .await
            .unwrap();
        let old_note = graphrag_db::parse_record_id(&staged.job.item_ids[0], Some("note")).unwrap();
        repo.reconcile_remote_upload(&lease, &[]).await.unwrap();
        repo.checkpoint_remote_upload_job(&lease, "extracting", ProcessingJobUpdate::default())
            .await
            .unwrap();
        repo.persist_remote_upload_entities(&lease, 0, vec![])
            .await
            .unwrap();
        repo.finish_remote_upload_job(&lease, ProcessingJobStatus::Completed, None, None)
            .await
            .unwrap();
        let source = repo
            .get_source(&record_id_to_string(source.id.as_ref().unwrap()))
            .await
            .unwrap()
            .unwrap();
        let mut next = original.clone();
        next.request_id = "migration".into();
        next.payload_fingerprint = "b".repeat(64);
        next.expected_source_revision =
            Some(graphrag_db::uploaded_source_revision(&source, &original.markdown).unwrap());
        next.processing_options["extraction"]["cache_identity"] = serde_json::json!("current");
        next.policy_migration = Some(serde_json::json!({
            "original_policy_sha256":graphrag_db::uploaded_processing_policy_sha256(&old_options).unwrap(),
            "target_policy_sha256":graphrag_db::uploaded_processing_policy_sha256(&next.processing_options).unwrap(),
            "plan_sha256":"c".repeat(64)
        }));
        let admitted = repo.admit_remote_upload(next.clone()).await.unwrap();
        let job_id = admitted.result["job_id"].as_str().unwrap();
        let job = repo
            .claim_remote_upload_job("fixture-owner", job_id, "current-epoch", "worker")
            .await
            .unwrap();
        assert_eq!(job.phase, "migration_admitted");
        let lease = RemoteJobLease {
            job_id: job.job.id.unwrap(),
            instance_id: "fixture-owner".into(),
            service_epoch: "current-epoch".into(),
            worker_token: "worker".into(),
        };
        repo.begin_remote_upload_generation(&lease).await.unwrap();
        assert_eq!(
            repo.owned_remote_upload_job(&lease).await.unwrap().phase,
            "migration_preparing"
        );
        let staged = repo
            .stage_remote_upload_notes(&lease, vec![Note::new(next.markdown.clone())])
            .await
            .unwrap();
        assert_eq!(staged.phase, "migration_staged");
        let new_note = graphrag_db::parse_record_id(&staged.job.item_ids[0], Some("note")).unwrap();
        let successors = [(old_note.clone(), new_note.clone(), true)];
        repo.prepare_policy_migration_extraction(&lease, &successors)
            .await
            .unwrap();
        let scope = repo
            .note_extraction_scope(
                &repo
                    .get_note(&record_id_to_string(&old_note))
                    .await
                    .unwrap()
                    .unwrap(),
            )
            .await
            .unwrap()
            .unwrap();
        let mut entity = Entity::new("Atlas", EntityType::Project);
        let identity =
            serde_json::json!([scope, entity.entity_type, entity.canonical_name]).to_string();
        entity.identity_key = Some(format!(
            "extracted-v1:{}",
            graphrag_core::normalized_content_hash(&identity)
        ));
        entity.embedding = vec![0.25; 1024];
        // Exercise the real private-checkpoint bound, including a vector nested
        // in opaque remote_result. No separate backup record ceiling may reject
        // an otherwise-valid checkpoint or strip its resumable bytes.
        entity.metadata = serde_json::json!({"extraction":{"scope":scope,"fixture_padding":"x".repeat(16*1024*1024-16384)}});
        let checkpoint = repo
            .checkpoint_policy_migration_entities(&lease, 0, vec![entity])
            .await
            .unwrap()
            .result
            .unwrap();
        let bytes = serde_json::to_vec(&checkpoint).unwrap().len();
        assert!((15 * 1024 * 1024..16 * 1024 * 1024).contains(&bytes));
        repo.recover_remote_upload_job(&lease, "worker_interrupted")
            .await
            .unwrap();
        let archive = temp.path().join("large-private-checkpoint");
        let summary = create_backup(&repo, &archive, false).await.unwrap();
        assert!(fs::metadata(archive.join(RECORDS_FILE)).unwrap().len() > 15 * 1024 * 1024);
        assert_eq!(verify_backup(&archive).unwrap(), summary);
        let target = temp.path().join("restored-large-checkpoint");
        restore_backup(&archive, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        let replay = restored.admit_remote_upload(next).await.unwrap();
        assert!(replay.replayed);
        assert_eq!(replay.result, admitted.result);
        let saved = restored
            .get_remote_upload_job("fixture-owner", job_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(saved.phase, "migration_extracting");
        assert_eq!(saved.job.completed_count, 1);
        assert_eq!(saved.result.as_ref(), Some(&checkpoint));
        assert!(saved.service_epoch.is_none() && saved.worker_token.is_none());
        restored
            .resume_remote_upload_job("fixture-owner", job_id)
            .await
            .unwrap();
        let claimed = restored
            .claim_remote_upload_job("fixture-owner", job_id, "restored-epoch", "worker")
            .await
            .unwrap();
        let lease = RemoteJobLease {
            job_id: claimed.job.id.unwrap(),
            instance_id: "fixture-owner".into(),
            service_epoch: "restored-epoch".into(),
            worker_token: "worker".into(),
        };
        // All graph batches were already durable; promotion uses only those
        // exact bytes and does not require a model/provider on the restored host.
        restored
            .promote_policy_migration(&lease, &successors)
            .await
            .unwrap();
        assert_eq!(
            restored
                .owned_remote_upload_job(&lease)
                .await
                .unwrap()
                .phase,
            "migration_promoted"
        );
        restored.reconcile_remote_upload(&lease, &[]).await.unwrap();
        restored
            .finish_remote_upload_job(
                &lease,
                ProcessingJobStatus::Completed,
                None,
                Some(serde_json::json!({"action":"updated"})),
            )
            .await
            .unwrap();
        let visible = restored
            .get_source_chunks(source.id.as_ref().unwrap())
            .await
            .unwrap();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, Some(new_note));
        let entities = restored
            .get_entities_for_note(&record_id_to_string(visible[0].id.as_ref().unwrap()))
            .await
            .unwrap();
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].embedding, vec![0.25; 1024]);
    }

    #[tokio::test]
    async fn remote_capture_backup_preserves_exact_replay_and_client_provenance() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let input = remote_capture_fixture();
        let original = repo
            .capture_remote_note(input.clone(), vec![], vec![])
            .await
            .unwrap();
        let original_inspection = repo
            .inspect_record(original.result["id"].as_str().unwrap(), 0)
            .await
            .unwrap();
        let receipt = repo
            .portable_records_page("remote_capture_receipt", 0, 10)
            .await
            .unwrap()
            .remove(0);
        let mut host_source = Source::manual().with_title("ordinary host source");
        host_source.uri = Some("file:///private/server/folder.md".into());
        host_source.normalized_uri = host_source.uri.clone();
        host_source.metadata = serde_json::json!({
            "token": "server-secret-is-stripped",
            "api_key": "server-provider-key-is-stripped",
            // Matching object names alone must not bypass ordinary sanitization.
            "remote_capture": {"source": {"uri": "file:///private/server/nested.md", "password": "host-password-is-stripped"}},
        });
        repo.create_source(host_source).await.unwrap();
        let path = temp.path().join("shared-capture");
        let summary = create_backup(&repo, &path, false).await.unwrap();
        assert_eq!(verify_backup(&path).unwrap(), summary);
        let payload = fs::read_to_string(path.join(RECORDS_FILE)).unwrap();
        let records = payload
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        let archived = &records
            .iter()
            .find(|record| record.table == "remote_capture_receipt")
            .unwrap()
            .record;
        assert_eq!(archived["payload"], receipt["payload"]);
        assert_eq!(archived["result"], original.result);
        for secret_or_host_path in [
            "/private/server",
            "server-secret-is-stripped",
            "server-provider-key-is-stripped",
            "host-password-is-stripped",
        ] {
            assert!(!payload.contains(secret_or_host_path));
        }
        // Authentication material is not accepted by capture storage; only the
        // trusted instance ID and opaque caller provenance form the journal.
        assert!(!payload.contains("token_sha256"));
        assert!(!payload.contains("Authorization"));
        let target = temp.path().join("shared-restored");
        restore_backup(&path, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        let replay = restored
            .find_remote_capture_receipt(
                &input.authenticated_instance_id,
                &input.request_id,
                &input.payload_fingerprint,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(replay.replayed);
        assert_eq!(replay.result, original.result);
        let replay = restored
            .capture_remote_note(input, vec![], vec![])
            .await
            .unwrap();
        assert!(replay.replayed);
        assert_eq!(replay.result, original.result);
        assert_eq!(restored.get_stats().await.unwrap().note_count, 1);
        let inspection = restored
            .inspect_record(original.result["id"].as_str().unwrap(), 0)
            .await
            .unwrap();
        assert_eq!(inspection.provenance, original_inspection.provenance);
        assert_eq!(inspection.revision, original_inspection.revision);
    }

    #[tokio::test]
    async fn remote_mutation_backup_preserves_deleted_target_replay_and_opaque_payload() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let capture = remote_capture_fixture();
        let saved = repo
            .capture_remote_note(capture.clone(), vec![], vec![])
            .await
            .unwrap();
        let id = saved.result["id"].as_str().unwrap();
        let input = graphrag_db::RemoteMutationInput {
            instance_id: "hermes-reviewer".into(),
            request_id: "delete-original".into(),
            operation: "delete".into(),
            payload_fingerprint: "b".repeat(64),
            payload: serde_json::json!({"id":id,"confirmed":true,"token":"opaque user text","uri":"file:///client-owned/context.md"}),
            result: serde_json::json!({"id":id,"operation":"delete","original":"exact original outcome","embedding":"opaque user vocabulary"}),
        };
        let guard = repo.mutation_guard().await;
        let note = repo.mutation_note_snapshot(&guard, id).await.unwrap().note;
        let original = repo
            .apply_remote_mutation(
                &guard,
                input.clone(),
                graphrag_db::RemoteMutationEffect::Delete {
                    expected: Box::new(note),
                },
            )
            .await
            .unwrap();
        drop(guard);
        let path = temp.path().join("mutation-backup");
        let created = create_backup(&repo, &path, false).await.unwrap();
        assert_eq!(verify_backup(&path).unwrap(), created);
        let records = fs::read_to_string(path.join(RECORDS_FILE)).unwrap();
        assert!(records.contains("opaque user text"));
        assert!(records.contains("file:///client-owned/context.md"));
        let target = temp.path().join("mutation-restored");
        restore_backup(&path, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        assert_eq!(restored.get_stats().await.unwrap().note_count, 0);
        let replay = restored
            .find_remote_mutation_receipt(&input)
            .await
            .unwrap()
            .unwrap();
        assert!(replay.replayed);
        assert_eq!(replay.result, original.result);
        let captured = restored
            .find_remote_capture_receipt(
                &capture.authenticated_instance_id,
                &capture.request_id,
                &capture.payload_fingerprint,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(captured.result, saved.result);
    }

    #[tokio::test]
    async fn deleted_remote_capture_records_keep_historical_receipts_after_backup_restore() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let input = remote_capture_fixture();
        let original = repo
            .capture_remote_note(input.clone(), vec![], vec![])
            .await
            .unwrap();
        let id = original.result["id"].as_str().unwrap();
        let source_id = original.result["provenance"]["source_id"].as_str().unwrap();
        let source = repo.get_source(source_id).await.unwrap().unwrap();
        repo.delete_note(id).await.unwrap();
        repo.delete_source(&source).await.unwrap();
        assert!(repo.get_source(source_id).await.unwrap().is_none());
        let path = temp.path().join("historical-capture");
        let summary = create_backup(&repo, &path, false).await.unwrap();
        assert_eq!(summary.records, 1);
        assert_eq!(verify_backup(&path).unwrap(), summary);
        let target = temp.path().join("historical-restored");
        restore_backup(&path, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        let replay = restored
            .capture_remote_note(input, vec![], vec![])
            .await
            .unwrap();
        assert!(replay.replayed);
        assert_eq!(replay.result, original.result);
        assert_eq!(restored.get_stats().await.unwrap().note_count, 0);
        assert_eq!(restored.get_stats().await.unwrap().source_count, 0);
        for invalid in ["note:`unterminated", "source:wrong-table"] {
            let mut receipt = repo
                .portable_records_page("remote_capture_receipt", 0, 10)
                .await
                .unwrap()
                .remove(0);
            receipt["note_id"] = serde_json::json!(invalid);
            assert!(record_references("remote_capture_receipt", &receipt).is_err());
        }
    }

    #[tokio::test]
    async fn schema_fifteen_v1_backup_remains_restorable_without_capture_table() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("schema-fifteen");
        let repo = populated_repo().await;
        create_backup(&repo, &path, false).await.unwrap();
        // The pre-service v1 format is identical and simply has no receipt
        // records. Its recorded application schema must remain accepted.
        let mut manifest = read_manifest(&path).unwrap();
        manifest.schema_version = 15;
        assert_eq!(manifest.format_version, 1);
        assert!(!manifest
            .record_counts
            .contains_key("remote_capture_receipt"));
        fs::write(
            path.join(MANIFEST_FILE),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        verify_backup(&path).unwrap();
        let target = temp.path().join("old-restored");
        restore_backup(&path, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        assert_eq!(
            count_repository_records(&restored).await.unwrap(),
            manifest.record_counts
        );
        manifest.schema_version = migrations::latest_version() + 1;
        assert!(validate_manifest_schema(&manifest)
            .unwrap_err()
            .to_string()
            .contains("supports"));
    }

    #[tokio::test]
    async fn empty_backup_round_trip_is_valid_and_restores_a_fresh_schema() {
        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("empty");
        let created = create_backup(
            &Repository::new(init_memory().await.unwrap()),
            &backup_path,
            false,
        )
        .await
        .unwrap();
        assert_eq!(created.records, 0);
        assert_eq!(verify_backup(&backup_path).unwrap(), created);
        let target = temp.path().join("empty-restored");
        let restored = restore_backup(&backup_path, &target, false).await.unwrap();
        assert_eq!(restored.records, 0);
        assert!(target.is_dir());
    }

    #[tokio::test]
    async fn chat_and_graph_records_round_trip_with_provenance_and_proposals() {
        let temp = tempdir().unwrap();
        let repo = populated_repo().await;
        let note = repo
            .create_note(Note::new("provenance note"))
            .await
            .unwrap();
        let conversation: ChatConversation = serde_json::from_value(serde_json::json!({
            "uuid": "portable-chat", "name": "Portable chat", "summary": "chat summary",
            "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"
        }))
        .unwrap();
        let conversation_id = repo
            .upsert_conversation(&conversation, None, serde_json::json!({}), None)
            .await
            .unwrap();
        let message: ChatMessage = serde_json::from_value(serde_json::json!({
            "uuid": "portable-message", "sender": "human", "text": "portable chat message", "content": []
        }))
        .unwrap();
        let message_id = repo
            .upsert_message(&conversation_id, &conversation.uuid, 0, &message, None)
            .await
            .unwrap();
        repo.link_note_to_conversation(note.id.as_ref().unwrap(), &conversation_id)
            .await
            .unwrap();
        repo.link_note_to_message(note.id.as_ref().unwrap(), &message_id)
            .await
            .unwrap();
        let other = repo
            .create_note(Note::new("proposal endpoint"))
            .await
            .unwrap();
        let proposal = repo
            .upsert_edge_proposal(EdgeProposalDraft {
                from_id: note.id.clone().unwrap(),
                to_id: other.id.clone().unwrap(),
                edge_type: EdgeType::RelatedTo,
                confidence: 0.7,
                reason: "portable graph fixture".into(),
                generator: "test".into(),
                generator_version: Some("1".into()),
                model: None,
            })
            .await
            .unwrap();
        let backup_path = temp.path().join("chat-graph");
        let created = create_backup(&repo, &backup_path, false).await.unwrap();
        assert!(created
            .record_counts
            .get("conversation")
            .is_some_and(|count| *count == 1));
        assert!(created
            .record_counts
            .get("message")
            .is_some_and(|count| *count == 1));
        assert!(created
            .record_counts
            .get("proposed_edge")
            .is_some_and(|count| *count == 1));
        let target = temp.path().join("chat-graph-restored");
        restore_backup(&backup_path, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        assert_eq!(
            count_repository_records(&restored).await.unwrap(),
            created.record_counts
        );
        // Portable restore creates records at their exported logical IDs; it
        // does not best-effort remap graph/provenance endpoints.
        assert!(restored
            .get_note(&record_id_to_string(note.id.as_ref().unwrap()))
            .await
            .unwrap()
            .is_some());
        let restored_proposal = restored
            .get_edge_proposal(proposal.id.as_ref().unwrap())
            .await
            .unwrap()
            .unwrap();
        let expected_endpoints = [note.id.unwrap(), other.id.unwrap()];
        assert!(expected_endpoints.contains(&restored_proposal.from_id));
        assert!(expected_endpoints.contains(&restored_proposal.to_id));
        assert_ne!(restored_proposal.from_id, restored_proposal.to_id);
    }

    #[tokio::test]
    async fn source_prune_preserves_terminal_proposal_history_through_backup_restore() {
        let repo = Repository::new(init_memory().await.unwrap());
        let mut plan = repo
            .begin_file_import(
                SourceType::Markdown,
                "pruned.md".into(),
                "file:///portable/pruned.md".into(),
                "generated endpoint".into(),
                "generated-content-hash".into(),
                false,
            )
            .await
            .unwrap();
        let removed = repo
            .create_note(
                Note::new("generated endpoint")
                    .with_source(plan.source.id.as_ref().unwrap().clone())
                    .with_source_generation(plan.source.generation),
            )
            .await
            .unwrap()
            .id
            .unwrap();
        repo.complete_file_import(&mut plan.source).await.unwrap();

        let mut originals = Vec::new();
        for (status, label) in [
            (ProposedEdgeStatus::Pending, "pending"),
            (ProposedEdgeStatus::Accepted, "accepted"),
            (ProposedEdgeStatus::Rejected, "rejected"),
        ] {
            let target = repo
                .create_note(Note::new(format!("surviving {label} endpoint")))
                .await
                .unwrap()
                .id
                .unwrap();
            let proposal = repo
                .upsert_edge_proposal(EdgeProposalDraft {
                    from_id: removed.clone(),
                    to_id: target,
                    edge_type: EdgeType::RelatedTo,
                    confidence: 0.8,
                    reason: format!("original {label} relationship evidence"),
                    generator: "portable-lifecycle-fixture".into(),
                    generator_version: Some("1".into()),
                    model: Some("historical-model".into()),
                })
                .await
                .unwrap();
            let id = proposal.id.as_ref().unwrap();
            let reviewed = match status {
                ProposedEdgeStatus::Accepted => repo
                    .accept_edge_proposal(
                        id,
                        Some("original-reviewer".into()),
                        Some("original acceptance reason".into()),
                        true,
                    )
                    .await
                    .unwrap(),
                ProposedEdgeStatus::Rejected => repo
                    .reject_edge_proposal(
                        id,
                        Some("original-reviewer".into()),
                        Some("original rejection reason".into()),
                    )
                    .await
                    .unwrap(),
                _ => proposal,
            };
            originals.push(reviewed);
        }

        let deletion = repo.delete_source(&plan.source).await.unwrap();
        assert_eq!(deletion.notes, 1);
        assert_eq!(deletion.note_edges, 1);
        assert_eq!(deletion.proposals, 2);
        let mut history = Vec::new();
        for original in originals {
            let audit = repo
                .get_edge_proposal(original.id.as_ref().unwrap())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(audit.from_id, original.from_id);
            assert_eq!(audit.to_id, original.to_id);
            assert_eq!(audit.reason, original.reason);
            assert_eq!(audit.reviewer, original.reviewer);
            assert_eq!(audit.action_reason, original.action_reason);
            assert_eq!(audit.reviewed_at, original.reviewed_at);
            assert_eq!(audit.resulting_edge_id, None);
            if original.status == ProposedEdgeStatus::Rejected {
                assert_eq!(audit.status, ProposedEdgeStatus::Rejected);
            } else {
                assert_eq!(audit.status, ProposedEdgeStatus::Superseded);
                assert_eq!(
                    audit.supersession_reason.as_deref(),
                    Some("proposal endpoint removed by source lifecycle")
                );
                assert!(audit.superseded_at.is_some());
            }
            history.push(audit);
        }

        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("pruned-source");
        let summary = create_backup(&repo, &backup_path, false).await.unwrap();
        assert_eq!(verify_backup(&backup_path).unwrap(), summary);
        assert_eq!(summary.record_counts.get("note"), Some(&3));
        assert_eq!(summary.record_counts.get("proposed_edge"), Some(&3));
        let restored = Repository::new(init_memory().await.unwrap());
        restore_records(&restored, &backup_path.join(RECORDS_FILE))
            .await
            .unwrap();
        assert!(restored
            .get_note(&record_id_to_string(&removed))
            .await
            .unwrap()
            .is_none());
        assert!(restored.list_note_edges(10).await.unwrap().is_empty());
        for audit in history {
            let id = audit.id.as_ref().unwrap();
            let restored_audit = restored.get_edge_proposal(id).await.unwrap().unwrap();
            assert_eq!(
                serde_json::to_value(restored_audit).unwrap(),
                serde_json::to_value(&audit).unwrap()
            );
            assert!(restored
                .accept_edge_proposal(id, None, None, true)
                .await
                .is_err());
        }
        let second_path = temp.path().join("restored-history");
        assert_eq!(
            create_backup(&restored, &second_path, false)
                .await
                .unwrap()
                .record_counts,
            summary.record_counts
        );
    }

    #[test]
    fn only_terminal_proposal_endpoints_may_reference_retired_notes() {
        let surviving_ids = BTreeSet::from(["note:surviving".to_string()]);
        for status in ["pending", "accepting", "accepted", "unknown"] {
            let record = serde_json::json!({
                "status": status, "in": "note:retired", "out": "note:surviving"
            });
            let references = record_references("proposed_edge", &record).unwrap();
            assert!(validate_references(&surviving_ids, &references)
                .unwrap_err()
                .to_string()
                .contains("dangling reference proposed_edge.in"));
        }
        let missing_status = serde_json::json!({
            "in": "note:retired", "out": "note:surviving"
        });
        assert!(validate_references(
            &surviving_ids,
            &record_references("proposed_edge", &missing_status).unwrap()
        )
        .is_err());
        for status in ["rejected", "superseded"] {
            let record = serde_json::json!({
                "status": status, "in": "note:retired", "out": "note:also-retired"
            });
            let original = record.clone();
            validate_references(
                &surviving_ids,
                &record_references("proposed_edge", &record).unwrap(),
            )
            .unwrap();
            assert_eq!(record, original, "validation preserves the audit payload");
        }
    }

    #[test]
    fn terminal_proposals_still_require_valid_ids_and_existing_resulting_edges() {
        for status in ["rejected", "superseded"] {
            for field in ["in", "out"] {
                for malformed in [
                    serde_json::json!("entity:retired"),
                    serde_json::json!("note:"),
                    serde_json::json!("note: "),
                    serde_json::json!("note"),
                    serde_json::json!("note:`unterminated"),
                    serde_json::json!("note:⟨unterminated"),
                    serde_json::json!("note:u'not-a-uuid'"),
                    serde_json::json!("note:`encoded` trailing"),
                    serde_json::json!(42),
                    serde_json::json!({"unexpected": "note:retired"}),
                ] {
                    let mut record = serde_json::json!({
                        "status": status, "in": "note:retired", "out": "note:also-retired"
                    });
                    record[field] = malformed;
                    assert!(record_references("proposed_edge", &record).is_err());
                }
            }
            let record = serde_json::json!({
                "status": status, "in": "note:retired", "out": "note:also-retired",
                "resulting_edge_id": "related_to:missing"
            });
            let references = record_references("proposed_edge", &record).unwrap();
            assert!(validate_references(&BTreeSet::new(), &references)
                .unwrap_err()
                .to_string()
                .contains("dangling reference proposed_edge.resulting_edge_id"));
            validate_references(
                &BTreeSet::from(["related_to:missing".to_string()]),
                &references,
            )
            .unwrap();
        }
    }

    #[tokio::test]
    async fn verify_and_restore_both_reject_malformed_encoded_terminal_endpoints() {
        let repo = populated_repo().await;
        let notes = repo.list_notes(10).await.unwrap();
        let proposal = repo
            .upsert_edge_proposal(EdgeProposalDraft {
                from_id: notes[0].id.clone(),
                to_id: notes[1].id.clone(),
                edge_type: EdgeType::RelatedTo,
                confidence: 0.8,
                reason: "terminal archive validation".into(),
                generator: "test".into(),
                generator_version: None,
                model: None,
            })
            .await
            .unwrap();
        repo.reject_edge_proposal(proposal.id.as_ref().unwrap(), None, None)
            .await
            .unwrap();
        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("terminal-archive");
        create_backup(&repo, &backup_path, false).await.unwrap();
        let payload_path = backup_path.join(RECORDS_FILE);
        let original_records = fs::read_to_string(&payload_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        let manifest_path = backup_path.join(MANIFEST_FILE);
        let original_manifest: PortableBackupManifest =
            serde_json::from_reader(File::open(&manifest_path).unwrap()).unwrap();
        for status in ["rejected", "superseded"] {
            for field in ["in", "out"] {
                let mut records = original_records.clone();
                let record = &mut records
                    .iter_mut()
                    .find(|record| record.table == "proposed_edge")
                    .unwrap()
                    .record;
                record["status"] = serde_json::json!(status);
                record[field] = serde_json::json!("note:`unterminated");
                let payload = records
                    .iter()
                    .map(serde_json::to_string)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .unwrap()
                    .join("\n")
                    + "\n";
                fs::write(&payload_path, &payload).unwrap();
                let mut manifest = original_manifest.clone();
                manifest.payload.sha256 = format!("{:x}", Sha256::digest(payload.as_bytes()));
                manifest.payload.bytes = payload.len() as u64;
                fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
                assert!(verify_backup(&backup_path)
                    .unwrap_err()
                    .to_string()
                    .contains(&format!("invalid reference in {field}")));
                let restored = Repository::new(init_memory().await.unwrap());
                assert!(restore_records(&restored, &payload_path).await.is_err());
            }
        }
    }

    #[tokio::test]
    async fn default_export_removes_local_paths_and_secret_fields() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        let mut source = Source::manual().with_title("private source");
        source.uri = Some("/private/operator/notes.md".into());
        source.normalized_uri = Some("file:///private/operator/notes.md".into());
        repo.create_source(source).await.unwrap();
        let path = temp.path().join("sanitized");
        create_backup(&repo, &path, false).await.unwrap();
        let payload = fs::read_to_string(path.join(RECORDS_FILE)).unwrap();
        assert!(!payload.contains("/private/operator"));
        let mut secret_shape =
            serde_json::json!({"api_key": "never-export", "nested": {"token": "also-never"}});
        sanitize_record(&mut secret_shape, false);
        assert_eq!(secret_shape, serde_json::json!({"nested": {}}));
    }

    #[test]
    fn current_upload_origin_is_opaque_across_vector_export_modes() {
        let original = serde_json::json!({
            "id": "source:current-origin",
            "source_type": "markdown",
            "uri": "mcp://upload/current-origin",
            "metadata": {
                "entity_enrichment_v1": {
                    "current_origin": {
                        "source": {
                            "uri": "file:///caller/provenance.md",
                            "embedding": "caller embedding label",
                            "credential": "caller credential string",
                            "token": "caller token string"
                        },
                        "processing_options": {
                            "embedding": {
                                "provider": "caller provider",
                                "model": "caller model"
                            },
                            "credential": "caller processing credential",
                            "token": "caller processing token"
                        }
                    }
                }
            }
        });

        for include_embeddings in [false, true] {
            let mut exported = original.clone();
            sanitize_portable_record("source", &mut exported, include_embeddings);
            assert_eq!(
                exported["metadata"]["entity_enrichment_v1"]["current_origin"],
                original["metadata"]["entity_enrichment_v1"]["current_origin"],
                "current capture provenance must remain caller data"
            );
            let manifest =
                PortableBackupManifest::new(migrations::latest_version(), include_embeddings);
            validate_record_embeddings("source", &exported, &manifest).unwrap();
        }
    }

    #[tokio::test]
    async fn export_paginates_a_large_fixture_without_changing_counts() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        for number in 0..(EXPORT_PAGE_SIZE * 2 + 1) {
            repo.create_note(Note::new(format!("paged portable note {number}")))
                .await
                .unwrap();
        }
        let path = temp.path().join("paged");
        let summary = create_backup(&repo, &path, false).await.unwrap();
        assert_eq!(
            summary.record_counts.get("note"),
            Some(&((EXPORT_PAGE_SIZE * 2 + 1) as u64))
        );
        assert_eq!(verify_backup(&path).unwrap(), summary);
    }

    #[tokio::test]
    async fn verify_rejects_checksum_corruption_and_dangling_references() {
        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("backup");
        create_backup(&populated_repo().await, &backup_path, false)
            .await
            .unwrap();
        let payload_path = backup_path.join(RECORDS_FILE);
        let payload = fs::read_to_string(&payload_path).unwrap();
        fs::write(
            &payload_path,
            payload.replacen("portable first", "portable worst", 1),
        )
        .unwrap();
        assert!(verify_backup(&backup_path)
            .unwrap_err()
            .to_string()
            .contains("checksum"));

        let manifest_path = backup_path.join(MANIFEST_FILE);
        let mut manifest: PortableBackupManifest =
            serde_json::from_reader(File::open(&manifest_path).unwrap()).unwrap();
        manifest.format_version = graphrag_core::PORTABLE_BACKUP_FORMAT_VERSION + 1;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_backup(&backup_path)
            .unwrap_err()
            .to_string()
            .contains("unsupported"));

        let dangling_path = temp.path().join("dangling-backup");
        create_backup(&populated_repo().await, &dangling_path, false)
            .await
            .unwrap();
        let payload_path = dangling_path.join(RECORDS_FILE);
        let mut records = fs::read_to_string(&payload_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        records
            .iter_mut()
            .find(|record| record.table == "note")
            .unwrap()
            .record["source_id"] = serde_json::json!("source:missing");
        let payload = records
            .iter()
            .map(serde_json::to_string)
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
            .join("\n")
            + "\n";
        fs::write(&payload_path, &payload).unwrap();
        let manifest_path = dangling_path.join(MANIFEST_FILE);
        let mut manifest: PortableBackupManifest =
            serde_json::from_reader(File::open(&manifest_path).unwrap()).unwrap();
        manifest.payload.sha256 = format!("{:x}", Sha256::digest(payload.as_bytes()));
        manifest.payload.bytes = payload.len() as u64;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_backup(&dangling_path)
            .unwrap_err()
            .to_string()
            .contains("dangling reference"));
    }

    #[tokio::test]
    async fn restore_dry_run_and_existing_target_never_mutate_the_target() {
        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("backup");
        create_backup(&populated_repo().await, &backup_path, false)
            .await
            .unwrap();
        let target = temp.path().join("fresh-db");
        let dry_run = restore_backup(&backup_path, &target, true).await.unwrap();
        assert!(dry_run.dry_run);
        assert!(!target.exists());

        fs::create_dir(&target).unwrap();
        assert!(restore_backup(&backup_path, &target, false)
            .await
            .unwrap_err()
            .to_string()
            .contains("refusing to restore"));
    }

    #[tokio::test]
    async fn restore_stages_then_activates_a_fresh_persistent_target() {
        let temp = tempdir().unwrap();
        let backup_path = temp.path().join("backup");
        let created = create_backup(&populated_repo().await, &backup_path, false)
            .await
            .unwrap();
        let target = temp.path().join("fresh-db");
        let restored = restore_backup(&backup_path, &target, false).await.unwrap();
        assert_eq!(restored.record_counts, created.record_counts);
        assert!(target.is_dir());

        // restore_backup returns only after the staged engine has closed: no
        // descriptor of this process may still refer to the activated store,
        // otherwise the reopen below would run a second engine on its files.
        graphrag_db::wait_for_persistent_release(&target, std::time::Duration::ZERO)
            .await
            .expect("restore must not activate a store whose engine is still closing");
        let reopened = Repository::new(init_persistent(&target).await.unwrap());
        assert_eq!(
            count_repository_records(&reopened).await.unwrap(),
            created.record_counts
        );
    }

    #[tokio::test]
    async fn jsonl_export_and_import_use_the_same_verified_fresh_target_flow() {
        let temp = tempdir().unwrap();
        let export_path = temp.path().join("notes.jsonl");
        let created = export_jsonl(&populated_repo().await, &export_path)
            .await
            .unwrap();
        assert!(export_path.is_file());
        assert!(jsonl_manifest_path(&export_path).is_file());
        assert_eq!(verify_jsonl(&export_path).unwrap(), created);

        let target = temp.path().join("jsonl-restored-db");
        let imported = import_jsonl(&export_path, &target, false).await.unwrap();
        assert_eq!(imported.record_counts, created.record_counts);
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        assert_eq!(
            count_repository_records(&restored).await.unwrap(),
            created.record_counts
        );
    }

    #[tokio::test]
    async fn embeddings_require_and_record_model_identity() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        repo.record_embedding_metadata(
            &graphrag_db::compatibility::EmbeddingIdentity::new("fixture", "model", 1024),
            None,
        )
        .await
        .unwrap();
        repo.create_note(Note::new("vector note").with_embedding(vec![0.1; 1024]))
            .await
            .unwrap();
        let backup_path = temp.path().join("vectors");
        let summary = create_backup(&repo, &backup_path, true).await.unwrap();
        assert!(summary.includes_embeddings);
        let manifest = read_manifest(&backup_path).unwrap();
        assert_eq!(
            manifest
                .embedding_identity
                .as_ref()
                .map(|identity| identity.dimension),
            Some(1024)
        );
        assert!(manifest.record_counts.contains_key("graphrag_metadata"));
        assert!(fs::read_to_string(backup_path.join(RECORDS_FILE))
            .unwrap()
            .contains("\"embedding\""));
    }

    #[tokio::test]
    async fn vector_backup_restores_entity_mentions_with_optional_embeddings() {
        let temp = tempdir().unwrap();
        let db = init_memory().await.unwrap();
        let repo = Repository::new(db.clone());
        repo.record_embedding_metadata(
            &graphrag_db::compatibility::EmbeddingIdentity::new("fixture", "model", 1024),
            None,
        )
        .await
        .unwrap();
        let mut unembedded = Entity::new("Unembedded extracted entity", EntityType::Concept);
        unembedded.metadata = serde_json::json!({});
        let mut embedded = Entity::new("Computed entity vector", EntityType::Concept)
            .with_embedding(vec![0.2; 1024]);
        embedded.metadata = serde_json::json!({});
        let note = repo
            .create_note_and_replace_entities(
                Note::new("A vector-bearing note with two extracted entity mentions")
                    .with_embedding(vec![0.1; 1024]),
                vec![unembedded, embedded],
            )
            .await
            .unwrap();
        let note_id = record_id_to_string(note.id.as_ref().unwrap());
        let entities = repo.portable_records_page("entity", 0, 10).await.unwrap();
        assert_eq!(
            entities
                .iter()
                .find(|entity| entity["name"] == "Unembedded extracted entity")
                .unwrap()["embedding"],
            serde_json::json!([]),
            "the real extraction transaction persists absence as an empty array"
        );

        // Generate fictional float32-origin components and finite binary64
        // neighbors. The latter must survive as stored values, rather than
        // merely rounding back to the same serving float32 vector.
        let vector = (0..1024_u32)
            .map(|index| {
                let widened = f64::from(f32::from_bits(0x3d00_0001 + index * 7919));
                if index % 2 == 0 {
                    widened
                } else {
                    f64::from_bits(widened.to_bits() + 1)
                }
            })
            .collect::<Vec<_>>();
        let opaque =
            serde_json::json!({"fractions": &vector[..16], "label": "fictional precision"});
        db.query(
            "CREATE source:precision SET source_type = 'manual', title = 'Precision source', \
             uri = 'mcp://capture/precision/source', metadata.remote_capture.source = $opaque; \
             UPDATE $note SET embedding = $vector, source_id = source:precision; \
             UPDATE entity SET embedding = $vector WHERE name = 'Computed entity vector'; \
             CREATE conversation:precision SET uuid = 'precision-conversation', \
             summary = 'Fictional summary', summary_embedding = $vector, metadata = $opaque, \
             created_at = time::now(), updated_at = time::now(); \
             CREATE message:precision SET message_key = 'precision-message', \
             conversation_id = conversation:precision, conversation_uuid = 'precision-conversation', \
             message_index = 0, role = 'user', content = 'Fictional message', embedding = $vector; \
             CREATE note_from_conversation:precision SET in = $note, out = conversation:precision; \
             CREATE note_from_message:precision SET in = $note, out = message:precision; \
             CREATE remote_capture_receipt:precision SET instance_id = 'precision-owner', \
             request_id = 'precision-capture', payload_fingerprint = 'fictional', \
             payload = $opaque, result = $opaque, note_id = $note, source_id = source:precision, \
             created_at = time::now(), updated_at = time::now(); \
             CREATE remote_mutation_receipt:precision SET instance_id = 'precision-owner', \
             request_id = 'precision-mutation', operation = 'edit_note', target = $note, \
             payload_fingerprint = 'fictional', payload = $opaque, result = $opaque, \
             created_at = time::now(), updated_at = time::now();",
        )
        .bind(("note", note.id.as_ref().unwrap().clone()))
        .bind(("vector", vector.clone()))
        .bind(("opaque", opaque.clone()))
        .await
        .unwrap()
        .check()
        .unwrap();
        let archive = temp.path().join("optional-entity-vectors");
        let created = create_backup(&repo, &archive, true).await.unwrap();
        assert_eq!(verify_backup(&archive).unwrap(), created);
        let records = fs::read_to_string(archive.join(RECORDS_FILE))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        let absent = records
            .iter()
            .find(|record| {
                record.table == "entity" && record.record["name"] == "Unembedded extracted entity"
            })
            .unwrap();
        assert!(absent.record.get("embedding").is_none());
        for (table, field) in [
            ("note", "embedding"),
            ("entity", "embedding"),
            ("conversation", "summary_embedding"),
            ("message", "embedding"),
        ] {
            let archived = records
                .iter()
                .find(|record| record.table == table && record.record[field].is_array())
                .unwrap();
            assert_eq!(
                archived.record[field]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_f64().unwrap().to_bits())
                    .collect::<Vec<_>>(),
                vector
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "{table}.{field} must preserve every binary64 component through JSONL decoding"
            );
        }
        let target = temp.path().join("restored-optional-entity-vectors");
        restore_backup(&archive, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        assert_eq!(
            count_repository_records(&restored).await.unwrap(),
            created.record_counts
        );
        assert_eq!(
            restored
                .get_note(&note_id)
                .await
                .unwrap()
                .unwrap()
                .embedding,
            vector.iter().map(|value| *value as f32).collect::<Vec<_>>()
        );
        // Portable import rebuilds derived evidence, which is not exported.
        for query in ["Unembedded extracted entity", "Computed entity vector"] {
            let before = repo
                .find_graph_entities_for_search(query, 20, &[], None, None)
                .await
                .unwrap();
            let after = restored
                .find_graph_entities_for_search(query, 20, &[], None, None)
                .await
                .unwrap();
            assert_eq!(before.len(), 1);
            assert_eq!(
                serde_json::to_value(before).unwrap(),
                serde_json::to_value(after).unwrap()
            );
        }
        let restored_entities = restored.get_entities_for_note(&note_id).await.unwrap();
        assert_eq!(restored_entities.len(), 2);
        assert!(restored_entities
            .iter()
            .find(|entity| entity.name == "Unembedded extracted entity")
            .unwrap()
            .embedding
            .is_empty());
        assert_eq!(
            restored_entities
                .iter()
                .find(|entity| entity.name == "Computed entity vector")
                .unwrap()
                .embedding,
            vector.iter().map(|value| *value as f32).collect::<Vec<_>>()
        );

        // Compare complete canonical records, including exact vector lexemes,
        // typed references, timestamps, metadata, and immutable receipts.
        let reexported = temp.path().join("reexported-precision-vectors");
        let reexported_summary = create_backup(&restored, &reexported, true).await.unwrap();
        assert_eq!(verify_backup(&reexported).unwrap(), reexported_summary);
        assert_eq!(reexported_summary.record_counts, created.record_counts);
        let original_payload = fs::read(archive.join(RECORDS_FILE)).unwrap();
        assert_eq!(
            fs::read(reexported.join(RECORDS_FILE)).unwrap(),
            original_payload
        );
        let exported_jsonl = temp.path().join("precision.jsonl");
        export_jsonl(&restored, &exported_jsonl).await.unwrap();
        verify_jsonl(&exported_jsonl).unwrap();
        let ordinary_archive = temp.path().join("original-without-vectors");
        create_backup(&repo, &ordinary_archive, false)
            .await
            .unwrap();
        assert_eq!(
            fs::read(exported_jsonl).unwrap(),
            fs::read(ordinary_archive.join(RECORDS_FILE)).unwrap()
        );
    }

    #[tokio::test]
    async fn vector_archive_rejects_nonempty_entity_dimension_mismatch_before_restore() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        repo.record_embedding_metadata(
            &graphrag_db::compatibility::EmbeddingIdentity::new("fixture", "model", 1024),
            None,
        )
        .await
        .unwrap();
        let mut entity = Entity::new("Valid computed vector", EntityType::Concept)
            .with_embedding(vec![0.2; 1024]);
        entity.metadata = serde_json::json!({});
        repo.upsert_entity(entity).await.unwrap();
        let archive = temp.path().join("malformed-entity-vector");
        create_backup(&repo, &archive, true).await.unwrap();
        let payload_path = archive.join(RECORDS_FILE);
        let mut records = fs::read_to_string(&payload_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        records
            .iter_mut()
            .find(|record| record.table == "entity")
            .unwrap()
            .record["embedding"]
            .as_array_mut()
            .unwrap()
            .pop();
        let payload = records
            .iter()
            .map(serde_json::to_string)
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
            .join("\n")
            + "\n";
        fs::write(&payload_path, &payload).unwrap();
        let manifest_path = archive.join(MANIFEST_FILE);
        let mut manifest = read_manifest(&archive).unwrap();
        manifest.payload.sha256 = format!("{:x}", Sha256::digest(payload.as_bytes()));
        manifest.payload.bytes = payload.len() as u64;
        fs::write(manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_backup(&archive)
            .unwrap_err()
            .to_string()
            .contains("dimension 1023"));
        let target = temp.path().join("must-not-restore-malformed-entity-vector");
        assert!(restore_backup(&archive, &target, false)
            .await
            .unwrap_err()
            .to_string()
            .contains("dimension 1023"));
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn verify_rejects_embeddings_with_a_manifest_dimension_mismatch() {
        let temp = tempdir().unwrap();
        let repo = Repository::new(init_memory().await.unwrap());
        repo.record_embedding_metadata(
            &graphrag_db::compatibility::EmbeddingIdentity::new("fixture", "model", 1024),
            None,
        )
        .await
        .unwrap();
        repo.create_note(Note::new("dimension fixture").with_embedding(vec![0.1; 1024]))
            .await
            .unwrap();
        let path = temp.path().join("wrong-dimension");
        create_backup(&repo, &path, true).await.unwrap();
        let payload_path = path.join(RECORDS_FILE);
        let mut records = fs::read_to_string(&payload_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<PortableRecord>(line).unwrap())
            .collect::<Vec<_>>();
        let vector = records
            .iter_mut()
            .find(|record| record.table == "note")
            .unwrap()
            .record["embedding"]
            .as_array_mut()
            .unwrap();
        vector.pop();
        let payload = records
            .iter()
            .map(serde_json::to_string)
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
            .join("\n")
            + "\n";
        fs::write(&payload_path, &payload).unwrap();
        let manifest_path = path.join(MANIFEST_FILE);
        let mut manifest: PortableBackupManifest =
            serde_json::from_reader(File::open(&manifest_path).unwrap()).unwrap();
        manifest.payload.sha256 = format!("{:x}", Sha256::digest(payload.as_bytes()));
        manifest.payload.bytes = payload.len() as u64;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(verify_backup(&path)
            .unwrap_err()
            .to_string()
            .contains("dimension"));
    }
    #[tokio::test]
    async fn schema23_reviewed_enrichment_backup_reopens_and_recovers_exact_leased_checkpoint() {
        use graphrag_agents::{
            DeterministicEmbedder, FixtureEntityExtractor, LibrarianRuntimeConfig, SearchAgent,
        };
        use graphrag_application::*;
        use std::sync::Arc;
        fn app(repo: &Repository) -> EmbeddedApplication {
            let embed =
                Arc::new(DeterministicEmbedder::default().with_identity("fixture", "model"));
            EmbeddedApplication::new(
                repo.clone(),
                SearchAgent::new(repo.clone(), embed.clone()),
                embed,
                Arc::new(FixtureEntityExtractor::default()),
                LibrarianRuntimeConfig {
                    min_chunk_size: 1,
                    target_chunk_size: 80,
                    max_chunk_size: 120,
                    skip_entity_extraction: true,
                    ..Default::default()
                },
            )
        }
        let temp = tempdir().unwrap();
        let original_path = temp.path().join("original");
        let repo = Repository::new(init_persistent(&original_path).await.unwrap());
        repo.record_embedding_metadata(
            &graphrag_db::compatibility::EmbeddingIdentity::new("fixture", "model", 1024),
            None,
        )
        .await
        .unwrap();
        let application = app(&repo);
        let caller = CallerIdentity {
            instance_id: "backup-owner".into(),
        };
        let content = format!(
            "# Atlas A\n\n{}\n\n# Atlas B\n\n{}",
            "Alpha fiction. ".repeat(20),
            "Beta fiction. ".repeat(20)
        );
        let uploaded = application
            .upload_source(
                caller.clone(),
                UploadSourceRequest {
                    request_id: "backup-vector".into(),
                    document_key: "synthetic".into(),
                    content,
                    title: Some("synthetic only".into()),
                    provenance: None,
                    extract_entities: false,
                    preserve_unchanged: false,
                    create_only: false,
                    expected_source_revision: None,
                    policy_migration: None,
                },
            )
            .await
            .unwrap();
        let worker = application
            .claim_remote_job("backup-epoch", "upload-worker")
            .await
            .unwrap()
            .unwrap();
        application
            .execute_remote_job(worker, ActionCancellation::new())
            .await
            .unwrap();
        let current = application
            .get_uploaded_source(&uploaded.source_id)
            .await
            .unwrap();
        let reviewed = application
            .prepare_source_enrichment(
                caller.clone(),
                PrepareSourceEnrichment {
                    request_id: "backup-review".into(),
                    source_id: current.id.clone(),
                    revision: current.revision,
                },
            )
            .await
            .unwrap();
        let operation = ExecuteSourceEnrichment {
            request_id: "backup-review".into(),
            reviewed: reviewed.clone(),
            confirmed: true,
            rollback_source_revision: None,
        };
        let admitted = application
            .execute_source_enrichment(caller.clone(), operation.clone(), false)
            .await
            .unwrap();
        let worker = application
            .claim_remote_job("backup-epoch", "checkpoint-worker")
            .await
            .unwrap()
            .unwrap();
        let lease = graphrag_db::RemoteJobLease {
            job_id: graphrag_db::parse_record_id(&worker.job_id, Some("processing_job")).unwrap(),
            instance_id: worker.instance_id.clone(),
            service_epoch: worker.service_epoch.clone(),
            worker_token: worker.worker_token.clone(),
        };
        let plan: graphrag_db::SourceEnrichmentPlan =
            serde_json::from_value(reviewed.plan.clone()).unwrap();
        repo.begin_source_entity_enrichment_leased(plan.clone(), Some(&lease))
            .await
            .unwrap();
        repo.checkpoint_source_entity_enrichment_leased(&plan, 0, vec![], Some(&lease))
            .await
            .unwrap();
        let staged = repo.get_source(&current.id).await.unwrap().unwrap();
        assert_eq!(
            staged.metadata["entity_enrichment_v1"]["items"][0]["entities"],
            serde_json::json!([])
        );
        // A second document avoids the primary conversion's serialized lease.
        // Its real completed unchanged capture becomes the lineage the archive
        // must preserve while the primary checkpoint remains resumable.
        let lineage_content = "# Lineage\n\nA separate durable capture.".to_string();
        let lineage_upload = application
            .upload_source(
                caller.clone(),
                UploadSourceRequest {
                    request_id: "backup-lineage-upload".into(),
                    document_key: "lineage".into(),
                    content: lineage_content.clone(),
                    title: Some("lineage".into()),
                    provenance: None,
                    extract_entities: false,
                    preserve_unchanged: false,
                    create_only: false,
                    expected_source_revision: None,
                    policy_migration: None,
                },
            )
            .await
            .unwrap();
        let lineage_worker = application
            .claim_remote_job("backup-epoch", "lineage-upload-worker")
            .await
            .unwrap()
            .unwrap();
        application
            .execute_remote_job(lineage_worker, ActionCancellation::new())
            .await
            .unwrap();
        let lineage_source = application
            .get_uploaded_source(&lineage_upload.source_id)
            .await
            .unwrap();
        let lineage_reviewed = application
            .prepare_source_enrichment(
                caller.clone(),
                PrepareSourceEnrichment {
                    request_id: "backup-lineage-review".into(),
                    source_id: lineage_source.id.clone(),
                    revision: lineage_source.revision,
                },
            )
            .await
            .unwrap();
        let lineage_operation = ExecuteSourceEnrichment {
            request_id: "backup-lineage-review".into(),
            reviewed: lineage_reviewed,
            confirmed: true,
            rollback_source_revision: None,
        };
        let _lineage_conversion = application
            .execute_source_enrichment(caller.clone(), lineage_operation.clone(), false)
            .await
            .unwrap();
        let lineage_worker = application
            .claim_remote_job("backup-epoch", "lineage-conversion-worker")
            .await
            .unwrap()
            .unwrap();
        application
            .execute_remote_job(lineage_worker, ActionCancellation::new())
            .await
            .unwrap();
        let lineage_unchanged = application
            .upload_source(
                caller.clone(),
                UploadSourceRequest {
                    request_id: "backup-lineage-unchanged".into(),
                    document_key: "lineage".into(),
                    content: lineage_content,
                    title: Some("lineage".into()),
                    provenance: None,
                    extract_entities: true,
                    preserve_unchanged: false,
                    create_only: false,
                    expected_source_revision: None,
                    policy_migration: None,
                },
            )
            .await
            .unwrap();
        let lineage_worker = application
            .claim_remote_job("backup-epoch", "lineage-unchanged-worker")
            .await
            .unwrap()
            .unwrap();
        application
            .execute_remote_job(lineage_worker, ActionCancellation::new())
            .await
            .unwrap();
        assert_eq!(
            application
                .get_remote_job(caller.clone(), &lineage_unchanged.job_id)
                .await
                .unwrap()
                .result
                .unwrap()["action"],
            "unchanged"
        );
        let lineage_staged = repo.get_source(&lineage_source.id).await.unwrap().unwrap();
        assert_eq!(
            lineage_staged.metadata["entity_enrichment_v1"]["current_origin"],
            lineage_staged.metadata["remote_upload"]
        );
        let notes_before = repo.portable_records_page("note", 0, 200).await.unwrap();
        // An unrelated real pending reviewed proposal and receipt must survive.
        let a = repo
            .create_note(Note::new("Fictional premise"))
            .await
            .unwrap();
        let b = repo
            .create_note(Note::new("Fictional evidence"))
            .await
            .unwrap();
        let ai = record_id_to_string(a.id.as_ref().unwrap());
        let bi = record_id_to_string(b.id.as_ref().unwrap());
        let ar = repo.inspect_record(&ai, 0).await.unwrap();
        let br = repo.inspect_record(&bi, 0).await.unwrap();
        application
            .propose_endpoint_remote(
                caller.clone(),
                RemoteEndpointProposalRequest {
                    request_id: "backup-proposal".into(),
                    from: EndpointProposalEvidence {
                        id: ai,
                        revision: ar.revision,
                        quote: ar.content,
                    },
                    to: EndpointProposalEvidence {
                        id: bi,
                        revision: br.revision,
                        quote: br.content,
                    },
                    relationship: EndpointRelationship::Supports,
                    rationale: "Fictional explicit evidence".into(),
                    assessment: None,
                    confirmed: true,
                },
            )
            .await
            .unwrap();
        let vectorless_archive = temp.path().join("schema23-vectorless-archive");
        let vectorless_summary = create_backup(&repo, &vectorless_archive, false)
            .await
            .unwrap();
        assert_eq!(
            vectorless_summary.schema_version,
            migrations::latest_version()
        );
        assert!(!vectorless_summary.includes_embeddings);
        assert_eq!(
            vectorless_summary,
            verify_backup(&vectorless_archive).unwrap()
        );
        let vectorless_target = temp.path().join("restored-vectorless");
        restore_backup(&vectorless_archive, &vectorless_target, false)
            .await
            .unwrap();
        let vectorless = Repository::new(init_persistent(&vectorless_target).await.unwrap());
        let vectorless_source = vectorless
            .get_source(&lineage_source.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            vectorless_source.metadata["entity_enrichment_v1"]["current_origin"],
            lineage_staged.metadata["entity_enrichment_v1"]["current_origin"]
        );
        assert!(
            vectorless
                .get_remote_upload_job_status("backup-owner", &admitted.job_id)
                .await
                .unwrap()
                .unwrap()
                .enrichment
                == Some(true)
        );
        drop(vectorless);
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let archive = temp.path().join("schema23-archive");
        let summary = create_backup(&repo, &archive, true).await.unwrap();
        assert_eq!(summary.schema_version, migrations::latest_version());
        assert!(summary.includes_embeddings);
        assert_eq!(summary, verify_backup(&archive).unwrap());
        assert_eq!(summary.record_counts.get("proposed_edge"), Some(&1));
        assert!(summary.record_counts["remote_mutation_receipt"] >= 2);
        let target = temp.path().join("restored");
        restore_backup(&archive, &target, false).await.unwrap();
        let restored = Repository::new(init_persistent(&target).await.unwrap());
        let restored_source = restored.get_source(&current.id).await.unwrap().unwrap();
        assert_eq!(
            serde_json::to_value(&restored_source).unwrap(),
            serde_json::to_value(&staged).unwrap()
        );
        assert!(
            restored
                .get_remote_upload_job_status("backup-owner", &admitted.job_id)
                .await
                .unwrap()
                .unwrap()
                .enrichment
                == Some(true)
        );
        let restored_lineage = restored
            .get_source(&lineage_source.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(&restored_lineage).unwrap(),
            serde_json::to_value(&lineage_staged).unwrap()
        );
        let restored_notes = restored
            .portable_records_page("note", 0, 200)
            .await
            .unwrap();
        for note in notes_before {
            assert!(restored_notes.contains(&note));
        }
        assert_eq!(
            restored
                .portable_records_page("proposed_edge", 0, 20)
                .await
                .unwrap(),
            repo.portable_records_page("proposed_edge", 0, 20)
                .await
                .unwrap()
        );
        drop(restored);
        // A separate OS process reopens the persisted restored checkpoint and exits.
        let child_path = target.clone();
        let child = tokio::task::spawn_blocking(move || {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "backup::tests::schema23_recovery_subprocess_worker",
                    "--ignored",
                    "--nocapture",
                ])
                .env_clear()
                .env("GRAPHRAG_SYNTHETIC_RESTART_DB", &child_path)
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert!(
            child.status.success(),
            "child recovery stdout={} stderr={}",
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        let restored_db = init_persistent(&target).await.unwrap();
        let reopened = Repository::new(restored_db.clone());
        let recovery = app(&reopened);
        assert!(recovery
            .execute_remote_job(worker, ActionCancellation::new())
            .await
            .is_err());
        assert_eq!(
            recovery
                .get_remote_job(caller.clone(), &admitted.job_id)
                .await
                .unwrap()
                .status,
            "completed"
        );
        let promoted = recovery.get_uploaded_source(&current.id).await.unwrap();
        assert_eq!(promoted.extraction_policy_current, Some(true));
        assert_eq!(promoted.graph_policy_epoch, 1);
        assert!(promoted.reviewed_enrichment_v1.is_some());
        let promoted_source = reopened.get_source(&current.id).await.unwrap().unwrap();
        assert!(
            recovery
                .execute_source_enrichment(caller.clone(), operation.clone(), false)
                .await
                .unwrap()
                .replayed
        );
        // Construct a genuine schema22 archive from the recovered fixture:
        // its enrichment input is deliberately gone, while the immutable
        // journal receipt remains the only authority for its job family.
        let legacy_fixture_db = migrations::test_support::init_memory_at_version(22)
            .await
            .unwrap();
        migrations::test_support::copy_fixture_records(&restored_db, &legacy_fixture_db)
            .await
            .unwrap();
        let legacy_fixture = Repository::new(legacy_fixture_db.clone());
        assert_eq!(
            migrations::current_version(&legacy_fixture_db)
                .await
                .unwrap(),
            22
        );
        let original_job =
            graphrag_db::parse_record_id(&admitted.job_id, Some("processing_job")).unwrap();
        legacy_fixture_db
            .query("UPDATE $job UNSET remote_input.enrichment;")
            .bind(("job", original_job))
            .await
            .unwrap()
            .check()
            .unwrap();
        let legacy_jobs = legacy_fixture
            .portable_records_page("processing_job", 0, 100)
            .await
            .unwrap();
        assert!(!legacy_jobs.is_empty());
        assert!(legacy_jobs.iter().all(|job| job
            .get("remote_enrichment_job")
            .is_none_or(serde_json::Value::is_null)));
        let legacy_archive = temp.path().join("schema22-archive");
        create_backup(&legacy_fixture, &legacy_archive, true)
            .await
            .unwrap();
        let mut legacy_manifest = read_manifest(&legacy_archive).unwrap();
        legacy_manifest.schema_version = migrations::current_version(&legacy_fixture_db)
            .await
            .unwrap();
        // Valid archives need not retain exporter table order. Put every
        // markerless job before its receipt, including the damaged conversion.
        let legacy_payload = legacy_archive.join(&legacy_manifest.payload.path);
        let original = std::fs::read_to_string(&legacy_payload).unwrap();
        let mut lines: Vec<_> = original
            .lines()
            .map(|line| {
                let record: PortableRecord = serde_json::from_str(line).unwrap();
                (record.table == "processing_job", line)
            })
            .collect();
        lines.sort_by_key(|(processing_job, _)| !processing_job);
        let mut reordered = String::with_capacity(original.len());
        for (_, line) in lines {
            reordered.push_str(line);
            reordered.push('\n');
        }
        std::fs::write(&legacy_payload, &reordered).unwrap();
        legacy_manifest.payload.bytes = reordered.len() as u64;
        legacy_manifest.payload.sha256 = format!("{:x}", Sha256::digest(reordered.as_bytes()));
        std::fs::remove_file(legacy_archive.join(MANIFEST_FILE)).unwrap();
        write_manifest(&legacy_archive.join(MANIFEST_FILE), &legacy_manifest).unwrap();
        assert_eq!(verify_backup(&legacy_archive).unwrap().schema_version, 22);
        drop(legacy_fixture);
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let legacy_target = temp.path().join("restored-schema22");
        restore_backup(&legacy_archive, &legacy_target, false)
            .await
            .unwrap();
        let legacy = Repository::new(init_persistent(&legacy_target).await.unwrap());
        assert_eq!(
            serde_json::to_value(legacy.get_source(&current.id).await.unwrap().unwrap()).unwrap(),
            serde_json::to_value(&promoted_source).unwrap()
        );
        assert_eq!(
            serde_json::to_value(
                legacy
                    .get_source(&lineage_source.id)
                    .await
                    .unwrap()
                    .unwrap(),
            )
            .unwrap(),
            serde_json::to_value(&lineage_staged).unwrap()
        );
        assert!(legacy
            .get_remote_upload_job("backup-owner", &uploaded.job_id)
            .await
            .unwrap()
            .is_some());
        assert!(
            legacy
                .get_remote_upload_job_status("backup-owner", &admitted.job_id)
                .await
                .unwrap()
                .unwrap()
                .enrichment
                == Some(true)
        );
        assert!(legacy
            .get_remote_upload_job("backup-owner", &admitted.job_id)
            .await
            .is_err());
        assert!(!legacy
            .list_remote_upload_job_statuses("backup-owner", 100, false)
            .await
            .unwrap()
            .iter()
            .any(|job| {
                job.job
                    .id
                    .as_ref()
                    .is_some_and(|id| record_id_to_string(id) == admitted.job_id)
            }));
        let restored_lineage = recovery
            .get_uploaded_source(&lineage_source.id)
            .await
            .unwrap();
        assert!(restored_lineage.extract_entities);
        assert!(restored_lineage.reviewed_enrichment_v1.is_some());
        let second = temp.path().join("promoted-archive");
        create_backup(&reopened, &second, true).await.unwrap();
        verify_backup(&second).unwrap();
        let mut rollback = operation;
        rollback.request_id = "backup-rollback".into();
        rollback.rollback_source_revision = Some(promoted.revision.clone());
        let rollback = recovery
            .execute_source_enrichment(caller.clone(), rollback, true)
            .await
            .unwrap();
        let worker = recovery
            .claim_remote_job("restart-epoch", "rollback-worker")
            .await
            .unwrap()
            .unwrap();
        recovery
            .execute_remote_job(worker, ActionCancellation::new())
            .await
            .unwrap();
        assert_eq!(
            recovery
                .get_remote_job(caller.clone(), &rollback.job_id)
                .await
                .unwrap()
                .status,
            "completed"
        );
        let rolled = recovery.get_uploaded_source(&current.id).await.unwrap();
        assert!(!rolled.extract_entities);
        assert_eq!(rolled.graph_policy_epoch, 2);
        assert_eq!(
            rolled.reviewed_enrichment_v1.unwrap()["operation"],
            "rollback"
        );
        let mut lineage_rollback = lineage_operation;
        lineage_rollback.request_id = "backup-lineage-rollback".into();
        lineage_rollback.rollback_source_revision = Some(restored_lineage.revision);
        let lineage_rollback = recovery
            .execute_source_enrichment(caller.clone(), lineage_rollback, true)
            .await
            .unwrap();
        let lineage_worker = recovery
            .claim_remote_job("restart-epoch", "lineage-rollback-worker")
            .await
            .unwrap()
            .unwrap();
        recovery
            .execute_remote_job(lineage_worker, ActionCancellation::new())
            .await
            .unwrap();
        assert_eq!(
            recovery
                .get_remote_job(caller.clone(), &lineage_rollback.job_id)
                .await
                .unwrap()
                .status,
            "completed"
        );
        assert!(
            !recovery
                .get_uploaded_source(&lineage_source.id)
                .await
                .unwrap()
                .extract_entities
        );
        let original_job =
            graphrag_db::parse_record_id(&admitted.job_id, Some("processing_job")).unwrap();
        assert!(restored_db
            .query("UPDATE $job SET remote_enrichment_job = false")
            .bind(("job", original_job.clone()))
            .await
            .unwrap()
            .check()
            .is_err());
        restored_db
            .query("UPDATE $job SET remote_input.enrichment = NONE")
            .bind(("job", original_job))
            .await
            .unwrap()
            .check()
            .unwrap();
        let status = recovery
            .get_remote_job(caller.clone(), &admitted.job_id)
            .await
            .unwrap();
        assert_eq!(status.job_type, "remote_enrichment");
        assert!(recovery
            .list_remote_jobs(caller, 10, true)
            .await
            .unwrap()
            .jobs
            .iter()
            .any(|job| job.id == admitted.job_id && job.job_type == "remote_enrichment"));
        assert!(!reopened
            .list_remote_upload_job_statuses("backup-owner", 100, false)
            .await
            .unwrap()
            .iter()
            .any(|job| {
                job.job
                    .id
                    .as_ref()
                    .is_some_and(|id| record_id_to_string(id) == admitted.job_id)
            }));
        assert!(reopened
            .get_remote_upload_job("backup-owner", &admitted.job_id)
            .await
            .is_err());
    }
    #[test]
    #[ignore = "subprocess helper invoked only by schema23 reviewed backup qualification"]
    fn schema23_recovery_subprocess_worker() {
        let path = std::env::var_os("GRAPHRAG_SYNTHETIC_RESTART_DB")
            .expect("synthetic test-only database path required");
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            use graphrag_agents::{
                DeterministicEmbedder, FixtureEntityExtractor, LibrarianRuntimeConfig, SearchAgent,
            };
            use graphrag_application::*;
            use std::sync::Arc;
            // Dropping the SDK client signals an asynchronous router shutdown.
            // Wait for that lock handoff, not an assumed scheduling delay.
            let db = tokio::time::timeout(std::time::Duration::from_secs(30), async {
                loop {
                    match init_persistent(PathBuf::from(&path)).await {
                        Ok(db) => break db,
                        Err(graphrag_db::DbError::DatabaseBusy(_)) => {
                            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                        }
                        Err(error) => panic!("recovery database open failed: {error}"),
                    }
                }
            })
            .await
            .expect("parent SDK shutdown must release the recovery database within 30 seconds");
            let repo = Repository::new(db);
            let embed =
                Arc::new(DeterministicEmbedder::default().with_identity("fixture", "model"));
            let app = EmbeddedApplication::new(
                repo.clone(),
                SearchAgent::new(repo.clone(), embed.clone()),
                embed,
                Arc::new(FixtureEntityExtractor::default()),
                LibrarianRuntimeConfig {
                    min_chunk_size: 1,
                    target_chunk_size: 80,
                    max_chunk_size: 120,
                    skip_entity_extraction: true,
                    ..Default::default()
                },
            );
            app.reconcile_remote_jobs("restart-epoch").await.unwrap();
            let worker = app
                .claim_remote_job("restart-epoch", "restart-worker")
                .await
                .unwrap()
                .unwrap();
            app.execute_remote_job(worker, ActionCancellation::new())
                .await
                .unwrap();
        });
    }
}
