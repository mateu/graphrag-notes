//! Safety copy for the one-way conversion of a SurrealDB 3 (RocksDB) store.

use std::path::{Path, PathBuf};

use crate::{DbError, Result};

/// Left by SurrealKV while it converts a store, and removed when it finishes.
const MIGRATION_MARKER: &str = "MIGRATING_ROCKSDB";

/// Whether `path` holds a RocksDB store whose conversion has not started.
///
/// An interrupted conversion is excluded: its files are partly moved, so a copy
/// would be useless and could displace the good backup. SurrealKV resumes it.
pub(crate) fn is_legacy_store(path: &Path) -> bool {
    !path.join(MIGRATION_MARKER).exists()
        && path.join("CURRENT").is_file()
        && std::fs::read_dir(path).is_ok_and(|entries| {
            entries
                .flatten()
                .any(|entry| entry.file_name().to_string_lossy().starts_with("MANIFEST-"))
        })
}

/// Copy the store to `<path>.surrealdb-3-backup`. An existing backup is never
/// overwritten: it may be the only good copy.
pub(crate) fn back_up_legacy_store(path: &Path) -> Result<PathBuf> {
    let failed = |error: std::io::Error| {
        DbError::Connection(format!(
            "back up {} before upgrade: {error}",
            path.display()
        ))
    };
    let source = std::fs::canonicalize(path).map_err(failed)?;
    // Keep a running older build, or a second upgrade, out while copying. This
    // POSIX lock is lost as soon as this process closes any descriptor of LOCK,
    // so the copy below must skip that file. RocksDB recreates it.
    let _lock = surrealkv_compat_rocksdb::lock_directory(&source).map_err(|error| match error {
        surrealkv_compat_rocksdb::Error::InUse(_) => {
            DbError::DatabaseBusy(path.display().to_string())
        }
        error => DbError::Connection(format!("lock {} before upgrade: {error}", path.display())),
    })?;
    let with_suffix = |suffix: &str| {
        let mut name = source.clone().into_os_string();
        name.push(suffix);
        PathBuf::from(name)
    };
    let backup = with_suffix(".surrealdb-3-backup");
    if backup.exists() {
        return Err(DbError::Connection(format!(
            "backup {} already exists; move it away before upgrading",
            backup.display()
        )));
    }
    // Copy under a temporary name, so an interrupted copy is never mistaken
    // for a complete backup.
    let partial = with_suffix(".surrealdb-3-backup.partial");
    if partial.exists() {
        std::fs::remove_dir_all(&partial).map_err(failed)?;
    }
    std::fs::create_dir(&partial).map_err(failed)?;
    let permissions = std::fs::metadata(&source).map_err(failed)?.permissions();
    std::fs::set_permissions(&partial, permissions).map_err(failed)?;
    // A RocksDB store is one flat directory of regular files.
    for entry in std::fs::read_dir(&source).map_err(failed)? {
        let entry = entry.map_err(failed)?;
        if entry.file_name() != "LOCK" && entry.file_type().map_err(failed)?.is_file() {
            std::fs::copy(entry.path(), partial.join(entry.file_name())).map_err(failed)?;
        }
    }
    crate::sync_staged_store(&partial).map_err(failed)?;
    std::fs::rename(&partial, &backup).map_err(failed)?;
    Ok(backup)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_store_is_copied_once_and_never_overwritten() {
        let temp = tempfile::tempdir().unwrap();
        let store = temp.path().join("store");
        std::fs::create_dir(&store).unwrap();
        assert!(!is_legacy_store(&store));
        std::fs::write(store.join("CURRENT"), b"MANIFEST-000001\n").unwrap();
        std::fs::write(store.join("MANIFEST-000001"), b"fixture").unwrap();
        assert!(is_legacy_store(&store));

        let backup = back_up_legacy_store(&store).unwrap();
        assert!(is_legacy_store(&backup));
        assert_eq!(
            std::fs::read(backup.join("MANIFEST-000001")).unwrap(),
            b"fixture"
        );
        assert!(!backup.join("LOCK").exists());
        assert!(back_up_legacy_store(&store).is_err());

        // An interrupted conversion resumes without touching the good backup.
        std::fs::write(store.join(MIGRATION_MARKER), b"").unwrap();
        assert!(!is_legacy_store(&store));
    }

    #[tokio::test]
    async fn legacy_store_is_refused_and_left_untouched_without_opt_in() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("CURRENT"), b"MANIFEST-000001\n").unwrap();
        std::fs::write(temp.path().join("MANIFEST-000001"), b"fixture").unwrap();
        let error = crate::init_persistent(temp.path()).await.err().unwrap();
        assert!(matches!(error, DbError::LegacyStore(_)), "{error}");
        assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 2);
    }
}
