use std::error::Error;
use std::fs;
use std::path::PathBuf;

use super::try_discover_registered_store_dirs;
use crate::rules::RuleStoreError;

/// A home whose registry holds `body`, or has no registry at all.
fn home_with(body: Option<&str>) -> Result<tempfile::TempDir, Box<dyn Error>> {
    let home = tempfile::tempdir()?;
    if let Some(body) = body {
        fs::create_dir_all(home.path().join(".vestige"))?;
        fs::write(home.path().join(".vestige/stores.json"), body)?;
    }
    Ok(home)
}

#[test]
fn only_a_missing_registry_names_no_stores_without_an_error() -> Result<(), Box<dyn Error>> {
    let missing = home_with(None)?;
    let dirs = try_discover_registered_store_dirs(missing.path()).map_err(|e| e.error)?;
    assert_eq!(dirs, Vec::<PathBuf>::new());

    for body in [
        "",
        "{not json",
        "{}",
        r#"{"stores":"all"}"#,
        r#"{"stores":[{"name":"x"}]}"#,
        "[7]",
    ] {
        let home = home_with(Some(body))?;
        let broken = try_discover_registered_store_dirs(home.path());
        assert!(
            matches!(&broken, Err(b) if matches!(b.error, RuleStoreError::CorruptJson(_))),
            "`{body}` gave {broken:?}"
        );
    }
    Ok(())
}

#[test]
fn a_registry_that_cannot_be_read_is_an_error() -> Result<(), Box<dyn Error>> {
    let home = home_with(None)?;
    fs::create_dir_all(home.path().join(".vestige/stores.json"))?;
    let broken = try_discover_registered_store_dirs(home.path());
    assert!(
        matches!(&broken, Err(b) if matches!(b.error, RuleStoreError::IoError(_))),
        "{broken:?}"
    );
    Ok(())
}

#[test]
fn a_bad_entry_keeps_the_stores_that_do_resolve() -> Result<(), Box<dyn Error>> {
    let store = tempfile::tempdir()?;
    let body = serde_json::json!({"stores": [{"name": "x"}, {"path": store.path()}]}).to_string();
    let home = home_with(Some(&body))?;
    let Err(broken) = try_discover_registered_store_dirs(home.path()) else {
        return Err("an entry with no path was accepted".into());
    };
    assert_eq!(broken.dirs, vec![store.path().to_path_buf()]);
    Ok(())
}
