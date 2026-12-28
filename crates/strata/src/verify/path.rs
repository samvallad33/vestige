//! Read-only directory verification dispatcher across segment, live-store, and kernel/gate layouts.

use std::path::Path;

use super::report::{PathReport, path_failure, path_from};
use super::store::verify_store;
use super::{live, migration, pin, readonly};

/// Verify `dir` without writing, auto-detecting segment, live-store, or kernel/gate layouts.
pub fn verify_path(dir: &Path) -> PathReport {
    if !dir.exists() {
        return path_failure(format!("path does not exist: {}", dir.display()));
    }
    if readonly::dir_has_segments(dir) {
        return verify_segment_dir(dir);
    }
    if live::is_live_store(dir) {
        let mut report = verify_segment_dir(&dir.join("log"));
        let meta_failures = live::store_meta_failures(dir);
        if !meta_failures.is_empty() {
            report.ok = false;
            let mut value: serde_json::Value = match serde_json::from_str(&report.json) {
                Ok(v) => v,
                Err(_) => serde_json::json!({ "ok": false, "failures": meta_failures }),
            };
            if let Some(obj) = value.as_object_mut() {
                obj.insert("ok".into(), serde_json::Value::Bool(false));
                if let Some(listed) = obj
                    .entry("failures")
                    .or_insert_with(|| serde_json::Value::Array(Vec::new()))
                    .as_array_mut()
                {
                    listed.extend(meta_failures.iter().cloned().map(serde_json::Value::String));
                }
            }
            #[expect(
                clippy::expect_used,
                reason = "serializing fixed VerifyReport JSON schema cannot fail"
            )]
            let json = serde_json::to_string_pretty(&value).expect("verify report serializes");
            report.json = json;
            report.failures.extend(meta_failures);
        }
        return report;
    }
    let nested_log = dir.join("log");
    if readonly::dir_has_segments(&nested_log) {
        return verify_segment_dir(&nested_log);
    }
    let report = verify_store(dir);
    let failures = report.failures.iter().map(ToString::to_string).collect();
    let key = pin::KeyUse {
        fingerprint: String::new(),
        pin: "none",
        note: "kernel/gate layout has no strata receipt key".into(),
    };
    path_from(report.ok(), &report, failures, key)
}

fn verify_segment_dir(dir: &Path) -> PathReport {
    let scan = match readonly::scan_log(dir) {
        Ok(scan) => scan,
        Err(err) => return path_failure(err),
    };
    if scan
        .frames
        .iter()
        .any(|frame| frame.kind == strata::migrate::records::KIND_MIGRATION_RECEIPT)
    {
        return match migration::verify_migrated_log(dir) {
            Ok(report) => {
                let failures = report.failures.clone();
                path_from(report.ok, &report, failures, receipt_key(dir, &scan))
            }
            Err(err) => path_failure(err),
        };
    }
    let report = live::LiveVerifyReport {
        ok: true,
        frames_total: scan.frames.len() as u64,
        segments: scan.segments,
        failures: Vec::new(),
    };
    path_from(
        true,
        &report,
        Vec::new(),
        pin::segment_only_with_pin(&scan.segment_key, scan.key_pin_source),
    )
}

fn receipt_key(dir: &Path, scan: &readonly::Scan) -> pin::KeyUse {
    let Some(embedded) = embedded_receipt_key(&scan.frames) else {
        return pin::segment_only_with_pin(&scan.segment_key, scan.key_pin_source);
    };
    pin::require_receipt_pin(dir, &embedded).unwrap_or_else(|err| {
        let pinned = pin::pinned_fingerprint(dir);
        let pin_name = if pinned.is_some() {
            "receipt-signing.key"
        } else {
            "none"
        };
        pin::KeyUse {
            fingerprint: pinned.unwrap_or_else(|| pin::fingerprint(&scan.segment_key)),
            pin: pin_name,
            note: err,
        }
    })
}

fn embedded_receipt_key(frames: &[readonly::ScannedFrame]) -> Option<[u8; 32]> {
    use strata::migrate::records::{KIND_MIGRATION_RECEIPT, decode_receipt};
    let frame = frames
        .iter()
        .rfind(|frame| frame.kind == KIND_MIGRATION_RECEIPT)?;
    decode_receipt(&frame.payload)
        .ok()
        .map(|receipt| receipt.verifying_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_receipt_key_returns_none_without_valid_receipt() {
        assert_eq!(embedded_receipt_key(&[]), None);
        let bad = readonly::ScannedFrame {
            kind: crate::migrate::records::KIND_MIGRATION_RECEIPT,
            payload: Vec::new(),
        };
        assert_eq!(embedded_receipt_key(&[bad]), None);
    }

    #[test]
    fn verify_path_accepts_clean_live_store_and_rejects_bad_meta() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path().join("store");
        {
            let mut store = crate::store::StrataStore::open(&dir).expect("open store");
            store.seal_checkpoint().expect("seal checkpoint");
        }
        let clean = verify_path(&dir);
        assert!(clean.ok, "clean live store must pass: {}", clean.json);
        assert_eq!(clean.failures, [] as [std::string::String; 0]);

        std::fs::write(dir.join("store.meta"), b"BADMAGIC").expect("corrupt store.meta");
        let bad = verify_path(&dir);
        assert!(!bad.ok, "corrupt store.meta must fail: {}", bad.json);
        assert!(
            bad.failures
                .iter()
                .any(|f| f.contains("store.meta magic is not STRSTME1"))
        );
    }
}
