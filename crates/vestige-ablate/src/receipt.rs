use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strata::proof::dsse::{self, Envelope, INTOTO_PAYLOAD_TYPE};
use strata::proof::statement::{STATEMENT_TYPE, Subject};

use crate::atomic::dual_digest;

pub const ABLATION_PREDICATE_TYPE: &str = "https://vestige.dev/attestations/ablation-receipt/v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocMetrics {
    pub before_added: usize,
    pub before_deleted: usize,
    pub after_added: usize,
    pub after_deleted: usize,
    pub delta: isize,
    pub code_only_delta: isize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AstNodeMetrics {
    pub before: usize,
    pub after: usize,
    pub delta: isize,
    pub by_kind: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CognitiveMetrics {
    pub before: usize,
    pub after: usize,
    pub delta: isize,
    pub max_fn_before: usize,
    pub max_fn_after: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrunedHunkReceipt {
    pub hunk_id: String,
    pub file: String,
    pub line_range: (usize, usize),
    pub category: String,
    pub oracle_reverted_pass: bool,
    pub ast_delta: isize,
    pub cognitive_delta: isize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TestOracleProof {
    pub command: String,
    pub before_pass_hash: String,
    pub after_pass_hash: String,
    pub test_suite_tree_unchanged: bool,
    pub exit_code_before: Option<i32>,
    pub exit_code_after: Option<i32>,
    pub duration_ms_before: u64,
    pub duration_ms_after: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UndoReceiptRef {
    pub snapshot_id: String,
    pub restore_command: String,
    pub pre_ablation_tree_digest: String,
    pub inverse_patch_digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblationMetrics {
    pub loc: LocMetrics,
    pub ast_nodes: AstNodeMetrics,
    pub cognitive_complexity: CognitiveMetrics,
    pub hunks_pruned: Vec<PrunedHunkReceipt>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblationPredicate {
    pub metrics: AblationMetrics,
    pub test_oracle_proof: TestOracleProof,
    pub undo_snapshot: UndoReceiptRef,
    pub generated_at: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AblationStatement {
    #[serde(rename = "_type")]
    pub kind: String,
    pub subject: Vec<Subject>,
    #[serde(rename = "predicateType")]
    pub predicate_type: String,
    pub predicate: AblationPredicate,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnsignedStatement {
    pub signed: bool,
    pub statement: AblationStatement,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "format", rename_all = "camelCase")]
pub enum ReceiptEnvelope {
    Dsse { envelope: Envelope },
    Unsigned { payload: Box<UnsignedStatement> },
}

pub type DsseSigner<'a> = (&'a str, &'a dyn Fn(&[u8]) -> [u8; 64]);

pub fn build_ablation_statement(
    patch_bytes: &[u8],
    predicate: AblationPredicate,
) -> AblationStatement {
    AblationStatement {
        kind: STATEMENT_TYPE.to_string(),
        subject: vec![Subject {
            name: "post_ablation_patch.diff".to_string(),
            digest: dual_digest(patch_bytes),
        }],
        predicate_type: ABLATION_PREDICATE_TYPE.to_string(),
        predicate,
    }
}

pub fn seal_receipt(
    statement: AblationStatement,
    signer: Option<DsseSigner<'_>>,
) -> Result<ReceiptEnvelope, String> {
    if let Some((keyid, sign_fn)) = signer {
        let body = serde_json::to_vec(&statement)
            .map_err(|e| format!("serialize statement failed: {e}"))?;
        let env = dsse::seal(INTOTO_PAYLOAD_TYPE, &body, keyid, sign_fn);
        Ok(ReceiptEnvelope::Dsse { envelope: env })
    } else {
        Ok(ReceiptEnvelope::Unsigned {
            payload: Box::new(UnsignedStatement {
                signed: false,
                statement,
            }),
        })
    }
}
