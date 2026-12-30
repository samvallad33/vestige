use std::collections::BTreeMap;

use ra_ap_syntax::{Edition, SourceFile, SyntaxKind, SyntaxNode, WalkEvent};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AstStats {
    pub total_nodes: usize,
    pub by_kind: BTreeMap<String, usize>,
    pub cognitive_total: usize,
    pub max_fn_cognitive: usize,
}

pub fn analyze_rust_source(source: &str) -> AstStats {
    let parsed = SourceFile::parse(source, Edition::Edition2024);
    let root = parsed.syntax_node();
    let mut stats = AstStats::default();
    for event in root.preorder() {
        if let WalkEvent::Enter(node) = event {
            stats.total_nodes = stats.total_nodes.saturating_add(1);
            let kind_name = format!("{:?}", node.kind());
            *stats.by_kind.entry(kind_name).or_insert(0) += 1;
            if node.kind() == SyntaxKind::FN {
                let c = fn_cognitive_complexity(&node);
                stats.cognitive_total = stats.cognitive_total.saturating_add(c);
                if c > stats.max_fn_cognitive {
                    stats.max_fn_cognitive = c;
                }
            }
        }
    }
    stats
}

fn fn_cognitive_complexity(fn_node: &SyntaxNode) -> usize {
    let mut score = 0usize;
    let mut nesting = 0usize;
    let mut skip_first_fn = true;
    for event in fn_node.preorder() {
        match event {
            WalkEvent::Enter(node) => {
                if node.kind() == SyntaxKind::FN {
                    if skip_first_fn {
                        skip_first_fn = false;
                        continue;
                    }
                    nesting = nesting.saturating_add(1);
                    continue;
                }
                if is_nesting_control(node.kind()) {
                    score = score.saturating_add(1 + nesting);
                    nesting = nesting.saturating_add(1);
                } else if is_flat_increment(node.kind())
                    || (node.kind() == SyntaxKind::BIN_EXPR && is_bool_logic_op(&node))
                {
                    score = score.saturating_add(1);
                }
            }
            WalkEvent::Leave(node) => {
                if (node.kind() == SyntaxKind::FN && !skip_first_fn)
                    || is_nesting_control(node.kind())
                {
                    nesting = nesting.saturating_sub(1);
                }
            }
        }
    }
    score
}

fn is_nesting_control(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::IF_EXPR
            | SyntaxKind::MATCH_EXPR
            | SyntaxKind::FOR_EXPR
            | SyntaxKind::WHILE_EXPR
            | SyntaxKind::LOOP_EXPR
    )
}

fn is_flat_increment(kind: SyntaxKind) -> bool {
    matches!(kind, SyntaxKind::BREAK_EXPR | SyntaxKind::CONTINUE_EXPR)
}

fn is_bool_logic_op(node: &SyntaxNode) -> bool {
    node.children_with_tokens()
        .any(|el| matches!(el.kind(), SyntaxKind::AMP2 | SyntaxKind::PIPE2))
}
