use std::collections::BTreeSet;
use std::path::Path;

const BLOCKED_MANIFESTS: &[&str] = &[
    "cargo.toml",
    "cargo.lock",
    "package.json",
    "pnpm-lock.yaml",
    "pyproject.toml",
    "uv.lock",
    "build.rs",
];

const RUST_ATTR_VETOES: &[&str] = &[
    "#[cfg(",
    "#[cfg_attr(",
    "#[repr(",
    "#[no_mangle]",
    "#[unsafe(no_mangle)]",
    "#[should_panic",
    "#[export_name",
    "#[link_section",
    "#[used]",
    "#[proc_macro",
    "#[derive(",
    concat!("#[", "allow(dead_code"),
    "#[expect(dead_code",
];

const LOAD_BEARING_TOKENS: &[&str] = &[
    "unsafe",
    "mutex",
    "rwlock",
    "atomic",
    "ordering::",
    "retry",
    "backoff",
    "sleep",
    "jitter",
    "auth",
    "permission",
    "verify",
    "bounds",
    "overflow",
    "checked_",
    "saturating_",
    "safety:",
];

const DIRECTIVE_PREFIXES: &[&str] = &[
    "// safety:",
    "// eslint-",
    "// @ts-",
    "//@ts-",
    "// clippy",
    "// rustfmt",
    "# noqa",
    "# type:",
    "# pragma:",
    "# pylint:",
    "# mypy:",
    "/* eslint-",
];

pub fn is_manifest_or_build_file(rel_path: &str) -> bool {
    let lower = rel_path.replace('\\', "/").to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    BLOCKED_MANIFESTS.contains(&name)
}

pub fn is_directive_or_license_comment(comment: &str) -> bool {
    let trimmed = comment.trim().to_ascii_lowercase();
    if trimmed.starts_with("///") || trimmed.starts_with("//!") || trimmed.starts_with("/**") {
        return true;
    }
    if DIRECTIVE_PREFIXES.iter().any(|p| trimmed.starts_with(p)) {
        return true;
    }
    trimmed.contains("copyright")
        || trimmed.contains("spdx-license-identifier")
        || trimmed.contains("licensed under")
        || trimmed.contains("all rights reserved")
}

pub fn has_causal_or_safety_token(comment: &str) -> bool {
    let lower = comment.to_ascii_lowercase();
    if lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("todo")
        || lower.contains("fixme")
        || lower.contains("hack")
        || lower.contains("note:")
        || lower.contains("safety")
        || lower.contains("because")
        || lower.contains("why")
        || lower.contains("workaround")
        || lower.contains("invariant")
    {
        return true;
    }
    // Issue IDs like #123 or GH-123
    let bytes = lower.as_bytes();
    for (idx, b) in bytes.iter().enumerate() {
        if *b == b'#' && bytes.get(idx + 1).is_some_and(u8::is_ascii_digit) {
            return true;
        }
    }
    false
}

pub fn is_load_bearing_code(snippet: &str) -> bool {
    let lower = snippet.to_ascii_lowercase();
    LOAD_BEARING_TOKENS.iter().any(|t| lower.contains(t))
}

pub fn has_rust_blindspot_attr(item_text: &str, is_lib_crate: bool) -> bool {
    let lower = item_text.to_ascii_lowercase();
    if RUST_ATTR_VETOES.iter().any(|p| lower.contains(p)) {
        return true;
    }
    if lower.contains("extern \"c\"") || lower.contains("extern \"system\"") {
        return true;
    }
    if is_lib_crate
        && (lower.trim_start().starts_with("pub fn ")
            || lower.trim_start().starts_with("pub struct ")
            || lower.trim_start().starts_with("pub enum ")
            || lower.trim_start().starts_with("pub trait ")
            || lower.trim_start().starts_with("pub const ")
            || lower.trim_start().starts_with("pub static "))
    {
        return true;
    }
    false
}

pub fn has_ts_blindspot(rel_path: &str, source: &str) -> bool {
    let lower_path = rel_path.replace('\\', "/").to_ascii_lowercase();
    if lower_path.ends_with("/index.ts")
        || lower_path.ends_with("/index.js")
        || lower_path == "index.ts"
        || lower_path == "index.js"
    {
        return true;
    }
    source.contains("Reflect.")
        || source.contains("eval(")
        || source.contains("import(`")
        || source.contains("require(`")
        || source.contains("export * from")
}

pub fn has_python_blindspot(item_text: &str) -> bool {
    let trimmed = item_text.trim_start();
    trimmed.starts_with('@')
        || trimmed.contains("__getattr__")
        || trimmed.contains("__getattribute__")
        || trimmed.contains("__all__")
}

pub fn is_symbol_session_created(symbol: &str, created: &BTreeSet<String>) -> bool {
    !symbol.is_empty() && created.contains(symbol)
}

/// SCARF string-grep floor: returns true if `ident` appears inside any quoted string literal
/// in `repo_root` source files.
pub fn scarf_ident_in_string_literal(ident: &str, source: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let single = format!("'{ident}'");
    let double = format!("\"{ident}\"");
    source.contains(&single) || source.contains(&double)
}

pub fn is_protected_file_for_ablation(
    repo_root: &Path,
    rel_path: &str,
    strata_guarded_paths: &BTreeSet<String>,
) -> Option<&'static str> {
    if is_manifest_or_build_file(rel_path) {
        return Some("manifest_or_build_rs_protected");
    }
    let norm = rel_path.replace('\\', "/");
    if strata_guarded_paths.contains(&norm) {
        return Some("strata_chesterton_fence");
    }
    let full = repo_root.join(&norm);
    if !full.is_file() {
        return Some("missing_file");
    }
    None
}
