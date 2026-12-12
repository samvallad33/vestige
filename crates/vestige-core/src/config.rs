//! Vestige configuration file (`vestige.toml`).
//!
//! Phase 2 "Configurable Output" of the adoption roadmap. A small, optional
//! config file lives alongside the SQLite database in the active Vestige data
//! directory (`<data_dir>/vestige.toml`). It lets users tune the default shape
//! of high-traffic MCP responses (detail level, result limit, output profile)
//! without recompiling and without a cloud service.
//!
//! Precedence, from highest to lowest:
//!
//! 1. An explicit MCP call parameter (e.g. `detail_level` on a `search` call).
//! 2. The config file `[defaults]` (and the selected output profile).
//! 3. The built-in default, which preserves the historical behavior so nothing
//!    changes for users who never write a `vestige.toml`.
//!
//! The parser is intentionally a tiny, dependency-free subset of TOML: section
//! headers (`[defaults]`) and `key = value` lines with string or integer
//! values. This keeps the local-first binary lean and avoids pulling a full
//! TOML crate into the dependency tree for a three-key schema. Unknown keys and
//! unknown sections are ignored so the file can grow in future phases without
//! breaking older binaries.

use std::path::{Path, PathBuf};

/// Canonical config file name, resolved inside the active data directory.
pub const CONFIG_FILE: &str = "vestige.toml";

/// Output profiles preset a coherent bundle of detail/field choices.
///
/// `Default` MUST reproduce the pre-Phase-2 behavior exactly so existing users
/// see no change. The other profiles are opt-in presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputProfile {
    /// Smallest responses: brief detail, scores and timestamps suppressed.
    /// Use when context budget matters more than provenance.
    Lean,
    /// Historical behavior. `summary` detail with content + dates. Unchanged.
    #[default]
    Default,
    /// Maximum provenance: `full` detail with every field, score, and timestamp.
    /// Use when reviewing or debugging memory state.
    Audit,
    /// Like `audit` but tuned for larger result sets (higher default limit).
    Research,
}

impl OutputProfile {
    /// Parse a profile name. Returns `None` for unknown names so the caller can
    /// decide whether that is an error (MCP param) or ignorable (config file).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "lean" => Some(Self::Lean),
            "default" => Some(Self::Default),
            "audit" => Some(Self::Audit),
            "research" => Some(Self::Research),
            _ => None,
        }
    }

    /// Canonical lowercase name, suitable for echoing back in responses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Default => "default",
            Self::Audit => "audit",
            Self::Research => "research",
        }
    }

    /// The detail level this profile presets when the user has not set one
    /// explicitly via an MCP param or `[defaults] detail_level`.
    pub fn detail_level(self) -> &'static str {
        match self {
            Self::Lean => "brief",
            Self::Default => "summary",
            Self::Audit | Self::Research => "full",
        }
    }

    /// The result limit this profile presets when the user has not set one
    /// explicitly. `None` means "use the tool's own historical default", which
    /// keeps `default` fully backward-compatible.
    pub fn limit(self) -> Option<i32> {
        match self {
            Self::Lean => Some(5),
            Self::Default | Self::Audit => None,
            Self::Research => Some(25),
        }
    }

    /// Whether scores (combined/keyword/semantic) should be shown by default.
    /// Lean drops them to save tokens; the rest keep whatever the detail level
    /// already includes.
    pub fn show_scores(self) -> bool {
        !matches!(self, Self::Lean)
    }

    /// Whether timestamps should be shown by default. Lean drops them.
    pub fn show_timestamps(self) -> bool {
        !matches!(self, Self::Lean)
    }
}

/// The `[defaults]` table from `vestige.toml`. All fields optional.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputDefaults {
    /// Default detail level (`brief` | `summary` | `full`). Overrides the
    /// profile's preset detail level when set.
    pub detail_level: Option<String>,
    /// Default result limit for high-traffic tools. Overrides the profile's
    /// preset limit when set.
    pub limit: Option<i32>,
    /// Selected output profile. Defaults to `default` (historical behavior).
    pub profile: OutputProfile,
}

/// Parsed `vestige.toml`. Currently only the `[defaults]` table is meaningful;
/// the struct exists so future phases can add tables without churn.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VestigeConfig {
    pub defaults: OutputDefaults,
}

impl VestigeConfig {
    /// Resolve the config path for a given data directory.
    pub fn path_for_data_dir(data_dir: &Path) -> PathBuf {
        data_dir.join(CONFIG_FILE)
    }

    /// Largest `vestige.toml` that will be read (1 MiB). Anything bigger is
    /// treated as corrupt and ignored with a warning.
    pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

    /// Load config from a data directory. A missing or unreadable file yields
    /// the built-in default (never an error) so a fresh install just works.
    /// A present-but-malformed file is parsed leniently: only well-formed lines
    /// are honored.
    pub fn load_from_data_dir(data_dir: &Path) -> Self {
        let path = Self::path_for_data_dir(data_dir);
        // A real vestige.toml is a few hundred bytes. Refuse to slurp a corrupt
        // or runaway file into memory on every startup; defaults are always safe.
        if let Ok(meta) = std::fs::metadata(&path)
            && meta.len() > Self::MAX_CONFIG_BYTES
        {
            tracing::warn!(
                path = %path.display(),
                bytes = meta.len(),
                limit = Self::MAX_CONFIG_BYTES,
                "vestige.toml is implausibly large; ignoring it and using the built-in defaults"
            );
            return Self::default();
        }
        match std::fs::read_to_string(&path) {
            Ok(contents) => Self::parse(&contents),
            Err(_) => Self::default(),
        }
    }

    /// Parse the minimal TOML subset. Lenient by design.
    pub fn parse(contents: &str) -> Self {
        let mut config = Self::default();
        let mut section = String::new();

        for raw in contents.lines() {
            let line = strip_comment(raw).trim();
            if line.is_empty() {
                continue;
            }

            if let Some(name) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                section = name.trim().to_ascii_lowercase();
                continue;
            }

            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim().to_ascii_lowercase();
            let value = unquote(value.trim());

            if section == "defaults" {
                match key.as_str() {
                    "detail_level" => {
                        let v = value.trim().to_ascii_lowercase();
                        if matches!(v.as_str(), "brief" | "summary" | "full") {
                            config.defaults.detail_level = Some(v);
                        }
                    }
                    "limit" => {
                        if let Ok(n) = value.trim().parse::<i32>()
                            && n > 0
                        {
                            config.defaults.limit = Some(n);
                        }
                    }
                    "profile" => {
                        if let Some(p) = OutputProfile::from_name(&value) {
                            config.defaults.profile = p;
                        }
                    }
                    _ => {}
                }
            }
        }

        config
    }

    /// Effective output config after applying the profile, with `[defaults]`
    /// detail_level / limit overriding the profile presets.
    pub fn output(&self) -> OutputConfig {
        let profile = self.defaults.profile;
        OutputConfig {
            profile,
            detail_level: self
                .defaults
                .detail_level
                .clone()
                .unwrap_or_else(|| profile.detail_level().to_string()),
            limit: self.defaults.limit.or_else(|| profile.limit()),
            show_scores: profile.show_scores(),
            show_timestamps: profile.show_timestamps(),
        }
    }
}

/// The resolved, ready-to-apply output configuration handed to MCP tools.
///
/// Tools treat each field as the *fallback* used only when the corresponding
/// explicit MCP call parameter is absent, preserving the precedence
/// `MCP param > config file > built-in default`.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputConfig {
    pub profile: OutputProfile,
    pub detail_level: String,
    pub limit: Option<i32>,
    pub show_scores: bool,
    pub show_timestamps: bool,
}

impl Default for OutputConfig {
    /// The built-in default == the historical behavior == the `default` profile.
    fn default() -> Self {
        VestigeConfig::default().output()
    }
}

impl OutputConfig {
    /// Resolve the detail level to use, given an optional explicit MCP param.
    /// Explicit param always wins (precedence layer 1).
    pub fn resolve_detail_level(&self, explicit: Option<&str>) -> String {
        explicit.map_or_else(|| self.detail_level.clone(), ToString::to_string)
    }

    /// Resolve the limit to use, given an optional explicit MCP param and the
    /// tool's own built-in fallback (used only when neither param nor config
    /// supplies one).
    pub fn resolve_limit(&self, explicit: Option<i32>, builtin_default: i32) -> i32 {
        explicit.or(self.limit).unwrap_or(builtin_default)
    }
}

/// Strip a `#` comment that is not inside a quoted string.
fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

/// Remove a single layer of matching surrounding double quotes, if present.
fn unquote(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .map_or_else(|| value.to_string(), ToString::to_string)
}
