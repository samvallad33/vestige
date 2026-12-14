//! Vestige configuration file (`vestige.toml`) parser and output profiles.

use std::path::{Path, PathBuf};

/// Canonical config file name inside the active data directory.
pub const CONFIG_FILE: &str = "vestige.toml";

/// Preset output detail/field profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputProfile {
    Lean,
    #[default]
    Default,
    Audit,
    Research,
}

impl OutputProfile {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "lean" => Some(Self::Lean),
            "default" => Some(Self::Default),
            "audit" => Some(Self::Audit),
            "research" => Some(Self::Research),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Default => "default",
            Self::Audit => "audit",
            Self::Research => "research",
        }
    }

    pub fn detail_level(self) -> &'static str {
        match self {
            Self::Lean => "brief",
            Self::Default => "summary",
            Self::Audit | Self::Research => "full",
        }
    }

    pub fn limit(self) -> Option<i32> {
        match self {
            Self::Lean => Some(5),
            Self::Default | Self::Audit => None,
            Self::Research => Some(25),
        }
    }

    pub fn show_scores(self) -> bool {
        !matches!(self, Self::Lean)
    }

    pub fn show_timestamps(self) -> bool {
        !matches!(self, Self::Lean)
    }
}

/// `[defaults]` table from `vestige.toml`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputDefaults {
    pub detail_level: Option<String>,
    pub limit: Option<i32>,
    pub profile: OutputProfile,
}

/// Parsed `vestige.toml` configuration.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VestigeConfig {
    pub defaults: OutputDefaults,
}

impl VestigeConfig {
    pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

    pub fn path_for_data_dir(data_dir: &Path) -> PathBuf {
        data_dir.join(CONFIG_FILE)
    }

    pub fn load_from_data_dir(data_dir: &Path) -> Self {
        let path = Self::path_for_data_dir(data_dir);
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
        std::fs::read_to_string(&path)
            .ok()
            .map_or_else(Self::default, |contents| Self::parse(&contents))
    }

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
            if section != "defaults" {
                continue;
            }
            let value = unquote(value.trim());
            match key.trim().to_ascii_lowercase().as_str() {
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
                    if let Some(p) = OutputProfile::from_name(value) {
                        config.defaults.profile = p;
                    }
                }
                _ => {}
            }
        }
        config
    }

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

/// Resolved output configuration handed to MCP tools.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputConfig {
    pub profile: OutputProfile,
    pub detail_level: String,
    pub limit: Option<i32>,
    pub show_scores: bool,
    pub show_timestamps: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        VestigeConfig::default().output()
    }
}

impl OutputConfig {
    pub fn resolve_detail_level(&self, explicit: Option<&str>) -> String {
        explicit.map_or_else(|| self.detail_level.clone(), str::to_string)
    }

    pub fn resolve_limit(&self, explicit: Option<i32>, builtin_default: i32) -> i32 {
        explicit.or(self.limit).unwrap_or(builtin_default)
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return line.get(..idx).unwrap_or(line),
            _ => {}
        }
    }
    line
}

fn unquote(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(value)
}
