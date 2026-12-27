//! Shared by the test binaries that spawn `vestige-hook`: no spawned hook may see the machine's own
//! Vestige store, Operator home, mode or passport.

use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn appdata(home: &Path) -> PathBuf {
    home.join("AppData").join("Roaming")
}

pub(crate) fn xdg_data_home(home: &Path) -> PathBuf {
    home.join(".local").join("share")
}

/// `Command::new(bin)` with every home inside `home` and no inherited store, mode or passport
/// variable. A later `.env` call on the returned command still wins.
pub(crate) fn hook_command(bin: &str, home: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.env("HOME", home)
        .env("USERPROFILE", home)
        .env("APPDATA", appdata(home))
        .env("XDG_DATA_HOME", xdg_data_home(home))
        .env("OPERATOR_HOME", home.join(".operator"));
    for name in [
        "VESTIGE_DATA_DIR",
        "VESTIGE_EXTRA_DATA_DIRS",
        "VESTIGE_STORES_REGISTRY",
        "VESTIGE_MODE",
        "VESTIGE_PASSPORT",
        "VESTIGE_REQUIRE_PASSPORT",
        "VESTIGE_REQUIRE_SIGNED_PERMITS",
    ] {
        cmd.env_remove(name);
    }
    cmd
}
