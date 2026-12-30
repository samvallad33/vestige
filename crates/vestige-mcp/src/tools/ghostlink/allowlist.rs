fn is_safe_repo_arg(arg: &str) -> bool {
    if arg.is_empty() {
        return true;
    }
    if arg.starts_with('/') || arg.starts_with('\\') || arg.starts_with('~') {
        return false;
    }
    if let [first, b':', ..] = arg.as_bytes()
        && first.is_ascii_alphabetic()
    {
        return false;
    }
    !arg.split(['/', '\\']).any(|seg| seg == "..")
}

pub(super) fn test_flags_allowed(prog_base: &str, rest: &[String]) -> bool {
    let start = match prog_base {
        "npx" if rest.first().map(String::as_str) == Some("hardhat") => 2,
        "npx" if rest.first().map(String::as_str) == Some("vitest") => 2,
        "npx" if rest.first().map(String::as_str) == Some("jest") => 1,
        "pytest" => 0,
        _ => 1,
    };
    let mut skip_value = false;
    for arg in rest.iter().skip(start) {
        if skip_value {
            if !is_safe_repo_arg(arg) {
                return false;
            }
            skip_value = false;
            continue;
        }
        if arg == "--" {
            continue;
        }
        if !arg.starts_with('-') {
            if !is_safe_repo_arg(arg) {
                return false;
            }
            continue;
        }
        let low = arg.to_ascii_lowercase();
        let (flag, has_eq) = match low.split_once('=') {
            Some((f, v)) => {
                if !is_safe_repo_arg(v) {
                    return false;
                }
                (f, true)
            }
            None => (low.as_str(), false),
        };
        let ok = match prog_base {
            "cargo" => {
                let is_val = matches!(flag, "--test" | "--bin" | "--features" | "-p" | "--package");
                if is_val && !has_eq {
                    skip_value = true;
                }
                is_val
                    || matches!(
                        flag,
                        "--lib"
                            | "--bins"
                            | "--tests"
                            | "--doc"
                            | "--no-fail-fast"
                            | "--nocapture"
                            | "--show-output"
                            | "--ignored"
                            | "--include-ignored"
                            | "--exact"
                            | "--locked"
                            | "--offline"
                            | "--all-features"
                            | "--no-default-features"
                            | "-q"
                            | "--quiet"
                            | "-v"
                            | "--verbose"
                    )
            }
            "go" => {
                let is_val = matches!(flag, "-run" | "-skip" | "-count" | "-timeout");
                if is_val && !has_eq {
                    skip_value = true;
                }
                is_val || matches!(flag, "-v" | "-short" | "-race" | "-failfast")
            }
            "pytest" => {
                let is_val = matches!(flag, "-k" | "-m" | "--tb" | "--maxfail");
                if is_val && !has_eq {
                    skip_value = true;
                }
                is_val || matches!(flag, "-q" | "-v" | "-x" | "-s" | "--lf" | "--ff")
            }
            "forge" => {
                let is_val = matches!(flag, "--match-test" | "--match-contract" | "--match-path");
                if is_val && !has_eq {
                    skip_value = true;
                }
                is_val || matches!(flag, "-v" | "-vv" | "-vvv" | "-vvvv" | "--offline")
            }
            "npm" | "pnpm" | "yarn" => matches!(flag, "--silent" | "-s" | "--verbose" | "--run"),
            "npx" => {
                let is_val = flag == "-t";
                if is_val && !has_eq {
                    skip_value = true;
                }
                is_val
                    || matches!(
                        flag,
                        "--runinband" | "--silent" | "--verbose" | "--no-color" | "--colors"
                    )
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::test_flags_allowed;

    #[test]
    fn strict_per_runner_allowlist_blocks_bypass_flags_and_allows_safe_flags() {
        let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
        assert!(test_flags_allowed(
            "cargo",
            &s(&["test", "--lib", "--", "--nocapture"])
        ));
        assert!(test_flags_allowed(
            "go",
            &s(&["test", "-v", "-run", "TestPay", "./..."])
        ));
        assert!(test_flags_allowed("pytest", &s(&["-q", "-k", "retry"])));
        assert!(test_flags_allowed(
            "forge",
            &s(&["test", "--match-test", "testPay"])
        ));
        assert!(test_flags_allowed("npx", &s(&["jest", "--runInBand"])));

        assert!(!test_flags_allowed("go", &s(&["test", "-exec", "/bin/sh"])));
        assert!(!test_flags_allowed("go", &s(&["test", "-toolexec=evil"])));
        assert!(!test_flags_allowed(
            "cargo",
            &s(&["test", "--manifest-path", "/tmp/evil/Cargo.toml"])
        ));
        assert!(!test_flags_allowed(
            "npx",
            &s(&["jest", "--setupFiles=./evil.js"])
        ));
        assert!(!test_flags_allowed(
            "npm",
            &s(&["test", "--script-shell=/bin/sh"])
        ));
        assert!(!test_flags_allowed("pytest", &s(&["-pevil_plugin"])));
        assert!(!test_flags_allowed("pytest", &s(&["/tmp/evil.py"])));
        assert!(!test_flags_allowed(
            "npx",
            &s(&["jest", "../../evil.test.js"])
        ));
        assert!(!test_flags_allowed(
            "cargo",
            &s(&["test", "--test", "../escape"])
        ));
    }
}
