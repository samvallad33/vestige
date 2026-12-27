use super::*;
use std::error::Error;
use std::process::{Output, Stdio};

/// Set only on the child copy of this test binary, to pick the entry point.
const ENTRY_VAR: &str = "VESTIGE_TEST_HOOK_ENTRY";

/// Runs one hook entry point in a child copy of this test binary, so that its
/// `process::exit` can be observed.
fn run_entry(entry: &str, stdin: &[u8]) -> Result<Output, Box<dyn Error>> {
    let (_, module) = module_path!().split_once("::").ok_or("no module path")?;
    let helper = format!("{module}::run_entry_named_by_env");
    let mut child = Command::new(env::current_exe()?)
        .args(["--exact", helper.as_str(), "--nocapture"])
        .env(ENTRY_VAR, entry)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut pipe) = child.stdin.take() {
        // An entry may stop reading early; that broken pipe is expected.
        let _ = pipe.write_all(stdin);
    }
    Ok(child.wait_with_output()?)
}

fn oversized() -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(vec![b' '; usize::try_from(MAX_HOOK_STDIN_BYTES)? + 1])
}

#[test]
fn run_entry_named_by_env() {
    match env::var(ENTRY_VAR).as_deref() {
        Ok("gate") => run_gate_hook("claude", false),
        Ok("dispatch") => run_hook_dispatch("claude", "PreToolUse", None, None, false, false),
        Ok("antigravity") => {
            run_hook_dispatch("antigravity", "PreToolUse", None, None, false, false);
        }
        Ok("panic") => {
            block_on_panic(String::new(), String::new());
            assert!(env::var_os(ENTRY_VAR).is_none(), "deliberate panic");
        }
        _ => {}
    }
}

#[test]
fn gate_hook_blocks_stdin_that_is_not_utf8() -> Result<(), Box<dyn Error>> {
    let out = run_entry("gate", &[0xff, 0xfe, b'{', b'}'])?;
    assert_eq!(out.status.code(), Some(2));
    Ok(())
}

#[test]
fn gate_hook_blocks_oversized_stdin() -> Result<(), Box<dyn Error>> {
    let out = run_entry("gate", &oversized()?)?;
    assert_eq!(out.status.code(), Some(2));
    Ok(())
}

#[test]
fn hook_dispatch_blocks_oversized_stdin() -> Result<(), Box<dyn Error>> {
    let out = run_entry("dispatch", &oversized()?)?;
    assert_eq!(out.status.code(), Some(2));
    Ok(())
}

#[test]
fn hook_dispatch_denies_antigravity_in_json() -> Result<(), Box<dyn Error>> {
    let out = run_entry("antigravity", &oversized()?)?;
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains(r#""decision":"deny""#));
    Ok(())
}

#[test]
fn a_panic_in_a_hook_entry_blocks() -> Result<(), Box<dyn Error>> {
    let out = run_entry("panic", b"")?;
    assert_eq!(out.status.code(), Some(2));
    Ok(())
}

#[test]
fn only_exit_codes_the_host_acts_on_pass_through() {
    assert!(child_answer_stands(Some(0), "claude"));
    assert!(child_answer_stands(Some(2), "claude"));
    assert!(child_answer_stands(Some(0), "antigravity"));
    assert!(!child_answer_stands(Some(2), "antigravity"));
    for code in [Some(1), Some(101), Some(-1_073_740_791), None] {
        assert!(!child_answer_stands(code, "claude"), "{code:?}");
    }
}
