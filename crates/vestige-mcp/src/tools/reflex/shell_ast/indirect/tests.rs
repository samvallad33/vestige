use super::super::{analyze_shell, detect_git_or_control_bypass_ast, extract_write_targets};

fn assert_writes_locked(dynamic: bool, commands: &[&str]) {
    for command in commands {
        assert_eq!(
            extract_write_targets(command),
            (vec!["locked.rs".to_string()], dynamic),
            "{command}"
        );
    }
}

#[test]
fn a_script_fed_to_a_shell_on_stdin_is_parsed() {
    assert_writes_locked(
        false,
        &[
            "bash <<'EOF'\nrm -f locked.rs\nEOF",
            "sh <<EOF\nrm -f locked.rs\nEOF",
            "zsh <<-EOF\n\trm -f locked.rs\n\tEOF",
            "bash <<< 'rm -f locked.rs'",
            "bash -s -- a b <<< 'rm -f locked.rs'",
            "bash -eo pipefail <<< 'rm -f locked.rs'",
            "sudo bash - <<< 'rm -f locked.rs'",
            "bash /dev/stdin <<< 'rm -f locked.rs'",
            "source /dev/stdin <<< 'rm -f locked.rs'",
        ],
    );
    assert_writes_locked(
        true,
        &[
            "$SHELL <<< 'rm -f locked.rs'",
            "$SHELL -c 'rm -f locked.rs'",
            "pwsh - <<'EOF'\nrm -f locked.rs\nEOF",
            "powershell -NoProfile -Command - <<< 'rm -f locked.rs'",
            "pwsh -ExecutionPolicy Bypass <<< 'rm -f locked.rs'",
        ],
    );
    for command in [
        "bash <<'EOF'\ngit commit --no-verify -m x\nEOF",
        "sh <<< 'git commit --no-verify -m x'",
        "pwsh - <<'EOF'\ngit commit --no-verify -m x\nEOF",
    ] {
        assert!(
            detect_git_or_control_bypass_ast(command).is_some(),
            "{command}"
        );
    }
}

#[test]
fn a_script_piped_from_echo_or_printf_is_parsed_and_marked_dynamic() {
    assert_writes_locked(
        true,
        &[
            "echo 'rm -f locked.rs' | sh -s",
            "printf 'rm -f locked.rs\\n' | bash",
            "echo 'rm -f locked.rs' | sudo bash",
        ],
    );
    for command in [
        "echo 'git commit --no-verify -m x' | bash",
        "printf 'git commit --no-verify -m x\\n' | sh",
    ] {
        assert!(
            detect_git_or_control_bypass_ast(command).is_some(),
            "{command}"
        );
    }
}

#[test]
fn a_child_shell_fed_on_stdin_keeps_its_cd_to_itself() {
    assert_eq!(
        extract_write_targets("bash <<< 'cd sub'; rm -f locked.rs").0,
        ["locked.rs"]
    );
    assert_eq!(
        extract_write_targets("echo 'cd sub' | bash; rm -f locked.rs").0,
        ["locked.rs"]
    );
}

#[test]
fn a_script_that_cannot_be_read_is_dynamic() {
    for command in [
        "cat script.sh | bash",
        "echo 'rm -f locked.rs' | sh -s",
        "bash < script.sh",
        "bash < <(cat script.sh)",
        "{ zsh; } <<< 'rm -f locked.rs'",
        "bash <<EOF\nrm -f $TARGET\nEOF",
        "bash <<EOF\n'$TARGET' -f locked.rs\nEOF",
        "bash <<< \"$SCRIPT\"",
        "pwsh -",
    ] {
        assert!(extract_write_targets(command).1, "{command}");
    }
}

#[test]
fn ordinary_commands_stay_static() {
    for command in [
        "echo $x",
        "ls \"$HOME\" -l",
        "grep -r \"$pattern\" src",
        "x=1; echo ${x}",
        "FOO=$BAR cargo test",
        "timeout $SECONDS cargo test",
        "\"$HOME/.cargo/bin/cargo\" test",
        "$VENV/bin/python -V",
        "cat <<'EOF'\n$x -f locked.rs\nrm -f locked.rs\nEOF",
        "grep foo <<< 'rm -f locked.rs'",
        "echo 'rm -f locked.rs' | grep rm",
        "bash build.sh <<< 'rm -f locked.rs'",
        "bash -c 'ls' <<< 'rm -f locked.rs'",
        "bash --version",
        "bash <<'EOF'\nls -l\nEOF",
        "pwsh -NoProfile -File build.ps1",
        "pwsh -Command 'Get-ChildItem'",
        "source ./env.sh",
    ] {
        let analysis = analyze_shell(command);
        assert!(!analysis.has_dynamic_write, "{command}");
        assert!(analysis.write_targets.is_empty(), "{command}");
    }
}
