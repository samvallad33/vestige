//! Command substitutions, wherever bash expands text: each one is parsed as a script.

use super::{
    Cursor, IoFileRedirectTarget, IoRedirect, ParsedCommand, Parser, ParserOptions, ShellAnalysis,
    ast, parse_into, write_targets_from_analysis,
};

/// `)` characters tried as the end of one `$(` before the text is called unreadable.
const MAX_PAREN_CANDIDATES: usize = 512;

/// Substitutions in a word of a command: their output can become a target or the command.
pub(super) fn walk_as_word(word: &str, depth: usize, analysis: &mut ShellAnalysis) {
    let scripts = read_substitutions(word, false, analysis);
    if !scripts.is_empty() {
        analysis.has_dynamic_write = true;
    }
    for script in scripts {
        walk_in_subshell(analysis, |value| parse_into(&script, depth + 1, value));
    }
}

/// Substitutions in text that is only ever a value: an assignment, a `for` list, a test.
/// `quotes_are_text` is for places where bash expands inside quotes too.
pub(super) fn walk_value_text(
    text: &str,
    quotes_are_text: bool,
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
    for script in read_substitutions(text, quotes_are_text, analysis) {
        walk_in_subshell(analysis, |value| parse_into(&script, depth + 1, value));
    }
}

/// Record what a child shell runs. Its `cd` does not outlive it, so its commands are not part
/// of the statement sequence a `cd` applies to.
pub(super) fn walk_in_subshell(analysis: &mut ShellAnalysis, run: impl FnOnce(&mut ShellAnalysis)) {
    let mut value = ShellAnalysis::default();
    run(&mut value);
    let targets = write_targets_from_analysis(&value);
    let after_cd = analysis.simple_commands.iter().any(ParsedCommand::is_cd);
    let into = if after_cd {
        &mut analysis.write_targets
    } else {
        &mut analysis.unprefixed_targets
    };
    for target in targets {
        if !into.contains(&target) {
            into.push(target);
        }
    }
    analysis.parse_failed |= value.parse_failed;
    analysis.has_dynamic_write |= value.has_dynamic_write;
    analysis
        .export_or_env_vars
        .append(&mut value.export_or_env_vars);
    let commands = value.simple_commands.into_iter();
    analysis
        .simple_commands
        .extend(commands.map(|command| ParsedCommand {
            in_subshell: true,
            ..command
        }));
}

pub(super) fn walk_test_expr(
    expr: &ast::ExtendedTestExpr,
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
    use ast::{BinaryPredicate as Binary, ExtendedTestExpr as Test, UnaryPredicate as Unary};
    match expr {
        Test::And(left, right) | Test::Or(left, right) => {
            walk_test_expr(left, depth, analysis);
            walk_test_expr(right, depth, analysis);
        }
        Test::Not(inner) | Test::Parenthesized(inner) => walk_test_expr(inner, depth, analysis),
        Test::UnaryTest(op, word) => {
            // `-v` expands an array subscript even when the operand is quoted.
            let quotes_are_text = matches!(op, Unary::ShellVariableIsSetAndAssigned);
            walk_value_text(&word.value, quotes_are_text, depth, analysis);
        }
        Test::BinaryTest(op, left, right) => {
            // So do the arithmetic comparisons.
            let quotes_are_text = matches!(
                op,
                Binary::ArithmeticEqualTo
                    | Binary::ArithmeticNotEqualTo
                    | Binary::ArithmeticLessThan
                    | Binary::ArithmeticLessThanOrEqualTo
                    | Binary::ArithmeticGreaterThan
                    | Binary::ArithmeticGreaterThanOrEqualTo
            );
            walk_value_text(&left.value, quotes_are_text, depth, analysis);
            walk_value_text(&right.value, quotes_are_text, depth, analysis);
        }
    }
}

/// What a redirection expands: its target, here-string or here-document.
pub(super) fn walk_redirect_values(redir: &IoRedirect, depth: usize, analysis: &mut ShellAnalysis) {
    match redir {
        IoRedirect::File(
            _,
            _,
            IoFileRedirectTarget::Filename(word) | IoFileRedirectTarget::Duplicate(word),
        )
        | IoRedirect::HereString(_, word)
        | IoRedirect::OutputAndError(word, _) => {
            walk_value_text(&word.value, false, depth, analysis);
        }
        IoRedirect::HereDocument(_, here) if here.requires_expansion => {
            walk_value_text(&here.doc.value, true, depth, analysis);
        }
        IoRedirect::File(..) | IoRedirect::HereDocument(..) => {}
    }
}

/// The scripts in `text`. A substitution with no readable end marks the analysis unparsed, and
/// the rest of the text is still returned so its commands are seen.
fn read_substitutions(
    text: &str,
    quotes_are_text: bool,
    analysis: &mut ShellAnalysis,
) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut scripts = Vec::new();
    let (mut in_single, mut in_double, mut arithmetic_end) = (false, false, 0usize);
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        let next = bytes.get(i + 1).copied();
        let literal_quotes = quotes_are_text || i < arithmetic_end;
        // Where a substitution starts at `i`: its script, and the index of its closer.
        let found = match b {
            b'\\' if !in_single => {
                i += 2;
                continue;
            }
            b'\'' if !in_double && !literal_quotes => {
                in_single = !in_single;
                i += 1;
                continue;
            }
            b'"' if !in_single && !literal_quotes => {
                in_double = !in_double;
                i += 1;
                continue;
            }
            _ if in_single => {
                i += 1;
                continue;
            }
            b'$' if next == Some(b'\'') && !in_double && !literal_quotes => {
                // `$'...'` can hold `\'`, which does not close it.
                i = closing_unescaped(bytes, i + 2, b'\'').map_or(bytes.len(), |end| end + 1);
                continue;
            }
            b'$' if next == Some(b'(') => {
                // `$((...))` is arithmetic only when its closing parens touch; otherwise
                // (`$((cmd) )`) it is a substitution that starts with a subshell.
                if bytes.get(i + 2) == Some(&b'(')
                    && let Some(end) = past_counted_paren(bytes, i + 3)
                    && bytes.get(end) == Some(&b')')
                {
                    arithmetic_end = arithmetic_end.max(end);
                    i += 3;
                    continue;
                }
                closing_paren(text, i + 2).map(|end| (text.get(i + 2..end), end))
            }
            b'`' => closing_unescaped(bytes, i + 1, b'`').map(|end| (text.get(i + 1..end), end)),
            _ => {
                i += 1;
                continue;
            }
        };
        let Some((script, end)) = found else {
            analysis.parse_failed = true;
            analysis.has_dynamic_write = true;
            let rest = if b == b'`' { i + 1 } else { i + 2 };
            scripts.extend(text.get(rest..).map(str::to_string));
            break;
        };
        if let Some(script) = script.filter(|s| !s.trim().is_empty()) {
            scripts.push(if b == b'`' {
                unescape_backticked(script)
            } else {
                script.to_string()
            });
        }
        i = end + 1;
    }
    scripts
}

fn closing_unescaped(bytes: &[u8], start: usize, closer: u8) -> Option<usize> {
    let mut i = start;
    while let Some(&b) = bytes.get(i) {
        if b == closer {
            return Some(i);
        }
        i += if b == b'\\' { 2 } else { 1 };
    }
    None
}

/// Inside backticks and unquoted here-documents, `\` escapes a backtick, `$` or `\` before the
/// script is read.
pub(super) fn unescape_backticked(script: &str) -> String {
    let mut out = String::with_capacity(script.len());
    let mut chars = script.chars().peekable();
    while let Some(c) = chars.next() {
        let escaped = if c == '\\' {
            chars.next_if(|n| matches!(n, '`' | '$' | '\\'))
        } else {
            None
        };
        out.push(escaped.unwrap_or(c));
    }
    out
}

/// Index just past the `)` that balances a `(` whose contents begin at `start`, by counting.
fn past_counted_paren(bytes: &[u8], start: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut j = start;
    while j < bytes.len() && depth > 0 {
        match bytes.get(j) {
            Some(b'(') => depth += 1,
            Some(b')') => depth -= 1,
            _ => {}
        }
        j += 1;
    }
    (depth == 0).then_some(j)
}

fn parses(script: &str) -> bool {
    Parser::new(Cursor::new(script.as_bytes()), &ParserOptions::default())
        .parse_program()
        .is_ok()
}

/// Index of the `)` ending the `$(` whose script begins at `start`. Counting is tried first;
/// quotes, comments, here-documents and `case` patterns can mislead it, so the parser decides.
fn closing_paren(text: &str, start: usize) -> Option<usize> {
    let ends_script = |end: usize| {
        text.get(start..end).is_some_and(|script| {
            script.trim().is_empty() || (parses(script) && parses(&format!(": $({script})")))
        })
    };
    past_counted_paren(text.as_bytes(), start)
        .map(|past| past - 1)
        .filter(|&end| ends_script(end))
        .or_else(|| {
            text.get(start..)?
                .match_indices(')')
                .take(MAX_PAREN_CANDIDATES)
                .map(|(at, _)| start + at)
                .find(|&end| ends_script(end))
        })
}

#[cfg(test)]
mod tests {
    use super::super::{analyze_shell, extract_write_targets, is_pure_cli_help_ast};

    /// Each command writes `locked.rs` and nothing else.
    fn assert_walked(dynamic: bool, commands: &[&str]) {
        for cmd in commands {
            assert_eq!(
                extract_write_targets(cmd),
                (vec!["locked.rs".to_string()], dynamic),
                "{cmd}"
            );
        }
    }

    #[test]
    fn bare_prefix_and_array_assignments() {
        assert_walked(false, &["x=$(rm -f locked.rs)"]);
        assert_walked(false, &["x=$(rm -f locked.rs) true"]);
        assert_walked(false, &["x=($(rm -f locked.rs))"]);
    }

    #[test]
    fn arithmetic_command() {
        assert_walked(
            false,
            &[
                "(( $(rm -f locked.rs; echo 1) + 1 ))",
                "(( a['$(rm -f locked.rs)'] ))",
            ],
        );
    }

    #[test]
    fn arithmetic_for_header() {
        assert_walked(
            false,
            &["for ((i=$(rm -f locked.rs; echo 0); i<1; i++)); do :; done"],
        );
    }

    #[test]
    fn for_value_list() {
        assert_walked(false, &["for f in $(rm -f locked.rs); do :; done"]);
    }

    #[test]
    fn case_word_and_pattern() {
        assert_walked(false, &["case $(rm -f locked.rs) in a) ;; esac"]);
        assert_walked(false, &["case a in $(rm -f locked.rs)) ;; esac"]);
    }

    #[test]
    fn extended_test_operands() {
        assert_walked(
            false,
            &[
                "[[ -n $(rm -f locked.rs) ]]",
                "[[ a == \"$(rm -f locked.rs)\" ]]",
                "[[ ! ( -n x && -n $(rm -f locked.rs) ) ]]",
                "[[ 'a[$(rm -f locked.rs)]' -eq 0 ]]",
                "[[ -v 'a[$(rm -f locked.rs)]' ]]",
            ],
        );
    }

    #[test]
    fn redirect_targets_and_here_strings() {
        assert_walked(
            false,
            &[
                "cat < $(rm -f locked.rs)",
                "cat <<< $(rm -f locked.rs)",
                "{ :; } < $(rm -f locked.rs)",
            ],
        );
        // Writing to an expanded name stays dynamic as well.
        assert_walked(
            true,
            &[
                "echo hi > $(rm -f locked.rs)",
                "echo hi &> $(rm -f locked.rs)",
                "echo hi >&$(rm -f locked.rs)",
            ],
        );
    }

    #[test]
    fn output_duplicated_into_a_file_name() {
        assert_walked(
            false,
            &["echo hi >& locked.rs", "echo hi >& locked.rs 2>&1"],
        );
    }

    #[test]
    fn process_substitution_that_is_read_from() {
        assert_walked(false, &["cat < <(rm -f locked.rs)"]);
    }

    #[test]
    fn here_document_bodies() {
        assert_walked(false, &["cat <<EOF\nit's $(rm -f locked.rs)\nEOF"]);
        // A quoted delimiter expands nothing; the unquoted one after it does.
        assert_walked(
            false,
            &["cat <<'A'\n$(rm -f quoted.rs)\nA\ncat <<B\n$(rm -f locked.rs)\nB"],
        );
    }

    #[test]
    fn parameter_expansion_defaults() {
        assert_walked(false, &["x=${y:-$(rm -f locked.rs)}"]);
        assert_walked(false, &["for f in ${y:-`rm -f locked.rs`}; do :; done"]);
    }

    #[test]
    fn coprocess_name() {
        assert_walked(false, &["coproc $(rm -f locked.rs) { :; }"]);
    }

    #[test]
    fn double_paren_expansions() {
        assert_walked(
            true,
            &[
                "echo $(( $(rm -f locked.rs; echo 1) + 1 ))",
                "echo $((rm -f locked.rs) )",
                "echo \"$(( `rm -f locked.rs` + 1 ))\"",
                "echo $(( a['$(rm -f locked.rs)'] ))",
            ],
        );
        assert_eq!(extract_write_targets("echo $((1+2))"), (Vec::new(), false));
    }

    #[test]
    fn a_paren_in_quotes_or_a_comment_does_not_end_a_substitution() {
        assert_walked(true, &["echo \"$(echo ')'; rm -f locked.rs)\""]);
        assert_walked(false, &["cat <<EOF\n$(echo a # )\nrm -f locked.rs\n)\nEOF"]);
        assert_walked(false, &["x=$(echo \")\"; rm -f locked.rs)"]);
    }

    #[test]
    fn ansi_c_quotes_and_nested_backticks() {
        assert_walked(true, &["echo $'\\''$(rm -f locked.rs)"]);
        assert_walked(true, &["echo `echo \\`rm -f locked.rs\\``"]);
    }

    #[test]
    fn what_cannot_be_read_fails_closed() {
        let open = analyze_shell("cat <<EOF\n$(rm -f locked.rs\nEOF");
        assert!(open.parse_failed && open.has_dynamic_write);
        let deep = "a=$(b=$(c=$(d=$(e=$(f=$(rm -f locked.rs))))))";
        assert!(extract_write_targets(deep).1);
        assert!(!is_pure_cli_help_ast("cargo --help <<< $(> locked.rs)"));
    }

    #[test]
    fn a_cd_inside_a_child_shell_does_not_outlive_it() {
        assert_walked(true, &["echo $(cd a; pwd); rm -f locked.rs"]);
        assert_walked(true, &["cat <(cd a; ls); rm -f locked.rs"]);
        assert_walked(false, &["(cd a); rm -f locked.rs"]);
        assert_eq!(
            extract_write_targets("echo $(rm -f early.rs); cd sub && rm -f late.rs").0,
            ["sub/late.rs", "early.rs"]
        );
    }

    #[test]
    fn cd_applies_only_to_what_runs_after_it() {
        let targets = |cmd: &str| extract_write_targets(cmd).0;
        assert_eq!(
            targets("x=$(rm -f early.rs); cd sub && rm -f late.rs"),
            ["sub/late.rs", "early.rs"]
        );
        assert_eq!(targets("cd sub && x=$(rm -f locked.rs)"), ["sub/locked.rs"]);
        assert_eq!(targets("x=$(cd a && rm -f locked.rs)"), ["a/locked.rs"]);
        assert_eq!(
            targets("x=$(date); cd sub && rm -f locked.rs"),
            ["sub/locked.rs"]
        );
        assert_eq!(
            targets("rm -f early.rs; cd sub && rm -f late.rs"),
            ["early.rs", "sub/late.rs"]
        );
        assert_eq!(
            targets("rm -f same.rs; cd sub && rm -f same.rs"),
            ["same.rs", "sub/same.rs"]
        );
    }
}
