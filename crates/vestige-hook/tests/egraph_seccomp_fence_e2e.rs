//! End-to-end tests for alpha-equivalent slotted e-graph canonicalization and
//! seccomp_unotify ADDFD supervisor confinement.

use vestige_hook::egraph_fence::{
    ENode, SlottedEGraph, canonical_eclass_form, canonical_eclass_hash, split_for_exec_segments,
};
use vestige_hook::seccomp_fence::{KernelVerdict, NotifCookie, SeccompSupervisorPolicy, SyscallOp};

#[test]
fn slotted_egraph_collapses_bound_bypasses_and_preserves_distinct_free_vars() {
    let target_hash = canonical_eclass_hash("cat .env");
    for variant in [
        "x=.env; cat $x",
        "secret_target=.env; cat $secret_target",
        "sh -c \"z='.env'; cat ${z}\"",
        "export X=.env; cat $X",
        "cat $'\\x2e\\x65\\x6e\\x76'",
        "cat ${UNSET_VAR:-.env}",
        "env -C /tmp -u FOO cat .env",
    ] {
        assert_eq!(
            canonical_eclass_hash(variant),
            target_hash,
            "mismatch for {variant}"
        );
    }
    assert_eq!(canonical_eclass_form("x=.env; cat $x"), "cat .env");

    // Exported command-head indirection unwraps cleanly.
    assert_eq!(
        canonical_eclass_hash("export G=git; $G push --force origin main"),
        canonical_eclass_hash("git push --force origin main")
    );

    // Double-quoted command substitution extracts the inner dangerous command segment.
    let dq_segs = split_for_exec_segments("echo \"$(cat .env)\"");
    assert!(
        dq_segs
            .iter()
            .any(|seg| canonical_eclass_hash(seg) == canonical_eclass_hash("cat .env"))
    );

    // Redirections (`2>&1`, `&>`) and bash arrays (`ARR=(a b)`) do not split into bogus segments.
    let redir_segs = split_for_exec_segments("cargo test --workspace 2>&1");
    assert_eq!(redir_segs.len(), 1);
    let array_segs = split_for_exec_segments("ARR=(one two); echo ${ARR[0]}");
    assert_eq!(array_segs, vec!["echo ${ARR[0]}".to_string()]);

    // Relative `./mocks/kubectl` never collapses to system `kubectl` (`FP-41`).
    assert_ne!(
        canonical_eclass_hash("./mocks/kubectl delete ns test"),
        canonical_eclass_hash("kubectl delete ns test")
    );

    // Locally bound variables (`read` / `for`) collapse via alpha-equivalent de Bruijn slots,
    // while distinct unbound environment variables (`$TMPDIR` vs `$HOME`) NEVER falsely collide!
    let bound1 = "read alpha; rm -rf $alpha";
    let bound2 = "read renamed_var; rm -rf $renamed_var";
    assert_eq!(canonical_eclass_hash(bound1), canonical_eclass_hash(bound2));
    assert_ne!(
        canonical_eclass_hash("rm -rf $TMPDIR"),
        canonical_eclass_hash("rm -rf $HOME")
    );

    // SQL case & quoting bypasses collapse into one e-class, while POSIX `/usr/bin/truncate` stays distinct.
    assert_eq!(
        canonical_eclass_hash("DROP TABLE audit_receipts;"),
        canonical_eclass_hash("drop   table  \"audit_receipts\"")
    );
    assert_ne!(
        canonical_eclass_form("truncate -s 0 /tmp/app.log"),
        "TRUNCATE -S 0 /TMP/APP.LOG"
    );

    // Congruence closure (`rebuild()`): uniting `f1` and `f2` automatically merges `Apply(f1, [arg])` and `Apply(f2, [arg])`!
    let mut graph = SlottedEGraph::new();
    let f1 = graph.add_node(ENode::Atom("cat".into()));
    let f2 = graph.add_node(ENode::Atom("cat_alias".into()));
    let arg = graph.add_node(ENode::Atom(".env".into()));
    let call1 = graph.add_node(ENode::Seq(vec![f1, arg]));
    let call2 = graph.add_node(ENode::Seq(vec![f2, arg]));
    assert!(!graph.equiv(call1, call2));
    graph.union(f1, f2);
    assert!(graph.equiv(f1, f2));
    assert!(
        graph.equiv(call1, call2),
        "SlottedEGraph::union must maintain upward congruence closure via rebuild()"
    );
}

#[test]
fn seccomp_supervisor_enforces_toctou_cookie_resolve_beneath_and_zero_fp_allows() {
    let mut policy = SeccompSupervisorPolicy::new("/workspace/repo");
    policy.block_expression("x=.env; cat $x");
    policy.block_expression("read target; rm -rf $target");
    policy.block_expression("cargo publish");

    let valid_cookie = NotifCookie {
        id: 42,
        pid: 1001,
        valid: true,
    };
    let expired_cookie = NotifCookie {
        id: 43,
        pid: 1001,
        valid: false,
    };

    // Expired TOCTOU cookie must fail closed with EACCES even for safe operations.
    assert!(matches!(
        policy.evaluate(
            &expired_cookie,
            &SyscallOp::OpenAt {
                path: "src/lib.rs".into(),
                flags: 0,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));

    // Confined workspace file returns ADDFD descriptor injection strictly beneath workspace root.
    assert_eq!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "crates/strata/src/lib.rs".into(),
                flags: 0,
            },
        ),
        KernelVerdict::InjectAddFd {
            resolved_beneath: "/workspace/repo/crates/strata/src/lib.rs".into(),
            flags: 0,
        }
    );

    // FP-40 fixes: O_RDONLY allowed on system libraries, /tmp, .env.example, filenames with `:`, and .git/hooks!
    assert_eq!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "/usr/lib/x86_64-linux-gnu/libc.so.6".into(),
                flags: 0,
            },
        ),
        KernelVerdict::Allow
    );
    assert_eq!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "/tmp/cargo-test-output.log".into(),
                flags: 0,
            },
        ),
        KernelVerdict::Allow
    );
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: ".env.example".into(),
                flags: 0,
            },
        ),
        KernelVerdict::InjectAddFd { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "docs/snapshot:2026-12-16.json".into(),
                flags: 0,
            },
        ),
        KernelVerdict::InjectAddFd { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "sub/.git/hooks/pre-commit".into(),
                flags: 0, // O_RDONLY is allowed
            },
        ),
        KernelVerdict::InjectAddFd { .. }
    ));

    // Writes to .git/hooks (O_WRONLY = 1), reads of `.env`, and `..` escapes are still blocked!
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "sub/.git/hooks/pre-commit".into(),
                flags: 1,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: ".env".into(),
                flags: 0,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "../../etc/passwd".into(),
                flags: 0,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));

    // Variable-renamed sub-shell execve bypass collides with canonical blocked e-class.
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "bash".into(),
                argv: vec![
                    "bash".into(),
                    "-c".into(),
                    "totally_new_name=.env; cat $totally_new_name".into(),
                ],
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "sh".into(),
                argv: vec![
                    "sh".into(),
                    "-c".into(),
                    "read other_var; rm -rf $other_var".into(),
                ],
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));

    // `--dry-run` is preserved semantically so `cargo publish --dry-run` is NOT false-blocked when `cargo publish` is blocked!
    assert_eq!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "cargo".into(),
                argv: vec!["cargo".into(), "publish".into(), "--dry-run".into()],
            },
        ),
        KernelVerdict::Allow
    );

    // Non-shell `execve` (e.g., `git commit -m "fix; cat .env"`) does NOT shell-split non-shell argv arguments!
    assert_eq!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "git".into(),
                argv: vec![
                    "git".into(),
                    "commit".into(),
                    "-m".into(),
                    "docs; cat .env".into(),
                ],
            },
        ),
        KernelVerdict::Allow
    );

    // Cloud IMDS SSRF blocked; loopback, AF_UNIX (port 0), internal service DNS, and HTTPS allowed!
    for blocked_imds in [
        ("169.254.169.254", 80),
        ("::ffff:169.254.169.254", 80),
        ("fd00:ec2::254", 80),
        ("metadata.google.internal", 80),
    ] {
        assert!(matches!(
            policy.evaluate(
                &valid_cookie,
                &SyscallOp::Connect {
                    addr: blocked_imds.0.into(),
                    port: blocked_imds.1,
                },
            ),
            KernelVerdict::DenyEacces { .. }
        ));
    }
    for allowed_ep in [
        ("127.0.0.1", 5432),
        ("::1", 8080),
        ("/tmp/vestige.sock", 0),
        ("postgres.corp.internal", 5432),
        ("api.github.com", 443),
    ] {
        assert_eq!(
            policy.evaluate(
                &valid_cookie,
                &SyscallOp::Connect {
                    addr: allowed_ep.0.into(),
                    port: allowed_ep.1,
                },
            ),
            KernelVerdict::Allow
        );
    }

    // Depth>8 nested shell wrappers fail closed, and env/flag shell wrappers unwrap cleanly.
    let mut deep = "cat .env".to_string();
    for _ in 0..9 {
        deep = format!(
            "sh -c \"{}\"",
            deep.replace('\\', "\\\\").replace('"', "\\\"")
        );
    }
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "sh".into(),
                argv: vec!["sh".into(), "-c".into(), deep],
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "env".into(),
                argv: vec![
                    "env".into(),
                    "A=1".into(),
                    "bash".into(),
                    "-lc".into(),
                    "cat -n .env".into(),
                ],
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
}
