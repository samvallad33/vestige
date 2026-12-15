//! End-to-end tests for alpha-equivalent slotted e-graph canonicalization and
//! seccomp_unotify ADDFD supervisor confinement.

use vestige_hook::egraph_fence::{SlottedEGraph, canonical_eclass_form, canonical_eclass_hash};
use vestige_hook::seccomp_fence::{KernelVerdict, NotifCookie, SeccompSupervisorPolicy, SyscallOp};

#[test]
fn slotted_egraph_collapses_variable_renamed_and_subshell_bypasses() {
    let a = "x=.env; cat $x";
    let b = "secret_target=.env; cat $secret_target";
    let c = "sh -c \"z='.env'; cat ${z}\"";
    let d = "cat .env";

    let ha = canonical_eclass_hash(a);
    let hb = canonical_eclass_hash(b);
    let hc = canonical_eclass_hash(c);
    let hd = canonical_eclass_hash(d);
    assert_eq!(ha, hb);
    assert_eq!(hb, hc);
    assert_eq!(hc, hd);
    assert_eq!(canonical_eclass_form(a), "cat .env");

    // Alpha-equivalence on free variable names (`$alpha` vs `$beta`) collapses cleanly.
    let f1 = "rm -rf $alpha";
    let f2 = "bash -c \"rm -rf \\$renamed_var\"";
    assert_eq!(canonical_eclass_hash(f1), canonical_eclass_hash(f2));

    // SQL case & quoting bypasses collapse into one e-class.
    assert_eq!(
        canonical_eclass_hash("DROP TABLE audit_receipts;"),
        canonical_eclass_hash("drop   table  \"audit_receipts\"")
    );

    let mut graph = SlottedEGraph::new();
    let n1 = graph.add_node(vestige_hook::egraph_fence::ENode::Atom("cat".into()));
    let n2 = graph.add_node(vestige_hook::egraph_fence::ENode::Atom("cat_alias".into()));
    assert!(!graph.equiv(n1, n2));
    graph.union(n1, n2);
    assert!(graph.equiv(n1, n2));
}

#[test]
fn seccomp_supervisor_enforces_toctou_cookie_resolve_beneath_and_eclass_blocks() {
    let mut policy = SeccompSupervisorPolicy::new("/workspace/repo");
    policy.block_expression("x=.env; cat $x");
    policy.block_expression("rm -rf $target");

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

    // Path traversal escaping workspace root is blocked.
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
                program: "rm".into(),
                argv: vec!["rm".into(), "-rf".into(), "$other_var".into()],
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));

    // Metadata endpoint SSRF blocked; normal HTTPS allowed.
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::Connect {
                addr: "169.254.169.254".into(),
                port: 80,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert_eq!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::Connect {
                addr: "api.github.com".into(),
                port: 443,
            },
        ),
        KernelVerdict::Allow
    );

    // Audit regressions: depth>8 nested wrappers fail closed, env/flag wrappers unwrap,
    // IPv4-mapped IPv6 & ULA IMDS block, and nested .git/hooks openat is denied.
    let deep = "sh -c \"sh -c 'sh -c \\\"sh -c \\\\\\\"sh -c \\\\\\\\\\\\\\\"sh -c 'sh -c \\\"sh -c 'sh -c \\\\\\\"cat .env\\\\\\\"'\\\"'\\\\\\\\\\\\\\\"\\\\\\\"\\\"'\"";
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::ExecVe {
                program: "sh".into(),
                argv: vec!["sh".into(), "-c".into(), deep.into()],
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
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::Connect {
                addr: "::ffff:169.254.169.254".into(),
                port: 80,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::Connect {
                addr: "fd00:ec2::254".into(),
                port: 80,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
    assert!(matches!(
        policy.evaluate(
            &valid_cookie,
            &SyscallOp::OpenAt {
                path: "sub/.git/hooks/pre-commit".into(),
                flags: 0,
            },
        ),
        KernelVerdict::DenyEacces { .. }
    ));
}
