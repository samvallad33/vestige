//! End-to-end tests for `strata-mesh` (`required-features = ["mesh"]`):
//! - 3-node (`A`, `B`, `C`) PAKE pairing (`offer_ticket` / `respond_ticket` / `accept_response`),
//!   bound SAS agreement, unconfirmed pairing rejection, and `MemoryPipe` partition +
//!   out-of-order re-sync convergence with durable `ack_log` and `mesh_digest()` verification.
//! - Adversarial archive rejection (`strata.key` `SigningSeed`, path traversal,
//!   duplicate entry overwrite defense, trailing garbage, unpaired writer refusal under production policy,
//!   and `policy_mismatch` recording).
//! - `scheduler::schedule` demand/cost ranking and `index_lies` detection.
//! - Real loopback QUIC `IrohSession::bind_loopback` bidirectional transport sync.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test harness helpers panic on assertion failure"
)]

use std::fs;

use strata::mesh::{
    Demand, IndexHint, IrohSession, MemoryPipe, MeshError, MissingRange, RelaySetting,
    accept_response, apply_export, exchange, index_lies, load_peers, offer_ticket, pack_export,
    peer_addr, respond_ticket, schedule, segment_contains, serve, sync_over, unpair,
};
use strata::store::{IngestInput, StoreError, StrataStore, permissive_policy};

fn open_mesh_store(dir: &std::path::Path) -> StrataStore {
    StrataStore::open(dir).expect("open production-policy mesh store")
}

fn ingest_fact(store: &mut StrataStore, text: &str, ts: i64) -> String {
    store
        .ingest(IngestInput {
            content: text.to_string(),
            created_at_ms: Some(ts),
            node_type: "fact".to_string(),
            tags: vec!["mesh:test".to_string()],
            ..Default::default()
        })
        .expect("ingest fact")
}

fn pair_two_stores(a: &mut StrataStore, b: &mut StrataStore, code: &str) {
    let (offer, state_a) =
        offer_ticket(a, code, "ep-a", &["127.0.0.1:9001".to_string()]).expect("offer_ticket");

    assert!(
        respond_ticket(
            b,
            &offer.ticket,
            code,
            false,
            "ep-b",
            &["127.0.0.1:9002".to_string()],
        )
        .is_err(),
        "respond_ticket with confirm=false must reject"
    );

    let reply = respond_ticket(
        b,
        &offer.ticket,
        code,
        true,
        "ep-b",
        &["127.0.0.1:9002".to_string()],
    )
    .expect("respond_ticket confirmed");
    let (sas_a, peer_b) =
        accept_response(a, state_a, &reply.response, true).expect("accept_response confirmed");

    assert_eq!(
        sas_a, reply.sas,
        "initiator and joiner bound SAS must match"
    );
    assert_eq!(peer_b.writer_did, b.writer_did());
    assert_eq!(reply.peer.writer_did, a.writer_did());
}

#[test]
fn three_node_mesh_partition_out_of_order_resync_and_ack_log_convergence() {
    let dir_a = tempfile::tempdir().expect("dir_a");
    let dir_b = tempfile::tempdir().expect("dir_b");
    let dir_c = tempfile::tempdir().expect("dir_c");

    let mut store_a = open_mesh_store(dir_a.path());
    let mut store_b = open_mesh_store(dir_b.path());
    let mut store_c = open_mesh_store(dir_c.path());

    pair_two_stores(&mut store_a, &mut store_b, "correct-horse-1");
    pair_two_stores(&mut store_b, &mut store_c, "battery-staple-2");
    pair_two_stores(&mut store_a, &mut store_c, "crimson-orbit-3");

    assert_eq!(load_peers(dir_a.path()).len(), 2);

    let _id_a1 = ingest_fact(&mut store_a, "Node A partition fact 1", 10_000);
    let _id_b1 = ingest_fact(&mut store_b, "Node B partition fact 1", 11_000);
    let _id_c1 = ingest_fact(&mut store_c, "Node C partition fact 1", 12_000);

    let ack_a = dir_a.path().join("mesh-acks.log");
    let ack_b = dir_b.path().join("mesh-acks.log");
    {
        let mut pipe = MemoryPipe::new(|req| {
            serve(&mut store_b, req, Some(&ack_b)).map_err(|e| e.to_string())
        });
        let side_a = sync_over(&mut store_a, &mut pipe, Some(&ack_a)).expect("sync A<->B");
        assert!(
            !side_a.acks.is_empty(),
            "expected durable replica frame acks"
        );
    }
    let ack_text = fs::read_to_string(&ack_a).expect("read ack_a");
    assert!(
        !ack_text.trim().is_empty(),
        "ack_log must record durable seq + hash"
    );

    // Node A writes a second fact while C syncs out-of-order with B first, then A, then B syncs with C and A.
    let _id_a2 = ingest_fact(&mut store_a, "Node A post-partition fact 2", 13_000);
    {
        let mut pipe =
            MemoryPipe::new(|req| serve(&mut store_b, req, None).map_err(|e| e.to_string()));
        sync_over(&mut store_c, &mut pipe, None).expect("sync C<->B");
    }
    {
        let mut pipe =
            MemoryPipe::new(|req| serve(&mut store_a, req, None).map_err(|e| e.to_string()));
        sync_over(&mut store_c, &mut pipe, None).expect("sync C<->A");
    }
    {
        let mut pipe =
            MemoryPipe::new(|req| serve(&mut store_c, req, None).map_err(|e| e.to_string()));
        sync_over(&mut store_b, &mut pipe, None).expect("sync B<->C");
    }
    {
        let mut pipe =
            MemoryPipe::new(|req| serve(&mut store_b, req, None).map_err(|e| e.to_string()));
        sync_over(&mut store_a, &mut pipe, None).expect("sync A<->B after id_a2");
    }
    // Idempotent duplicate sync must be a receipt_only no-op and preserve exact mesh_digest!
    {
        let mut pipe =
            MemoryPipe::new(|req| serve(&mut store_b, req, None).map_err(|e| e.to_string()));
        let repeat = sync_over(&mut store_a, &mut pipe, None).expect("idempotent re-sync A<->B");
        assert!(
            repeat.report.receipt_only,
            "idempotent sync must report receipt_only"
        );
    }

    let digest_a = store_a.mesh_digest();
    assert_eq!(
        digest_a,
        store_b.mesh_digest(),
        "A and B mesh_digest must converge"
    );
    assert_eq!(
        digest_a,
        store_c.mesh_digest(),
        "A and C mesh_digest must converge"
    );
    for (label, store) in [("A", &store_a), ("B", &store_b), ("C", &store_c)] {
        let contents = store.mesh_upsert_contents();
        assert_eq!(
            contents.len(),
            4,
            "store {label} converged mesh contents: {contents:?}"
        );
    }

    let c_did = store_c.writer_did();
    unpair(dir_a.path(), &c_did).expect("unpair C from A");
    assert_eq!(load_peers(dir_a.path()).len(), 1);
}

#[test]
fn adversarial_export_archives_policy_mismatch_and_unpaired_writers_fail_closed() {
    let dir_a = tempfile::tempdir().expect("dir_a");
    let dir_b = tempfile::tempdir().expect("dir_b");
    let dir_perm = tempfile::tempdir().expect("dir_perm");
    let mut store_a = open_mesh_store(dir_a.path());
    let mut store_b = open_mesh_store(dir_b.path());
    let mut store_perm =
        StrataStore::open_with_policy(dir_perm.path(), permissive_policy()).expect("perm store");

    ingest_fact(&mut store_a, "Unpaired writer fact", 20_000);
    ingest_fact(&mut store_perm, "Mismatched policy writer fact", 21_000);

    let valid_export = pack_export(&store_a).expect("pack_export");

    // 1. Unpaired writer export with `grant = false` under production policy MUST be Held!
    match apply_export(&mut store_b, &valid_export, None, false) {
        Err(MeshError::Store(StoreError::Held { .. })) => {}
        other => panic!("unpaired writer under production policy must return Held, got {other:?}"),
    }
    assert_eq!(store_b.mesh_upsert_contents(), Vec::<String>::new());

    // 2. Policy mismatch (`permissive_policy` vs production policy) records `policy_mismatch: true`
    //    and admits zero peer contents!
    let perm_export = pack_export(&store_perm).expect("pack_export perm");
    let mismatch_side =
        apply_export(&mut store_b, &perm_export, None, true).expect("policy mismatch handled");
    assert!(mismatch_side.report.policy_mismatch);
    assert_eq!(store_b.mesh_policy_mismatches().len(), 1);
    assert_eq!(store_b.mesh_upsert_contents(), Vec::<String>::new());

    let pack_custom = |entries: &[(&str, &[u8])]| -> Vec<u8> {
        let mut out = Vec::new();
        let entry_len = u32::try_from(entries.len()).expect("entry count fits u32");
        out.extend_from_slice(&entry_len.to_le_bytes());
        for (name, body) in entries {
            let name_len = u32::try_from(name.len()).expect("name len fits u32");
            let body_len = u32::try_from(body.len()).expect("body len fits u32");
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&body_len.to_le_bytes());
            out.extend_from_slice(body);
        }
        out
    };

    // 3. `strata.key` inside archive -> `MeshError::SigningSeed`!
    assert!(matches!(
        apply_export(
            &mut store_b,
            &pack_custom(&[("strata.key", &[0x11; 32])]),
            None,
            false
        ),
        Err(MeshError::SigningSeed)
    ));

    // 4. Path traversal `../writer.pub` -> `MeshError::SigningSeed`!
    assert!(matches!(
        apply_export(
            &mut store_b,
            &pack_custom(&[("../writer.pub", &[0x22; 32])]),
            None,
            false
        ),
        Err(MeshError::SigningSeed)
    ));

    // 5. Disallowed filename -> `MeshError::Export`!
    assert!(matches!(
        apply_export(
            &mut store_b,
            &pack_custom(&[("evil.sh", b"#!/bin/sh")]),
            None,
            false
        ),
        Err(MeshError::Export(_))
    ));

    // 6. Duplicate filename in archive -> `MeshError::Export` (no silent overwrite)!
    let dup_archive = pack_custom(&[("writer.pub", &[1; 32]), ("writer.pub", &[2; 32])]);
    match apply_export(&mut store_b, &dup_archive, None, false) {
        Err(MeshError::Export(msg)) => assert!(msg.contains("duplicate"), "got: {msg}"),
        other => panic!("expected duplicate entry Export error, got {other:?}"),
    }

    // 7. Trailing bytes after archive -> `MeshError::Export`!
    let mut trailing = valid_export.clone();
    trailing.push(0xFF);
    assert!(matches!(
        apply_export(&mut store_b, &trailing, None, false),
        Err(MeshError::Export(_))
    ));

    // 8. Direct `exchange` (`grant = true`) between `store_a` and `store_b` converges cleanly.
    let report = exchange(&mut store_a, &mut store_b).expect("direct exchange");
    assert!(!report.local.report.denied && !report.remote.report.denied);
    assert_eq!(store_a.mesh_digest(), store_b.mesh_digest());
    assert_eq!(store_b.mesh_upsert_contents().len(), 1);
}

#[test]
fn scheduler_demand_over_cost_and_index_lies_detection() {
    let seg_header = strata::SegmentHeader {
        magic: strata::SEGMENT_MAGIC,
        version: strata::SEGMENT_VERSION,
        segment_id: [0x11; 16],
        prev_segment_hash: strata::GENESIS_PREV_SEGMENT_HASH,
    };
    let payload = b"payload carrying mem-did:key:writerA-001 handle".to_vec();
    let frame = strata::Frame {
        kind: 32,
        payload_blake3: strata::payload_blake3(32, &payload),
        prev_frame_hash: strata::header_hash(&seg_header),
        payload,
    };
    let mut seg_vec = borsh::to_vec(&seg_header).expect("encode header");
    seg_vec.extend_from_slice(&borsh::to_vec(&frame).expect("encode frame"));
    let seg_bytes = seg_vec.as_slice();
    assert!(segment_contains(seg_bytes, "mem-did:key:writerA-001"));
    assert!(!segment_contains(seg_bytes, ""));

    let honest_hint = IndexHint {
        sender: "did:key:writerA".to_string(),
        segment: 1,
        handle: "mem-did:key:writerA-001".to_string(),
    };
    let lying_hint = IndexHint {
        sender: "did:key:writerA".to_string(),
        segment: 1,
        handle: "mem-did:key:writerA-999-missing".to_string(),
    };
    assert!(!index_lies(&honest_hint, seg_bytes));
    assert!(index_lies(&lying_hint, seg_bytes));

    let ranges = vec![
        MissingRange {
            writer: "did:key:expensive".to_string(),
            from_seq: 1,
            to_seq: 10,
            segment: 1,
            bytes: 100_000,
            prefix_bytes: 50_000,
        },
        MissingRange {
            writer: "did:key:highvalue".to_string(),
            from_seq: 1,
            to_seq: 5,
            segment: 2,
            bytes: 500,
            prefix_bytes: 0,
        },
    ];
    let demand = vec![
        Demand {
            record: "rec-1".to_string(),
            handle: "did:key:highvalue/n1".to_string(),
            writer: "did:key:highvalue".to_string(),
        },
        Demand {
            record: "rec-2".to_string(),
            handle: "did:key:expensive/n2".to_string(),
            writer: "did:key:expensive".to_string(),
        },
    ];
    let ranked = schedule(&ranges, &demand, &[]);
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].writer, "did:key:highvalue");
    assert!(ranked[0].score > ranked[1].score);
}

#[tokio::test]
async fn iroh_quic_loopback_session_roundtrips_paired_chain_sync() {
    let dir_server = tempfile::tempdir().expect("dir_server");
    let dir_client = tempfile::tempdir().expect("dir_client");
    let mut server_store = open_mesh_store(dir_server.path());
    let mut client_store = open_mesh_store(dir_client.path());

    pair_two_stores(&mut server_store, &mut client_store, "iroh-loopback-pake");
    ingest_fact(
        &mut server_store,
        "Synced over real QUIC loopback from server",
        30_000,
    );
    ingest_fact(
        &mut client_store,
        "Synced over real QUIC loopback from client",
        31_000,
    );

    let srv_ep = IrohSession::bind_loopback()
        .await
        .expect("bind server iroh");
    let cli_ep = IrohSession::bind_loopback()
        .await
        .expect("bind client iroh");
    assert_eq!(srv_ep.relay(), RelaySetting::Disabled);

    let srv_addrs: Vec<String> = srv_ep.bound.iter().map(ToString::to_string).collect();
    let dial = peer_addr(&srv_ep.endpoint_id(), &srv_addrs).expect("peer_addr");

    let req_bytes = pack_export(&client_store).expect("pack client export");
    let srv_handle = tokio::spawn(async move {
        srv_ep
            .accept_one(|incoming| {
                serve(&mut server_store, incoming, None).map_err(|e| e.to_string())
            })
            .await
            .expect("server accept_one");
        server_store
    });

    let resp_bytes = cli_ep
        .roundtrip(dial, &req_bytes)
        .await
        .expect("client QUIC roundtrip");
    apply_export(&mut client_store, &resp_bytes, None, false).expect("client apply_export");
    let server_store = srv_handle.await.expect("join server");

    assert_eq!(client_store.mesh_digest(), server_store.mesh_digest());
    assert_eq!(client_store.mesh_upsert_contents().len(), 2);
}
