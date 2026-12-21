//! `records` — the on-disk record types round-trip through disk unchanged,
//! and the readers refuse a file whose version is absent, wrong, or whose
//! mirror counts disagree with the body.
//!
//! Why this group exists even though the shipping crates already have
//! unit tests for the same claims:
//!
//! AGENTS.md rule 6: "a load-bearing claim reducible to a residual is
//! not a certificate" unless it is certified independently. Anything that
//! resumes a rollout or replays a frontier reads these two files, so a
//! silent shape drift (e.g. a serde rename, a dropped mirror check) is
//! the exact failure mode the gate exists to catch. The unit tests live
//! in the shipping crate and could be deleted in the same PR that
//! introduces the drift. The certificate lives here, is run by the
//! separate `scripts/verify-certificates.sh` gate, and so the two paths
//! would have to be broken in coordination for the drift to pass.
//!
//! Each certificate is a `match` over the expected outcome: `0.0` when
//! the claim holds, `f64::INFINITY` (via [`failed`]) when a precondition
//! did not run, and `1.0` (via [`exact(false)`]) when the claim was
//! evaluated and did not hold. A widening tolerance would absorb a real
//! break, so every residual here is exact.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_core::{HookEpisode, write_atomic};
use omni_eval::route::RouteRegistry;
use omni_eval::scorecard::{SCORECARD_VERSION, Scorecard};
use omni_eval::{Batch, Reward, RunOutcome};
use omni_graph::{Action, ActionNode, EdgeKind, Graph, GraphSnapshot, GraphUpdate, Node};
use omni_loop::lifecycle::{RUN_LIFECYCLE_VERSION, RunLifecycle, RunState};
use omni_loop::rollout::PatchVerdict;
use omni_loop::RolloutRecord;

use crate::{Certificate, cert, exact, failed};

/// Run the `records` group.
#[must_use]
pub fn run() -> Vec<Certificate> {
    vec![
        rollout_record_round_trips(),
        rollout_record_missing_version_is_refused(),
        rollout_record_wrong_version_is_refused(),
        graph_snapshot_round_trips(),
        graph_snapshot_missing_version_is_refused(),
        graph_snapshot_tampered_mirror_is_refused(),
        route_registry_round_trips(),
        route_registry_missing_version_is_refused(),
        scorecard_round_trips(),
        scorecard_tampered_summary_is_refused(),
        run_lifecycle_round_trips(),
        run_lifecycle_wrong_version_is_refused(),
    ]
}

// ---- scratch dir plumbing, mirroring the atomic group's -----------------

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(name: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "omni-verify-records-{}-{name}-{seq}",
        std::process::id()
    ));
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        if e.kind() != std::io::ErrorKind::NotFound {
            omni_core::note_advisory(
                &format!("clearing scratch {}", dir.display()),
                &omni_core::Error::from(e),
            );
        }
    }
    if let Err(e) = std::fs::create_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("creating scratch {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    dir
}

// ---- fixtures -----------------------------------------------------------

fn sample_verdict() -> PatchVerdict {
    let mut patched = Batch::new();
    patched.record("id-a", RunOutcome::Scored(2.0));
    patched.record("id-b", RunOutcome::Scored(3.0));
    PatchVerdict {
        installed: true,
        refusal: None,
        reward: Reward {
            matched: 2,
            delta: 0.5,
            skipped_for_env: Vec::new(),
            unpaired_baseline: Vec::new(),
            unpaired_patched: Vec::new(),
        },
        patched,
        episodes: vec![
            HookEpisode {
                task_id: "id-a".to_string(),
                score: 2.0,
                status: "done".to_string(),
                turns: 3,
                transcript: "[ok] reconcile".to_string(),
            },
            HookEpisode {
                task_id: "id-b".to_string(),
                score: 3.0,
                status: "done".to_string(),
                turns: 3,
                transcript: "[ok] reindex".to_string(),
            },
        ],
    }
}

fn sample_baseline() -> Batch {
    let mut b = Batch::new();
    b.record("id-a", RunOutcome::Scored(1.5));
    b.record("id-b", RunOutcome::Scored(2.5));
    b
}

fn sample_graph() -> Result<Graph, omni_core::Error> {
    let mut g = Graph::new();
    let a1 = Action::new("read_state", serde_json::json!({ "step": 0 }))?;
    let a2 = Action::new("purge_cache", serde_json::json!({ "step": 1 }))?;
    g.apply(
        &GraphUpdate {
            add_nodes: vec![
                Node::Action(ActionNode::new(a1.clone(), 0, 1)),
                Node::Action(ActionNode::new(a2.clone(), 1, 1)),
            ],
            add_edges: vec![(a2.id.clone(), EdgeKind::Requires, a1.id.clone())],
        },
        1,
    );
    Ok(g)
}

// ---- RolloutRecord -------------------------------------------------------

fn rollout_record_round_trips() -> Certificate {
    let theorem =
        "a RolloutRecord written to disk via write_atomic reads back bit-equal to the original";
    let dir = scratch("rr-roundtrip");
    let path = dir.join("rec.json");
    let residual = match RolloutRecord::from_run(sample_baseline(), sample_verdict()) {
        Ok(rec) => match rec.write(&path) {
            Ok(()) => match RolloutRecord::read(&path) {
                Ok(back) => exact(rec == back),
                Err(e) => failed("rollout_record_round_trips: read", &e.to_string()),
            },
            Err(e) => failed("rollout_record_round_trips: write", &e.to_string()),
        },
        Err(e) => failed("rollout_record_round_trips: build", &e.to_string()),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("cleaning up {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    cert(
        "records",
        "rollout_record_round_trips",
        theorem,
        residual,
        0.0,
    )
}

fn rollout_record_missing_version_is_refused() -> Certificate {
    let theorem = "a rollout record file with no `version` field is refused by the reader, \
                   identically to one with an unknown version (AGENTS.md rule 5)";
    let dir = scratch("rr-no-version");
    let path = dir.join("bad.json");
    // A record body that looks valid except for the missing `version`.
    let body = serde_json::json!({
        "recorded_at_unix": 1,
        "baseline": { "runs": {} },
        "installed": false,
        "refusal": null,
        "reward": {
            "matched": 0, "delta": 0.0,
            "skipped_for_env": [], "unpaired_baseline": [], "unpaired_patched": [],
        },
        "patched": { "runs": {} },
        "episode_summaries": [],
    });
    let residual = match serde_json::to_string(&body) {
        Ok(s) => match write_atomic(&path, &s) {
            Ok(()) => match RolloutRecord::read(&path) {
                Err(omni_core::Error::Format(msg)) => exact(msg.contains("no `version`")),
                Err(other) => {
                    failed(
                        "rollout_record_missing_version_is_refused: unexpected error",
                        &format!("{other}"),
                    )
                }
                Ok(_) => exact(false),
            },
            Err(e) => failed(
                "rollout_record_missing_version_is_refused: write_atomic",
                &e.to_string(),
            ),
        },
        Err(e) => failed(
            "rollout_record_missing_version_is_refused: serde",
            &e.to_string(),
        ),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("cleaning up {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    cert(
        "records",
        "rollout_record_missing_version_is_refused",
        theorem,
        residual,
        0.0,
    )
}

fn rollout_record_wrong_version_is_refused() -> Certificate {
    let theorem = "a rollout record file whose `version` is not this build's is refused, \
                   with the mismatch naming both numbers";
    let dir = scratch("rr-v99");
    let path = dir.join("v99.json");
    let body = serde_json::json!({
        "version": 99,
        "recorded_at_unix": 1,
        "baseline": { "runs": {} },
        "installed": false,
        "refusal": null,
        "reward": {
            "matched": 0, "delta": 0.0,
            "skipped_for_env": [], "unpaired_baseline": [], "unpaired_patched": [],
        },
        "patched": { "runs": {} },
        "episode_summaries": [],
    });
    let residual = match serde_json::to_string(&body) {
        Ok(s) => match write_atomic(&path, &s) {
            Ok(()) => match RolloutRecord::read(&path) {
                Err(omni_core::Error::Format(msg)) => exact(
                    msg.contains("version 99") && msg.contains("supports version 1"),
                ),
                Err(other) => failed(
                    "rollout_record_wrong_version_is_refused: unexpected error",
                    &format!("{other}"),
                ),
                Ok(_) => exact(false),
            },
            Err(e) => failed(
                "rollout_record_wrong_version_is_refused: write_atomic",
                &e.to_string(),
            ),
        },
        Err(e) => failed(
            "rollout_record_wrong_version_is_refused: serde",
            &e.to_string(),
        ),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("cleaning up {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    cert(
        "records",
        "rollout_record_wrong_version_is_refused",
        theorem,
        residual,
        0.0,
    )
}

// ---- GraphSnapshot -------------------------------------------------------

fn graph_snapshot_round_trips() -> Certificate {
    let theorem =
        "a GraphSnapshot written via write_atomic reads back bit-equal to the original";
    let dir = scratch("gs-roundtrip");
    let path = dir.join("snap.json");
    let residual = match sample_graph() {
        Ok(g) => match GraphSnapshot::capture(g) {
            Ok(snap) => match snap.write(&path) {
                Ok(()) => match GraphSnapshot::read(&path) {
                    Ok(back) => exact(snap == back),
                    Err(e) => failed(
                        "graph_snapshot_round_trips: read",
                        &e.to_string(),
                    ),
                },
                Err(e) => failed("graph_snapshot_round_trips: write", &e.to_string()),
            },
            Err(e) => failed("graph_snapshot_round_trips: capture", &e.to_string()),
        },
        Err(e) => failed("graph_snapshot_round_trips: fixture", &e.to_string()),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("cleaning up {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    cert(
        "records",
        "graph_snapshot_round_trips",
        theorem,
        residual,
        0.0,
    )
}

fn graph_snapshot_missing_version_is_refused() -> Certificate {
    let theorem = "a graph snapshot with no `version` field is refused by the reader";
    let dir = scratch("gs-no-version");
    let path = dir.join("bad.json");
    let body = serde_json::json!({
        "recorded_at_unix": 1,
        "node_count": 0,
        "edge_count": 0,
        "last_round": 0,
        "graph": { "nodes": {}, "edges": [], "last_round": 0 },
    });
    let residual = match serde_json::to_string(&body) {
        Ok(s) => match write_atomic(&path, &s) {
            Ok(()) => match GraphSnapshot::read(&path) {
                Err(omni_core::Error::Format(msg)) => exact(msg.contains("no `version`")),
                Err(other) => failed(
                    "graph_snapshot_missing_version_is_refused: unexpected error",
                    &format!("{other}"),
                ),
                Ok(_) => exact(false),
            },
            Err(e) => failed(
                "graph_snapshot_missing_version_is_refused: write_atomic",
                &e.to_string(),
            ),
        },
        Err(e) => failed(
            "graph_snapshot_missing_version_is_refused: serde",
            &e.to_string(),
        ),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("cleaning up {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    cert(
        "records",
        "graph_snapshot_missing_version_is_refused",
        theorem,
        residual,
        0.0,
    )
}

fn graph_snapshot_tampered_mirror_is_refused() -> Certificate {
    let theorem = "a graph snapshot whose mirror count disagrees with its own graph body \
                   is refused (a truncated BTreeMap on replay would look exactly like this)";
    let dir = scratch("gs-tampered");
    let path = dir.join("tampered.json");
    // `node_count = 99` is a lie; the embedded graph has zero nodes.
    let body = serde_json::json!({
        "version": 1,
        "recorded_at_unix": 1,
        "node_count": 99,
        "edge_count": 0,
        "last_round": 0,
        "graph": { "nodes": {}, "edges": [], "last_round": 0 },
    });
    let residual = match serde_json::to_string(&body) {
        Ok(s) => match write_atomic(&path, &s) {
            Ok(()) => match GraphSnapshot::read(&path) {
                Err(omni_core::Error::Format(msg)) => exact(msg.contains("declares node_count=99")),
                Err(other) => failed(
                    "graph_snapshot_tampered_mirror_is_refused: unexpected error",
                    &format!("{other}"),
                ),
                Ok(_) => exact(false),
            },
            Err(e) => failed(
                "graph_snapshot_tampered_mirror_is_refused: write_atomic",
                &e.to_string(),
            ),
        },
        Err(e) => failed(
            "graph_snapshot_tampered_mirror_is_refused: serde",
            &e.to_string(),
        ),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(
            &format!("cleaning up {}", dir.display()),
            &omni_core::Error::from(e),
        );
    }
    cert(
        "records",
        "graph_snapshot_tampered_mirror_is_refused",
        theorem,
        residual,
        0.0,
    )
}

// ---- RouteRegistry, Scorecard, RunLifecycle -----------------------------

fn sample_digest(ch: char) -> String {
    format!("sha256:{}", std::iter::repeat_n(ch, 64).collect::<String>())
}

fn route_registry_sample_json() -> serde_json::Value {
    serde_json::json!({
        "version": 1,
        "routes": [{
            "name": "nina",
            "provider": "raw_model",
            "designation": "research-demo",
            "pin": {
                "model_digest": sample_digest('a'),
                "context_len": 1024,
                "profile": {"decode": "greedy-t0"}
            },
            "floor": {
                "metric": "exact-through-eos",
                "min_accuracy": 0.5,
                "min_cases": 100
            }
        }]
    })
}

fn route_registry_round_trips() -> Certificate {
    let theorem = "a valid RouteRegistry round-trips through JSON and preserves its route count and version";
    let text = match serde_json::to_string(&route_registry_sample_json()) {
        Ok(s) => s,
        Err(e) => return cert("records", "route_registry_round_trips", theorem, failed("serialize", &e.to_string()), 0.0),
    };
    let residual = match RouteRegistry::from_json(&text) {
        Ok(reg) => match serde_json::to_string(&reg) {
            Ok(again) => match RouteRegistry::from_json(&again) {
                Ok(back) => exact(reg == back && back.version == 1 && back.routes.len() == 1),
                Err(e) => failed("re-parse", &e.to_string()),
            },
            Err(e) => failed("re-serialize", &e.to_string()),
        },
        Err(e) => failed("parse", &e.to_string()),
    };
    cert("records", "route_registry_round_trips", theorem, residual, 0.0)
}

fn route_registry_missing_version_is_refused() -> Certificate {
    let theorem = "a RouteRegistry without `version` is refused identically to an unknown version";
    let bad = serde_json::json!({ "routes": [] });
    let text = match serde_json::to_string(&bad) {
        Ok(s) => s,
        Err(e) => return cert("records", "route_registry_missing_version_is_refused", theorem, failed("serialize", &e.to_string()), 0.0),
    };
    let residual = match RouteRegistry::from_json(&text) {
        Err(omni_core::Error::ContractVersion { .. }) | Err(omni_core::Error::Format(_)) => exact(true),
        Err(other) => failed("unexpected error kind", &other.to_string()),
        Ok(_) => exact(false),
    };
    cert("records", "route_registry_missing_version_is_refused", theorem, residual, 0.0)
}

fn sample_scorecard() -> Result<Scorecard, omni_core::Error> {
    use omni_eval::route::AnswerProvider;
    use omni_eval::scorecard::{CaseOutcome, CaseRecord, RunHeader, Split};
    Scorecard::new(
        RunHeader {
            route: "nina".into(),
            split: Split::Heldout,
            metric: "exact-through-eos".into(),
            dataset_digest: sample_digest('b'),
            model_digest: sample_digest('a'),
            inference_profile: std::collections::BTreeMap::new(),
            abstain: None,
        },
        vec!["c1".into(), "c2".into()],
        vec![
            CaseRecord {
                id: "c1".into(),
                domain: "coding/rust".into(),
                outcome: CaseOutcome::Correct,
                provider: AnswerProvider::RawModel,
                confidence: Some(0.9),
                fallback: None,
                detail: None,
            },
            CaseRecord {
                id: "c2".into(),
                domain: "coding/rust".into(),
                outcome: CaseOutcome::Wrong,
                provider: AnswerProvider::RawModel,
                confidence: Some(0.4),
                fallback: None,
                detail: None,
            },
        ],
    )
}

fn scorecard_round_trips() -> Certificate {
    let theorem = "a reconciled Scorecard round-trips through JSON unchanged and keeps its version";
    let residual = match sample_scorecard() {
        Ok(card) => match serde_json::to_string(&card) {
            Ok(text) => match Scorecard::from_json(&text) {
                Ok(back) => exact(back == card && back.version == SCORECARD_VERSION),
                Err(e) => failed("parse", &e.to_string()),
            },
            Err(e) => failed("serialize", &e.to_string()),
        },
        Err(e) => failed("build fixture", &e.to_string()),
    };
    cert("records", "scorecard_round_trips", theorem, residual, 0.0)
}

fn scorecard_tampered_summary_is_refused() -> Certificate {
    let theorem = "a Scorecard whose stored tally disagrees with its own case rows is refused";
    let residual = match sample_scorecard().and_then(|card| serde_json::to_value(&card).map_err(omni_core::Error::from)) {
        Ok(mut value) => {
            let Some(correct) = value.pointer_mut("/providers/raw_model/outcomes/correct") else {
                return cert(
                    "records",
                    "scorecard_tampered_summary_is_refused",
                    theorem,
                    failed("tamper", "pointer /providers/raw_model/outcomes/correct missing"),
                    0.0,
                );
            };
            *correct = serde_json::json!(99);
            match serde_json::to_string(&value) {
                Ok(text) => match Scorecard::from_json(&text) {
                    Err(_) => exact(true),
                    Ok(_) => exact(false),
                },
                Err(e) => failed("serialize", &e.to_string()),
            }
        }
        Err(e) => failed("build fixture", &e.to_string()),
    };
    cert("records", "scorecard_tampered_summary_is_refused", theorem, residual, 0.0)
}

fn run_lifecycle_round_trips() -> Certificate {
    let theorem = "a RunLifecycle written via write_atomic reads back equal with matching version";
    let dir = scratch("lc-roundtrip");
    let path = dir.join("life.json");
    let record = RunLifecycle {
        version: RUN_LIFECYCLE_VERSION,
        run_id: "cert-run".into(),
        state: RunState::Complete,
        pid: Some(std::process::id()),
        started_unix: 10,
        heartbeat_unix: 20,
        ended_unix: Some(25),
        steps_completed: 4,
        last_durable_step: Some("step-4".into()),
        detail: None,
    };
    let residual = match record.write(&path) {
        Ok(()) => match RunLifecycle::read(&path) {
            Ok(back) => exact(back == record),
            Err(e) => failed("read", &e.to_string()),
        },
        Err(e) => failed("write", &e.to_string()),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(&format!("cleaning up {}", dir.display()), &omni_core::Error::from(e));
    }
    cert("records", "run_lifecycle_round_trips", theorem, residual, 0.0)
}

fn run_lifecycle_wrong_version_is_refused() -> Certificate {
    let theorem = "a RunLifecycle with an unknown version is refused by RunLifecycle::read";
    let dir = scratch("lc-v77");
    let path = dir.join("v77.json");
    let bad = serde_json::json!({
        "version": 77,
        "run_id": "bad",
        "state": "complete",
        "started_unix": 1,
        "heartbeat_unix": 1,
        "steps_completed": 0
    });
    let residual = match serde_json::to_string(&bad).map_err(omni_core::Error::from).and_then(|s| write_atomic(&path, &s)) {
        Ok(()) => match RunLifecycle::read(&path) {
            Err(_) => exact(true),
            Ok(_) => exact(false),
        },
        Err(e) => failed("write fixture", &e.to_string()),
    };
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        omni_core::note_advisory(&format!("cleaning up {}", dir.display()), &omni_core::Error::from(e));
    }
    cert("records", "run_lifecycle_wrong_version_is_refused", theorem, residual, 0.0)
}
