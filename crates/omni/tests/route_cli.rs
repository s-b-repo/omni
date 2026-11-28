#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![forbid(unsafe_code)]
#![cfg(unix)]

//! Route registry, pin check, attribution, scorecards and lifecycle through
//! the real binary, with a packaged negative-control backend: a stand-in
//! `dblocks` that is well-formed, correctly pinned, and always answers "A".

use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use omni_core::{Error, canonical_bytes, file_digest, note_advisory, sha256_digest};
use serde_json::{Value, json};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Result<Self, Error> {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!("omni-route-cli-{}-{}", std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
    fn text(&self, name: &str) -> String { self.path(name).to_string_lossy().into_owned() }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) { note_advisory("removing route CLI fixture", &Error::from(error)); }
    }
}

/// Packages the negative control: generator, state sidecar, tokenizer and a
/// backend script that reports the prompt length and answers "A".
fn package(scratch: &Scratch, extra: &str) -> Result<Value, Error> {
    fs::write(scratch.path("gen.mpk"), b"negative-control generator weights")?;
    fs::write(scratch.path("tok.mpk"), b"negative-control tokenizer")?;
    fs::create_dir(scratch.path("gen.state"))?;
    let config = json!({"model": {"prompt_len": 128, "levels": 2}});
    fs::write(scratch.path("gen.state/state.json"), json!({"kind": "ncm-generator", "step": 5, "config": config}).to_string())?;
    let script = format!(
        "#!/bin/sh\necho call >> \"$(dirname \"$0\")/calls\"\nn=$(wc -c | tr -d ' ')\nprintf '{{\"prompt_bytes\":%s,\"text\":[\"A\"]{extra}}}\\n' \"$n\"\n"
    );
    fs::write(scratch.path("dblocks"), script)?;
    fs::set_permissions(scratch.path("dblocks"), fs::Permissions::from_mode(0o755))?;
    Ok(json!({
        "model_digest": file_digest(&scratch.path("gen.mpk"))?,
        "config_digest": sha256_digest(&canonical_bytes(&config)?),
        "tokenizer_digest": file_digest(&scratch.path("tok.mpk"))?,
        "context_len": 128,
        "profile": {"decode": "greedy-t0", "backend": "default"},
    }))
}

fn registry(scratch: &Scratch, pin: &Value, evidence: Option<Value>, abstain: Option<Value>) -> Result<(), Error> {
    let mut route = json!({
        "name": "nina-negative", "provider": "raw_model", "designation": "qualified", "pin": pin,
        "floor": {"metric": "exact-through-eos", "min_accuracy": 0.5, "min_cases": 8},
    });
    if let Some(evidence) = evidence { route["evidence"] = evidence; }
    if let Some(abstain) = abstain { route["abstain"] = abstain; }
    fs::write(scratch.path("routes.json"), json!({"version": 1, "routes": [route]}).to_string())?;
    Ok(())
}

fn omni(scratch: &Scratch, args: &[&str], stdin: &str) -> Result<Output, Error> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_omni"))
        .args(args)
        .current_dir(&scratch.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut input) = child.stdin.take() {
        input.write_all(stdin.as_bytes())?;
    }
    Ok(child.wait_with_output()?)
}

fn native(scratch: &Scratch) -> Vec<String> {
    ["--binary", &scratch.text("dblocks"), "--generator", &scratch.text("gen.mpk"), "--tokenizer", &scratch.text("tok.mpk")]
        .map(str::to_string)
        .to_vec()
}

fn calls(scratch: &Scratch) -> usize {
    fs::read_to_string(scratch.path("calls")).map(|text| text.lines().count()).unwrap_or(0)
}

fn stdout_json(output: &Output) -> Result<Value, Error> {
    Ok(serde_json::from_slice(&output.stdout)?)
}

#[test]
fn negative_control_passes_transport_and_fails_capability() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    let pin = package(&scratch, "")?;
    registry(&scratch, &pin, None, None)?;
    let base = native(&scratch);
    let mut routed: Vec<&str> = ["model", "nina"].into_iter().chain(base.iter().map(String::as_str)).collect();
    // Default output is unchanged: no route block unless asked for.
    let plain = omni(&scratch, &routed, "Which letter?")?;
    assert!(plain.status.success(), "{}", String::from_utf8_lossy(&plain.stderr));
    assert!(stdout_json(&plain)?.get("route").is_none());
    let (registry_path, route) = (scratch.text("routes.json"), "nina-negative");
    routed.extend(["--registry", &registry_path, "--route", route]);
    let served = omni(&scratch, &routed, "Which letter?")?;
    assert!(served.status.success(), "{}", String::from_utf8_lossy(&served.stderr));
    let report = stdout_json(&served)?;
    assert_eq!(report["generation"]["text"][0], "A", "transport works");
    assert_eq!(report["route"]["route"], route);
    assert_eq!(report["route"]["designation"], "research-demo", "no evidence: never presented as qualified");
    assert_eq!(report["route"]["pin_verified"], true);
    assert_eq!(report["route"]["provider"], "raw_model");
    assert_eq!(report["route"]["model_digest"], pin["model_digest"]);
    assert_eq!(report["route"]["inference_profile"]["decode"], "greedy-t0");
    assert_eq!(report["route"]["fallback"], Value::Null);
    assert_eq!(report["route"]["abstention"], "disabled");

    // A held-out run with per-case accounting and a heartbeat.
    let cases: String = (0..8)
        .map(|index| {
            let (expected, domain) = (["A", "B", "C", "D"][index % 4], if index < 4 { "science" } else { "general" });
            format!("{}\n", json!({"id": format!("arc-{index}"), "domain": domain, "prompt": format!("Question {index}"), "expected": expected}))
        })
        .collect();
    fs::write(scratch.path("heldout.jsonl"), cases)?;
    let (dataset, out, life) = (scratch.text("heldout.jsonl"), scratch.text("card.json"), scratch.text("life.json"));
    let mut eval: Vec<&str> = vec!["route", "eval", "--registry", &registry_path, "--route", route, "--dataset", &dataset, "--split", "heldout", "--out", &out, "--lifecycle", &life];
    eval.extend(base.iter().map(String::as_str));
    let evaluated = omni(&scratch, &eval, "")?;
    assert!(evaluated.status.success(), "{}", String::from_utf8_lossy(&evaluated.stderr));
    let card: Value = serde_json::from_str(&fs::read_to_string(scratch.path("card.json"))?)?;
    assert_eq!(card["sampled"].as_array().map(Vec::len), Some(8));
    assert_eq!(card["providers"]["raw_model"]["outcomes"]["correct"], 2);
    assert_eq!(card["providers"]["raw_model"]["outcomes"]["wrong"], 6);
    assert_eq!(card["dataset_digest"], json!(file_digest(&scratch.path("heldout.jsonl"))?));
    assert!(card.get("accuracy").is_none(), "no merged number");
    assert!(String::from_utf8_lossy(&evaluated.stdout).contains("research-demo"));
    let again = omni(&scratch, &eval, "")?;
    assert!(!again.status.success(), "a scorecard is never overwritten");
    let status = omni(&scratch, &["lifecycle", &life], "")?;
    assert!(status.status.success());
    assert!(String::from_utf8_lossy(&status.stdout).contains("complete (recorded complete"));

    // Record the evidence: the route is declared qualified, so check refuses.
    let evidence = json!({
        "kind": "functional_heldout", "metric": "exact-through-eos", "dataset_digest": card["dataset_digest"],
        "model_digest": card["model_digest"], "provider": "raw_model", "outcomes": card["providers"]["raw_model"]["outcomes"],
        "scorecard": out,
    });
    registry(&scratch, &pin, Some(evidence), None)?;
    let checked = omni(&scratch, &["route", "check", "--registry", &registry_path], "")?;
    assert_eq!(checked.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&checked.stderr).contains("nina-negative"));
    assert!(String::from_utf8_lossy(&checked.stdout).contains("2/8 = 0.2500"));
    let listed = omni(&scratch, &["route", "list", "--registry", &registry_path, "--json"], "")?;
    assert!(listed.status.success());
    assert_eq!(stdout_json(&listed)?[0]["effective"], "research-demo");

    // Reconciliation against the sampled list, and its control.
    fs::write(scratch.path("ids.txt"), (0..8).map(|index| format!("arc-{index}\n")).collect::<String>())?;
    let ids = scratch.text("ids.txt");
    assert!(omni(&scratch, &["route", "reconcile", "--scorecard", &out, "--sampled", &ids], "")?.status.success());
    fs::write(scratch.path("ids.txt"), "arc-0\narc-1\narc-99\n")?;
    let mismatch = omni(&scratch, &["route", "reconcile", "--scorecard", &out, "--sampled", &ids], "")?;
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("missing"));
    Ok(())
}

#[test]
fn an_incompatible_backend_is_refused_before_it_answers() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    let mut pin = package(&scratch, "")?;
    pin["model_digest"] = json!(sha256_digest(b"the step-24 checkpoint the registry promised"));
    pin["context_len"] = json!(256);
    registry(&scratch, &pin, None, None)?;
    let base = native(&scratch);
    let registry_path = scratch.text("routes.json");
    let mut args: Vec<&str> = ["model", "nina"].into_iter().chain(base.iter().map(String::as_str)).collect();
    args.extend(["--registry", &registry_path, "--route", "nina-negative"]);
    let refused = omni(&scratch, &args, "Which letter?")?;
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("pin mismatch") && stderr.contains("model_digest") && stderr.contains("context_len"), "{stderr}");
    assert!(refused.stdout.is_empty(), "no low-quality output is returned");
    assert_eq!(calls(&scratch), 0, "the backend never ran");
    let mut pin_args = vec!["route", "pin", "--registry", &registry_path, "--route", "nina-negative"];
    pin_args.extend(base.iter().skip(2).map(String::as_str));
    let pinned = omni(&scratch, &pin_args, "")?;
    assert_eq!(pinned.status.code(), Some(1));
    assert_eq!(stdout_json(&pinned)?["compatible"], false);
    Ok(())
}

#[test]
fn backend_confidence_below_the_route_threshold_abstains() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    let pin = package(&scratch, ",\"confidence\":0.2")?;
    let policy = json!({"threshold": 0.5, "tuned_on": sha256_digest(b"dev set"), "target_risk": 0.1});
    registry(&scratch, &pin, None, Some(policy))?;
    let base = native(&scratch);
    let registry_path = scratch.text("routes.json");
    let mut args: Vec<&str> = ["model", "nina"].into_iter().chain(base.iter().map(String::as_str)).collect();
    args.extend(["--registry", &registry_path, "--route", "nina-negative"]);
    let output = omni(&scratch, &args, "Which letter?")?;
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report = stdout_json(&output)?;
    assert_eq!(report["route"]["abstention"], "abstained");
    assert_eq!(report["route"]["confidence"], 0.2);
    assert_eq!(report["generation"], Value::Null, "an abstained answer is not presented as the answer");
    assert_eq!(report["withheld_generation"]["text"][0], "A");
    Ok(())
}

#[test]
fn a_dead_run_reads_as_interrupted_not_running() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    let mut child = Command::new("true").spawn()?;
    let pid = child.id();
    child.wait()?;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or(0);
    let record = json!({"version": 1, "run_id": "killed", "state": "running", "pid": pid, "started_unix": now, "heartbeat_unix": now, "steps_completed": 3, "last_durable_step": "arc-2"});
    fs::write(scratch.path("life.json"), record.to_string())?;
    let life = scratch.text("life.json");
    let output = omni(&scratch, &["lifecycle", &life, "--json"], "")?;
    assert_eq!(output.status.code(), Some(1));
    let observed = stdout_json(&output)?;
    assert_eq!((observed["recorded"].as_str(), observed["state"].as_str()), (Some("running"), Some("interrupted")));
    assert_eq!(observed["last_durable_step"], "arc-2");
    Ok(())
}
