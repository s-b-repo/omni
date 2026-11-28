#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_core::{note_advisory, Error, HookPacket};
use omni_graph::{ActionStatus, GraphSnapshot};
use omni_loop::RolloutRecord;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Self, Error> {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!("omni-rollout-cli-{pid}-{sequence}"));
        fs::create_dir(&directory)?;
        Ok(Self(directory))
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_omni"));
        command.current_dir(&self.0).arg("rollout");
        command
    }

    fn run(&self, args: &[&str], code: i32) -> Result<Output, Error> {
        let output = self.command().args(args).output()?;
        assert_eq!(
            output.status.code(),
            Some(code),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(output)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            note_advisory(
                "removing rollout CLI scratch directory",
                &Error::from(error),
            );
        }
    }
}

#[test]
fn the_demo_writes_relative_outputs_and_records_the_detour() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    scratch.run(
        &[
            "--out",
            "record.json",
            "--packet-out",
            "packet.json",
            "--graph-out",
            "graph.json",
        ],
        0,
    )?;
    let record = RolloutRecord::read(&scratch.0.join("record.json"))?;
    let packet: HookPacket =
        serde_json::from_str(&fs::read_to_string(scratch.0.join("packet.json"))?)?;
    let snapshot = GraphSnapshot::read(&scratch.0.join("graph.json"))?;
    assert!(record.installed);
    assert_eq!(record.reward.matched, 2);
    assert_eq!(record.reward.delta, 1.0);
    packet.validate()?;
    assert_eq!(packet.episodes.len(), 2);
    assert!(packet.signals.contains(&("status:loop".into(), 2)));
    let nodes = snapshot.graph.nodes();
    let actions: Vec<_> = nodes.iter().filter_map(|node| node.as_action()).collect();
    assert_eq!(actions.iter().filter(|node| node.action.tool == "purge_cache" && node.status == ActionStatus::Blocked).count(), 2);
    assert_eq!(
        actions
            .iter()
            .filter(|node| node.action.tool == "skip_cache_rebuild"
                && node.status == ActionStatus::Done)
            .count(),
        2
    );
    Ok(())
}

#[test]
fn task_fixtures_and_patch_stdin_use_typed_graph_evidence() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    fs::write(
        scratch.0.join("tasks.json"),
        r#"{
        "version":1, "tasks":[{"input":"review the local report","steps":[
            {"tool":"read_details","credit":0.5},
            {"tool":"read","credit":1,"requires":"prepare"}
        ]}]
    }"#,
    )?;
    let mut child = scratch
        .command()
        .args([
            "--tasks-file",
            "tasks.json",
            "--out",
            "record.json",
            "--graph-out",
            "graph.json",
            "--patch-stdin",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| Error::Format("expected piped patch stdin".into()))?;
    stdin.write_all(br#"{"version":1,"name":"control","rules":[]}"#)?;
    drop(stdin);
    let output = child.wait_with_output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let record = RolloutRecord::read(&scratch.0.join("record.json"))?;
    assert_eq!(record.reward.matched, 1);
    assert_eq!(record.reward.delta, 0.0);
    let snapshot = GraphSnapshot::read(&scratch.0.join("graph.json"))?;
    let nodes = snapshot.graph.nodes();
    let queued = nodes
        .iter()
        .filter_map(|node| node.as_action())
        .find(|node| node.action.tool == "read");
    assert_eq!(queued.map(|node| node.status), Some(ActionStatus::Queued));
    Ok(())
}

#[test]
fn a_refused_patch_writes_the_record_and_preserves_any_existing_graph() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    let graph_path = scratch.0.join("graph.json");
    fs::write(&graph_path, "prior graph")?;
    fs::write(
        scratch.0.join("patch.json"),
        r#"{"version":2,"name":"future","rules":[]}"#,
    )?;
    scratch.run(
        &[
            "--out",
            "record.json",
            "--graph-out",
            "graph.json",
            "--patch-file",
            "patch.json",
        ],
        1,
    )?;
    let record = RolloutRecord::read(&scratch.0.join("record.json"))?;
    assert!(!record.installed);
    assert_eq!(record.reward.matched, 0);
    assert!(record
        .refusal
        .is_some_and(|refusal| refusal.contains("contract version 2")));
    assert_eq!(fs::read_to_string(graph_path)?, "prior graph");
    Ok(())
}

#[test]
fn the_cli_reports_bad_flags_and_protects_inputs_and_outputs() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    scratch.run(&["--help"], 0)?;
    scratch.run(&["--patch-stdin"], 2)?;
    scratch.run(&["--out", "--graph-out", "graph.json"], 2)?;
    scratch.run(&["--out", "first.json", "--out", "second.json"], 2)?;
    let output = scratch.run(&["--out", "record.json", "--graph-out", "./record.json"], 1)?;
    assert!(String::from_utf8_lossy(&output.stderr).contains("same output"));
    assert!(!scratch.0.join("record.json").exists());

    let patch = r#"{"version":1,"name":"control","rules":[]}"#;
    let patch_path = scratch.0.join("patch.json");
    fs::write(&patch_path, patch)?;
    let output = scratch.run(&["--out", "./patch.json", "--patch-file", "patch.json"], 1)?;
    assert!(String::from_utf8_lossy(&output.stderr).contains("would replace input"));
    assert_eq!(fs::read_to_string(patch_path)?, patch);
    Ok(())
}

#[test]
fn task_fixtures_refuse_missing_and_future_versions() -> Result<(), Error> {
    let scratch = Scratch::new()?;
    let path = scratch.0.join("tasks.json");
    for (fixture, version) in [(r#"{"tasks":[]}"#, 0), (r#"{"version":2,"tasks":[]}"#, 2)] {
        fs::write(&path, fixture)?;
        let output = scratch.run(&["--out", "record.json", "--tasks-file", "tasks.json"], 1)?;
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.contains(&format!("contract version {version} for RolloutTaskFile")),
            "{error}"
        );
        assert!(!scratch.0.join("record.json").exists());
    }
    Ok(())
}
