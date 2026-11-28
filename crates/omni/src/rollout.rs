//! Evaluate declarative patches against a frozen, scripted task suite.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use omni_core::{check_version, write_atomic, Context, Error, HookPacket};
use omni_loop::rollout::{evaluate_patch, evaluate_patch_with_graph, rollout, Step, Task};
use omni_loop::RolloutRecord;
use serde::Deserialize;

use crate::cli::Usage;

const TASK_FILE_VERSION: u32 = 1;

const DEMO_PATCH: &str = r#"{
    "version": 1, "name": "do-not-purge-before-reconcile",
    "rules": [
        {"at": "on_before_action", "when": {"kind": "status_equals", "status": "purge_cache"},
         "effect": {"kind": "deny", "reason": "purging the cache invalidated the reconciliation state in every failed episode; use the skip path"}},
        {"at": "on_init", "when": {"kind": "signal_at_least", "key": "status:loop", "at_least": 2},
         "effect": {"kind": "annotate", "note": "baseline looped on both tasks; gating the trap step"}}
    ]
}"#;

pub fn dispatch(args: &[String]) -> Result<ExitCode, Error> {
    if args == ["--help"] || args == ["-h"] {
        println!(
            "\
Usage: omni rollout --out PATH [--tasks-file PATH] [--patch-file PATH | --patch-stdin]
                    [--packet-out PATH] [--graph-out PATH]

Run a scripted baseline and evaluate a declarative patch.

  --out PATH         Write the rollout record as JSON.
  --tasks-file PATH  Read a version 1 task fixture. Default is the built-in demo.
  --patch-file PATH  Read patch JSON from a file. Default is the built-in patch.
  --patch-stdin      Read patch JSON from stdin.
  --packet-out PATH  Write the baseline failure packet as JSON.
  --graph-out PATH   Write the patched arm's action decisions as a graph.

Exit 0 for an installed patch, 1 for a refused patch or run failure, 2 for invalid
arguments. The rollout record includes refusals. A refused patch has no graph."
        );
        return Ok(ExitCode::SUCCESS);
    }
    let flags = match parse_flags(args) {
        Ok(flags) => flags,
        Err(Usage(message)) => {
            eprintln!("omni rollout: {message}\nTry 'omni rollout --help'.");
            return Ok(ExitCode::from(2));
        }
    };
    flags.validate_paths()?;
    let tasks = match &flags.tasks_file {
        Some(path) => read_tasks(path)?,
        None => demo_tasks(),
    };
    let patch_text = flags.patch.read()?;

    let (baseline, episodes) = rollout(&tasks, None).ctx(|| "running the baseline".into())?;
    println!(
        "baseline: {} tasks, {} episodes",
        baseline.len(),
        episodes.len()
    );
    for episode in &episodes {
        let short_id: String = episode.task_id.chars().take(10).collect();
        println!(
            "  [{short_id}] status={} turns={} score={:.2}",
            episode.status, episode.turns, episode.score
        );
    }

    let failures: Vec<_> = episodes
        .into_iter()
        .filter(|episode| episode.status != "done")
        .collect();
    let summary = format!(
        "{} of {} scripted tasks ended unfinished",
        failures.len(),
        baseline.len()
    );
    let packet = HookPacket::new("scripted", &summary, failures);
    let evaluation = (&baseline, &packet);
    let (verdict, graph) = if flags.graph_out.is_some() {
        evaluate_patch_with_graph(evaluation, &patch_text, &tasks)
    } else {
        evaluate_patch(evaluation, &patch_text, &tasks).map(|verdict| (verdict, None))
    }
    .ctx(|| "evaluating the patch".into())?;
    let installed = verdict.installed;
    if let Some(refusal) = &verdict.refusal {
        eprintln!("patch: installed=false ({refusal})");
    } else {
        println!("patch: installed={installed}");
    }
    println!(
        "reward: matched={} delta={:.4} skipped_env={} unpaired_baseline={} unpaired_patched={}",
        verdict.reward.matched,
        verdict.reward.delta,
        verdict.reward.skipped_for_env.len(),
        verdict.reward.unpaired_baseline.len(),
        verdict.reward.unpaired_patched.len(),
    );

    let record = RolloutRecord::from_run(baseline, verdict)?;
    record
        .write(&flags.out)
        .ctx(|| format!("writing {}", flags.out.display()))?;
    println!("wrote {} (version {})", flags.out.display(), record.version);
    if let Some(path) = &flags.packet_out {
        write_atomic(path, &serde_json::to_string_pretty(&packet)?)
            .ctx(|| format!("writing {}", path.display()))?;
        println!(
            "wrote {} ({} baseline failures)",
            path.display(),
            packet.episodes.len()
        );
    }
    if let Some(path) = &flags.graph_out {
        if let Some(snapshot) = graph {
            snapshot
                .write(path)
                .ctx(|| format!("writing {}", path.display()))?;
            println!(
                "wrote {} (version {}, nodes={}, edges={})",
                path.display(),
                snapshot.version,
                snapshot.node_count,
                snapshot.edge_count
            );
        } else {
            eprintln!("omni rollout: graph skipped because the patch was refused");
        }
    }
    Ok(if installed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

struct Flags {
    out: PathBuf,
    graph_out: Option<PathBuf>,
    packet_out: Option<PathBuf>,
    tasks_file: Option<PathBuf>,
    patch: PatchSource,
}

impl Flags {
    fn validate_paths(&self) -> Result<(), Error> {
        let mut outputs = BTreeMap::new();
        for (flag, path) in [
            ("--out", Some(self.out.as_path())),
            ("--graph-out", self.graph_out.as_deref()),
            ("--packet-out", self.packet_out.as_deref()),
        ] {
            let Some(path) = path else { continue };
            let location = named_path(path)?;
            if location.is_dir() {
                return Err(Error::Format(format!(
                    "{flag} points to a directory: {}",
                    path.display()
                )));
            }
            if let Some(prior) = outputs.insert(location, flag) {
                return Err(Error::Format(format!(
                    "{flag} and {prior} name the same output: {}",
                    path.display()
                )));
            }
        }
        for path in self
            .tasks_file
            .as_deref()
            .into_iter()
            .chain(self.patch.path())
        {
            let named = named_path(path)?;
            let target = path
                .canonicalize()
                .ctx(|| format!("resolving input {}", path.display()))?;
            if let Some(flag) = outputs.get(&named).or_else(|| outputs.get(&target)) {
                return Err(Error::Format(format!(
                    "{flag} would replace input {}",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

fn named_path(path: &Path) -> Result<PathBuf, Error> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::Format(format!("{} needs a file name", path.display())))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = parent
        .canonicalize()
        .ctx(|| format!("resolving directory for {}", path.display()))?;
    Ok(parent.join(name))
}

fn parse_flags(args: &[String]) -> Result<Flags, Usage> {
    let mut out = None;
    let mut graph_out = None;
    let mut packet_out = None;
    let mut tasks_file = None;
    let mut patch_file = None;
    let mut patch_stdin = false;
    let mut args = args.iter().map(String::as_str);

    while let Some(flag) = args.next() {
        let slot = match flag {
            "--out" => &mut out,
            "--graph-out" => &mut graph_out,
            "--packet-out" => &mut packet_out,
            "--tasks-file" => &mut tasks_file,
            "--patch-file" => &mut patch_file,
            "--patch-stdin" if !patch_stdin => {
                patch_stdin = true;
                continue;
            }
            "--patch-stdin" => return Err(Usage::new("--patch-stdin was provided more than once")),
            other => return Err(Usage::new(format!("unknown option {other:?}"))),
        };
        if slot.is_some() {
            return Err(Usage::new(format!("{flag} was provided more than once")));
        }
        let value = args
            .next()
            .filter(|arg| !arg.starts_with('-') && !arg.is_empty())
            .ok_or_else(|| Usage::new(format!("{flag} needs a path")))?;
        *slot = Some(PathBuf::from(value));
    }
    let patch = match (patch_file, patch_stdin) {
        (Some(_), true) => {
            return Err(Usage::new(
                "--patch-file and --patch-stdin are mutually exclusive",
            ))
        }
        (Some(path), false) => PatchSource::File(path),
        (None, true) => PatchSource::Stdin,
        (None, false) => PatchSource::Demo,
    };
    Ok(Flags {
        out: out.ok_or_else(|| Usage::new("--out <path> is required"))?,
        graph_out,
        packet_out,
        tasks_file,
        patch,
    })
}

enum PatchSource {
    File(PathBuf),
    Stdin,
    Demo,
}

impl PatchSource {
    fn path(&self) -> Option<&Path> {
        match self {
            Self::File(path) => Some(path),
            Self::Stdin | Self::Demo => None,
        }
    }

    fn read(&self) -> Result<String, Error> {
        match self {
            Self::File(path) => {
                let patch = std::fs::read_to_string(path)
                    .ctx(|| format!("reading patch {}", path.display()))?;
                println!("patch: read {} bytes from {}", patch.len(), path.display());
                Ok(patch)
            }
            Self::Stdin => {
                let mut patch = String::new();
                std::io::stdin()
                    .lock()
                    .read_to_string(&mut patch)
                    .ctx(|| "reading patch from stdin".into())?;
                println!("patch: read {} bytes from stdin", patch.len());
                Ok(patch)
            }
            Self::Demo => {
                println!("patch: using built-in demo");
                Ok(DEMO_PATCH.to_string())
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskFile {
    #[serde(default)]
    version: u32,
    tasks: Vec<Task>,
}

fn read_tasks(path: &Path) -> Result<Vec<Task>, Error> {
    let file = File::open(path).ctx(|| format!("opening task fixture {}", path.display()))?;
    let fixture: TaskFile = serde_json::from_reader(BufReader::new(file))
        .ctx(|| format!("reading task fixture {}", path.display()))?;
    check_version("RolloutTaskFile", fixture.version, TASK_FILE_VERSION)
        .ctx(|| format!("reading task fixture {}", path.display()))?;
    if fixture.tasks.is_empty() {
        return Err(Error::Format(format!(
            "task fixture {} needs at least one task",
            path.display()
        )));
    }
    for (index, task) in fixture.tasks.iter().enumerate() {
        if task.input.trim().is_empty() || task.steps.is_empty() {
            return Err(Error::Format(format!(
                "task {} in {} needs input text and at least one step",
                index + 1,
                path.display()
            )));
        }
    }
    Ok(fixture.tasks)
}

fn demo_tasks() -> Vec<Task> {
    [
        ("reconcile the ledger after the failed import", "reconcile"),
        ("rebuild the index after the schema migration", "reindex"),
    ]
    .into_iter()
    .map(|(input, final_step)| Task {
        input: input.to_string(),
        steps: vec![
            step("read_state", None, None),
            step("purge_cache", Some("skip_cache_rebuild"), None),
            step(final_step, None, Some("skip_cache_rebuild")),
        ],
    })
    .collect()
}

fn step(tool: &str, fallback: Option<&str>, requires: Option<&str>) -> Step {
    Step {
        tool: tool.to_string(),
        credit: 1.0,
        fallback: fallback.map(str::to_string),
        requires: requires.map(str::to_string),
    }
}
