//! Offline review and Harness-R1 candidate export. These commands do not
//! contact a provider and never claim a live rerun reward.

use std::path::PathBuf;
use std::process::ExitCode;

use omni_core::{Error, HookPacket};
use omni_loop::adaptive::AdaptiveHarness;

use crate::{control::{Store, read_json}, workspace::Workspace};

#[derive(Default)]
struct Flags { root: Option<PathBuf>, path: Option<String>, packet: Option<PathBuf>, patch_out: Option<String>, json: bool }

fn parse(args: &[String], harness: bool) -> Result<Flags, Error> {
    let mut flags = Flags::default();
    let mut index = 0;
    while let Some(flag) = args.get(index) {
        if flag == "--json" && !harness { flags.json = true; index += 1; continue; }
        let value = args.get(index + 1).ok_or_else(|| Error::Format(format!("{flag} needs a value")))?;
        match flag.as_str() {
            "--workspace" => flags.root = Some(value.into()), "--path" if !harness => flags.path = Some(value.clone()),
            "--packet" if harness => flags.packet = Some(value.into()), "--patch-out" if harness => flags.patch_out = Some(value.clone()),
            _ => return Err(Error::Format(format!("unknown option {flag:?}; use --help"))),
        }
        index += 2;
    }
    Ok(flags)
}

pub fn audit(args: &[String]) -> Result<ExitCode, Error> {
    if args.iter().any(|arg| matches!(arg.as_str(), "--help" | "-h")) {
        println!("omni audit [--workspace PATH] [--path RELATIVE_PATH] [--json]\nReview bounded source text for panicking extraction, ignored errors, silent exceptions, destructive commands and encoding. Language-specific semantics are not proven. Exit 1 for findings, skipped inputs, or zero scanned files.");
        return Ok(ExitCode::SUCCESS);
    }
    let flags = parse(args, false)?;
    let workspace = Workspace::new(flags.root.as_deref().unwrap_or_else(|| std::path::Path::new(".")))?;
    let report = workspace.audit_tree(flags.path.as_deref().unwrap_or("."))?;
    if flags.json { println!("{}", serde_json::to_string_pretty(&report)?); }
    else {
        println!("{} files scanned; {} findings", report["files_scanned"], report["findings"]);
        if let Some(reports) = report["reports"].as_array() {
            for item in reports {
                if let Some(findings) = item["report"]["findings"].as_array() {
                    for finding in findings { println!("{}:{}: {} — {}", item["path"].as_str().unwrap_or("?"), finding["line"], finding["rule"].as_str().unwrap_or("?"), finding["detail"].as_str().unwrap_or("?")); }
                }
            }
        }
        println!("{}", report["coverage"].as_str().unwrap_or("coverage unavailable"));
        if let Some(skipped) = report["skipped"].as_array() { for item in skipped { println!("unscanned: {item}"); } }
    }
    let clean = report["findings"] == 0 && report["files_scanned"].as_u64().is_some_and(|count| count > 0)
        && report["skipped"].as_array().is_some_and(|skipped| skipped.is_empty());
    Ok(if clean { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

pub fn harness(args: &[String]) -> Result<ExitCode, Error> {
    if args.iter().any(|arg| matches!(arg.as_str(), "--help" | "-h")) {
        println!("omni harness [--workspace PATH] [--packet PATH] [--patch-out NEW_RELATIVE_PATH]\nImport typed failure statuses, inspect bounded feedback, and export a validated declarative candidate. Imported transcripts and claimed signals cannot become instructions. Candidates are unmeasured; use matched rollout evaluation before crediting improvement.");
        return Ok(ExitCode::SUCCESS);
    }
    let flags = parse(args, true)?;
    let workspace = Workspace::new(flags.root.as_deref().unwrap_or_else(|| std::path::Path::new(".")))?;
    let store = Store::open(&workspace)?;
    let mut harness = AdaptiveHarness::new(store.state()?)?;
    if let Some(path) = flags.packet {
        let path = if path.is_absolute() { path } else { workspace.root.join(path) };
        let packet: HookPacket = read_json(&path, 1_048_576)?;
        harness.learn_packet(&packet)?;
    }
    if let Some(path) = flags.patch_out {
        workspace.publish_candidate(&path, &serde_json::to_string_pretty(&harness.candidate()?)?)?;
        println!("Candidate written to {path}; no matched live reward has been computed.");
    }
    store.save(&harness.state)?;
    println!("{}", serde_json::to_string_pretty(&harness.state)?);
    Ok(ExitCode::SUCCESS)
}
