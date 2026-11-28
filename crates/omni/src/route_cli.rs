//! `omni route` — route registry, capability gates, pin checks and per-case
//! scorecards; `omni lifecycle` — derived run status. All read-only except
//! `route eval`, which writes a new scorecard and an optional lifecycle file.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use omni_core::{Context, Error, file_digest, write_atomic_if_absent};
use omni_eval::route::{AnswerProvider, Designation, Qualification, RouteRegistry, qualify};
use omni_eval::scorecard::{
    EvalCase, Scorecard, Split, evaluate, exact_match, lexical_fallback_plan, risk_coverage, tune_threshold,
};
use omni_loop::lifecycle::{LifecycleFile, RunLifecycle, RunState, process_alive, unix_now};
use serde_json::json;

use crate::nina::{NativeBackend, NativeRuntime, native_identity};

const DATASET_LIMIT: u64 = 64 * 1024 * 1024;

#[derive(Default)]
struct Flags {
    values: BTreeMap<String, String>,
    switches: BTreeSet<String>,
}

impl Flags {
    fn parse(args: &[String], valued: &[&str], switches: &[&str]) -> Result<Self, Error> {
        let mut flags = Self::default();
        let mut index = 0;
        while let Some(flag) = args.get(index) {
            if switches.contains(&flag.as_str()) {
                flags.switches.insert(flag.clone());
                index += 1;
                continue;
            }
            if !valued.contains(&flag.as_str()) {
                return Err(Error::Format(format!("unknown option {flag:?}; see `omni route --help`")));
            }
            let value = args.get(index + 1).ok_or_else(|| Error::Format(format!("{flag} needs a value")))?;
            if flags.values.insert(flag.clone(), value.clone()).is_some() {
                return Err(Error::Format(format!("{flag} was given twice")));
            }
            index += 2;
        }
        Ok(flags)
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    fn required(&self, name: &str) -> Result<&str, Error> {
        self.get(name).ok_or_else(|| Error::Format(format!("{name} is required; see `omni route --help`")))
    }

    fn has(&self, name: &str) -> bool {
        self.switches.contains(name)
    }

    fn registry(&self) -> Result<RouteRegistry, Error> {
        RouteRegistry::load(Path::new(self.required("--registry")?))
    }
}

fn help() {
    println!("\
omni route — route registry, capability gates, pin checks and per-case scorecards

    omni route list  --registry PATH [--json]
        Every route with its declared and effective designation (qualified |
        research-demo), provider, pinned digest, evidence and the reasons.
    omni route check --registry PATH [--route NAME] [--require-qualified] [--json]
        Exit 1 when a route is declared qualified but its functional held-out
        evidence does not clear its floor (or, with --require-qualified, when
        any checked route is not qualified).
    omni route pin   --registry PATH --route NAME --generator P --tokenizer P
                     [--backend cpu|wgpu [--device D]] [--decode-policy P]
        Compare the native backend's identity with the route pin. Exit 1 on
        any mismatch.
    omni route eval  --registry PATH --route NAME --dataset CASES.jsonl --split dev|heldout
                     --out NEW_SCORECARD.json --binary P --generator P --tokenizer P
                     [--backend cpu|wgpu [--device D]] [--decode-policy P] [--lifecycle PATH]
        Pin-check, then run every case ({{id, domain?, prompt, expected}} per line)
        through the native route and write a reconciled per-case scorecard.
        Never overwrites. --lifecycle keeps a heartbeat file.
    omni route reconcile --scorecard PATH [--sampled IDS] [--json]
        Version-gate a scorecard, recompute every summary from its rows and,
        with --sampled (a JSON array or one ID per line), require exactly
        those IDs.
    omni route tune --scorecard DEV.json --max-risk R [--provider P]
        Tune an abstain threshold on a dev scorecard; prints the policy for
        the registry and the risk-coverage curve.
    omni route fallback-plan --primary DEV.json --lexical DEV.json
                     [--primary-provider P] [--lexical-provider P]
        Per-domain choice between a selector and a lexical comparator.

    omni lifecycle PATH [--stale-after SECS] [--json]
        Derived run status: running | complete | failed | interrupted | stale.
        Exit 0 for running or complete, 1 otherwise.");
}

/// `omni route …`.
pub fn dispatch(args: &[String]) -> Result<ExitCode, Error> {
    let rest = args.get(1..).unwrap_or_default();
    match args.first().map(String::as_str) {
        None | Some("--help" | "-h" | "help") => {
            help();
            Ok(ExitCode::SUCCESS)
        }
        Some("list") => list(rest),
        Some("check") => check(rest),
        Some("pin") => pin(rest),
        Some("eval") => eval(rest),
        Some("reconcile") => reconcile(rest),
        Some("tune") => tune(rest),
        Some("fallback-plan") => fallback_plan(rest),
        Some(other) => Err(Error::Format(format!("unknown `omni route` subcommand {other:?}; try `omni route --help`"))),
    }
}

fn print_verdict(verdict: &Qualification) {
    let score = match (verdict.outcomes, verdict.accuracy) {
        (Some(outcomes), Some(accuracy)) => format!("{}/{} = {accuracy:.4}", outcomes.correct, outcomes.total()),
        _ => "no evidence".into(),
    };
    println!(
        "{:<20} {:<13} (declared {}) provider {} — {score}; floor {:.4} over >= {} cases ({})",
        verdict.route,
        verdict.effective.as_str(),
        verdict.declared.as_str(),
        verdict.provider.as_str(),
        verdict.floor.min_accuracy,
        verdict.floor.min_cases,
        verdict.floor.metric,
    );
    println!("    model {}", verdict.model_digest);
    if let (Some(kind), Some(dataset)) = (verdict.evidence_kind, &verdict.dataset_digest) {
        println!("    evidence {} on {dataset}", kind.as_str());
    }
    for reason in &verdict.reasons {
        println!("    - {reason}");
    }
}

fn list(args: &[String]) -> Result<ExitCode, Error> {
    let flags = Flags::parse(args, &["--registry"], &["--json"])?;
    let listing = flags.registry()?.listing();
    if flags.has("--json") {
        println!("{}", serde_json::to_string_pretty(&listing)?);
    } else {
        listing.iter().for_each(print_verdict);
    }
    Ok(ExitCode::SUCCESS)
}

fn check(args: &[String]) -> Result<ExitCode, Error> {
    let flags = Flags::parse(args, &["--registry", "--route"], &["--require-qualified", "--json"])?;
    let registry = flags.registry()?;
    let verdicts = match flags.get("--route") {
        Some(name) => vec![qualify(registry.get(name)?)],
        None => registry.listing(),
    };
    if flags.has("--json") {
        println!("{}", serde_json::to_string_pretty(&verdicts)?);
    } else {
        verdicts.iter().for_each(print_verdict);
    }
    let inconsistent: Vec<&str> = verdicts.iter().filter(|verdict| !verdict.consistent()).map(|verdict| verdict.route.as_str()).collect();
    if !inconsistent.is_empty() {
        eprintln!("omni: declared qualified without evidence that clears the floor: {}", inconsistent.join(", "));
        return Ok(ExitCode::FAILURE);
    }
    let unqualified: Vec<&str> = verdicts
        .iter()
        .filter(|verdict| verdict.effective != Designation::Qualified)
        .map(|verdict| verdict.route.as_str())
        .collect();
    if flags.has("--require-qualified") && !unqualified.is_empty() {
        eprintln!("omni: not capability-qualified (research-demo): {}", unqualified.join(", "));
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

fn native_flags(flags: &Flags) -> Result<(PathBuf, PathBuf, NativeRuntime, Option<PathBuf>), Error> {
    Ok((
        PathBuf::from(flags.required("--generator")?),
        PathBuf::from(flags.required("--tokenizer")?),
        NativeRuntime::new(flags.get("--backend"), flags.get("--device"))?,
        flags.get("--decode-policy").map(PathBuf::from),
    ))
}

const NATIVE: [&str; 5] = ["--generator", "--tokenizer", "--backend", "--device", "--decode-policy"];

fn pin(args: &[String]) -> Result<ExitCode, Error> {
    let valued: Vec<&str> = ["--registry", "--route"].into_iter().chain(NATIVE).collect();
    let flags = Flags::parse(args, &valued, &[])?;
    let registry = flags.registry()?;
    let entry = registry.get(flags.required("--route")?)?;
    let (generator, tokenizer, runtime, policy) = native_flags(&flags)?;
    let identity = native_identity(&generator, &tokenizer, &runtime, policy.as_deref())?;
    let mismatches = entry.pin.mismatches(&identity);
    println!("{}", serde_json::to_string_pretty(&json!({
        "route": entry.name, "compatible": mismatches.is_empty(), "identity": identity, "mismatches": mismatches,
    }))?);
    if mismatches.is_empty() {
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!("omni: route {} pin mismatch; output from this backend must not be attributed to the pinned weights", entry.name);
        Ok(ExitCode::FAILURE)
    }
}

fn read_cases(path: &Path) -> Result<Vec<EvalCase>, Error> {
    let metadata = path.symlink_metadata().ctx(|| format!("checking dataset {}", path.display()))?;
    if !metadata.is_file() || metadata.len() > DATASET_LIMIT {
        return Err(Error::Format(format!("dataset {} must be a regular file of at most {DATASET_LIMIT} bytes", path.display())));
    }
    let text = std::fs::read_to_string(path).ctx(|| format!("reading dataset {}", path.display()))?;
    let mut cases = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let case: EvalCase = serde_json::from_str(line).ctx(|| format!("dataset {} line {}", path.display(), index + 1))?;
        cases.push(case);
    }
    if cases.is_empty() {
        return Err(Error::Format(format!("dataset {} has no cases; a run over zero cases reports nothing", path.display())));
    }
    Ok(cases)
}

fn summary(card: &Scorecard) {
    println!("route {} on {} ({:?}); model {}", card.route, card.dataset_digest, card.split, card.model_digest);
    println!("profile {}", serde_json::to_string(&card.inference_profile).unwrap_or_default());
    println!("sampled {} cases; each reconciled to one outcome and provider", card.sampled.len());
    let line = |label: &str, provider: AnswerProvider, tallies: &omni_eval::scorecard::ProviderTallies| {
        let tally = tallies.get(provider);
        let counts = tally.outcomes;
        if counts.total() == 0 {
            return;
        }
        println!(
            "  {label:<24} {:<18} correct {} wrong {} abstained {} error {} unsupported {} | accuracy {} selective {} coverage {}",
            provider.as_str(), counts.correct, counts.wrong, counts.abstained, counts.error, counts.unsupported,
            rate(tally.accuracy), rate(tally.selective_accuracy), rate(tally.coverage),
        );
    };
    for provider in AnswerProvider::ALL {
        line("all domains", provider, &card.providers);
    }
    for (domain, tallies) in &card.domains {
        for provider in AnswerProvider::ALL {
            line(domain, provider, tallies);
        }
    }
    for provider in AnswerProvider::ALL {
        if let Some(value) = card.macro_accuracy.get(provider) {
            println!("  macro {:<18} {value:.4} over {} domain(s)", provider.as_str(), card.domains.values().filter(|tallies| tallies.get(provider).outcomes.total() > 0).count());
        }
    }
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".into(), |value| format!("{value:.4}"))
}

fn eval(args: &[String]) -> Result<ExitCode, Error> {
    let valued: Vec<&str> = ["--registry", "--route", "--dataset", "--split", "--out", "--binary", "--lifecycle"].into_iter().chain(NATIVE).collect();
    let flags = Flags::parse(args, &valued, &[])?;
    let registry = flags.registry()?;
    let mut entry = registry.get(flags.required("--route")?)?.clone();
    let split = match flags.required("--split")? {
        "dev" => Split::Dev,
        "heldout" => Split::Heldout,
        other => return Err(Error::Format(format!("--split must be dev or heldout, not {other:?}"))),
    };
    let dataset = Path::new(flags.required("--dataset")?);
    let dataset_digest = file_digest(dataset)?;
    let cases = read_cases(dataset)?;
    let out = PathBuf::from(flags.required("--out")?);
    if out.symlink_metadata().is_ok() {
        return Err(Error::Format(format!("{} exists; scorecards are evidence and are never overwritten", out.display())));
    }
    let (generator, tokenizer, runtime, policy) = native_flags(&flags)?;
    let mut backend = NativeBackend { binary: PathBuf::from(flags.required("--binary")?), generator, tokenizer, runtime, policy };
    let run_id = format!("route-eval-{}-{}", entry.name, dataset_digest.trim_start_matches("sha256:").get(..12).unwrap_or_default());
    let mut lifecycle = match flags.get("--lifecycle") {
        Some(path) => Some(LifecycleFile::start(Path::new(path), &run_id)?),
        None => None,
    };
    let result = evaluate(&entry, &mut backend, split, &dataset_digest, &cases, &exact_match, &mut |record| match lifecycle.as_mut() {
        Some(file) => file.beat(Some(record.id.as_str())),
        None => Ok(()),
    })
    .and_then(|card| {
        if write_atomic_if_absent(&out, &serde_json::to_string_pretty(&card)?)? {
            Ok(card)
        } else {
            Err(Error::Format(format!("{} appeared during the run; the scorecard was not written", out.display())))
        }
    });
    let card = match result {
        Ok(card) => card,
        Err(error) => {
            if let Some(file) = lifecycle.as_mut() {
                file.finish(RunState::Failed, Some(error.to_string()))?;
            }
            return Err(error);
        }
    };
    if let Some(file) = lifecycle.as_mut() {
        file.finish(RunState::Complete, Some(format!("scorecard {}", out.display())))?;
    }
    summary(&card);
    let mut evidence = card.evidence(entry.provider);
    evidence.scorecard = Some(out.display().to_string());
    entry.evidence = Some(evidence.clone());
    let verdict = qualify(&entry);
    println!("evidence for the registry entry:\n{}", serde_json::to_string_pretty(&evidence)?);
    print_verdict(&verdict);
    Ok(ExitCode::SUCCESS)
}

fn read_ids(path: &Path) -> Result<Vec<String>, Error> {
    let text = std::fs::read_to_string(path).ctx(|| format!("reading sampled IDs {}", path.display()))?;
    if text.trim_start().starts_with('[') {
        return serde_json::from_str(&text).ctx(|| format!("parsing sampled IDs {}", path.display()));
    }
    Ok(text.lines().map(str::trim).filter(|line| !line.is_empty()).map(str::to_string).collect())
}

fn reconcile(args: &[String]) -> Result<ExitCode, Error> {
    let flags = Flags::parse(args, &["--scorecard", "--sampled"], &["--json"])?;
    let card = Scorecard::load(Path::new(flags.required("--scorecard")?))?;
    if let Some(path) = flags.get("--sampled") {
        let expected = read_ids(Path::new(path))?;
        let have: BTreeSet<&String> = card.sampled.iter().collect();
        let want: BTreeSet<&String> = expected.iter().collect();
        if have != want || expected.len() != card.sampled.len() {
            let missing = want.difference(&have).count();
            let extra = have.difference(&want).count();
            return Err(Error::Format(format!(
                "scorecard sampled set differs from {path}: {missing} expected ID(s) missing, {extra} unexpected ID(s), {} listed vs {} scored",
                expected.len(), card.sampled.len()
            )));
        }
    }
    if flags.has("--json") {
        println!("{}", serde_json::to_string_pretty(&json!({
            "reconciled": true, "route": card.route, "split": card.split, "dataset_digest": card.dataset_digest,
            "model_digest": card.model_digest, "inference_profile": card.inference_profile, "sampled": card.sampled.len(),
            "providers": card.providers, "domains": card.domains, "macro_accuracy": card.macro_accuracy,
        }))?);
    } else {
        summary(&card);
    }
    Ok(ExitCode::SUCCESS)
}

fn provider(flags: &Flags, name: &str) -> Result<AnswerProvider, Error> {
    AnswerProvider::parse(flags.get(name).unwrap_or("raw_model"))
}

fn tune(args: &[String]) -> Result<ExitCode, Error> {
    let flags = Flags::parse(args, &["--scorecard", "--max-risk", "--provider"], &[])?;
    let card = Scorecard::load(Path::new(flags.required("--scorecard")?))?;
    let max_risk: f64 = match flags.required("--max-risk")?.parse() {
        Ok(value) => value,
        Err(error) => return Err(Error::Format(format!("--max-risk needs a number in [0, 1]: {error}"))),
    };
    let provider = provider(&flags, "--provider")?;
    let policy = tune_threshold(&card, provider, max_risk)?;
    println!("{}", serde_json::to_string_pretty(&json!({
        "abstain": policy, "provider": provider, "risk_coverage": risk_coverage(&card, provider),
    }))?);
    Ok(ExitCode::SUCCESS)
}

fn fallback_plan(args: &[String]) -> Result<ExitCode, Error> {
    let flags = Flags::parse(args, &["--primary", "--lexical", "--primary-provider", "--lexical-provider"], &[])?;
    let primary = Scorecard::load(Path::new(flags.required("--primary")?))?;
    let lexical = Scorecard::load(Path::new(flags.required("--lexical")?))?;
    let plan = lexical_fallback_plan(
        (&primary, provider(&flags, "--primary-provider")?),
        (&lexical, provider(&flags, "--lexical-provider")?),
    )?;
    println!("{}", serde_json::to_string_pretty(&plan)?);
    Ok(ExitCode::SUCCESS)
}

/// `omni lifecycle PATH [--stale-after SECS] [--json]`.
pub fn lifecycle(args: &[String]) -> Result<ExitCode, Error> {
    let Some(path) = args.first().filter(|arg| !arg.starts_with('-')) else {
        if args.iter().any(|arg| matches!(arg.as_str(), "--help" | "-h")) {
            help();
            return Ok(ExitCode::SUCCESS);
        }
        return Err(Error::Format("usage: omni lifecycle PATH [--stale-after SECS] [--json]".into()));
    };
    let flags = Flags::parse(args.get(1..).unwrap_or_default(), &["--stale-after"], &["--json"])?;
    let stale_after = match flags.get("--stale-after") {
        Some(value) => match value.parse::<u64>() {
            Ok(seconds) => seconds,
            Err(error) => return Err(Error::Format(format!("--stale-after needs whole seconds: {error}"))),
        },
        None => 300,
    };
    let record = RunLifecycle::read(Path::new(path))?;
    let observed = record.observe(unix_now()?, stale_after, record.pid.and_then(process_alive));
    if flags.has("--json") {
        println!("{}", serde_json::to_string_pretty(&observed)?);
    } else {
        println!(
            "{}: {} (recorded {}; {}); {} durable step(s), last {}",
            observed.run_id,
            observed.state.as_str(),
            observed.recorded.as_str(),
            observed.reason,
            observed.steps_completed,
            observed.last_durable_step.as_deref().unwrap_or("none"),
        );
    }
    Ok(if matches!(observed.state, RunState::Running | RunState::Complete) { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
