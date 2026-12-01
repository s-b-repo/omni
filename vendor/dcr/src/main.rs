//! Command line interface.
//!
//! ```text
//! dcr demo
//! dcr ingest notes/            index a file or a directory
//! dcr ask "what is the server ip?" --budget 600
//! dcr plan "why did we roll back?" --explain
//! dcr explain <node_id>
//! dcr stats
//! dcr bench [--turns N] [--window N] [--scaling]
//! ```
//!
//! Globs are left to the shell, which already does them better than a
//! hand-rolled matcher would.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use dcr::bench::{
    run_ablation, run_baselines, run_baselines_paired, run_benchmark, run_cache_instrument,
    run_cache_layout, run_channels, run_consolidation, run_coverage, run_decay, run_fusion,
    run_multi_hop, run_mutation_probe, run_poison, run_reactivation, run_rebuild, run_recall,
    run_scaling, run_scaling_diverse, run_stages, run_subject_control, run_sweep, run_tamper,
};
use dcr::context_store::ContextStore;
use dcr::demo::run_demo;
use dcr::discover::{DiscoverOpts, run as run_discover};
use dcr::graph::DcrError;
use dcr::ledger::{Ledger, LedgerRecord, RecordStatus};
use dcr::runtime::Dcr;
use dcr::scrub::{ScrubOptions, scrub};

/// Usage for the opt-in research and data-protection commands. Kept apart
/// from `USAGE` so the default help text stays byte-for-byte unchanged.
const EXTENDED_USAGE: &str = "\
opt-in commands (not listed in the default help):
  bench --grounding [--evidence-budget N] [--target-risk R]
                    [--threshold-file PATH] [--cases-out PATH]
                              graded evidence outcomes; tau tuned on dev, frozen,
                              then applied once to held-out families
  bench --baselines --paired [--cases-out PATH]
                              per-case outcomes with paired uncertainty
  privacy-audit [--strict]    detector coverage on synthetic fixtures, then the
                              store's PII/secret findings and ledger coverage
  ingest --redact [--allowed-use U] [--retention-days N] [--approved-by NAME]
         [--session ID] <path>...
                              redact before storing; record each source in
                              <store>.ledger.json
  ledger                      list ledger records, unrecorded and expired sources
  forget (--source ID)... | --session ID | --expired  [--out NEW_CONTAINER]
                              remove sources, rebuild derived state, verify";

const DEFAULT_STORE: &str = ".dcr.json";
const USAGE: &str = "\
dcr — Dynamic Context Runtime

usage: dcr [--store PATH] [--budget N] <command> [options]

commands:
  ingest <path>...            index files or directories into the memory runtime
  ask <query> [--show-context]  plan a working set and answer a question
  plan <query> [--explain]    show the active context without calling a model
  context-read                read a question on stdin and return compact JSON evidence
  semantic-index --semantic-model PATH
                              build or refresh the local learned retrieval index
  skill add <name> <adapter> [description...]
                              register a capability (adapter = content hash/URI)
  skill list                  show registered skills
  explain <node_id>           audit path from a node down to raw spans
  stats                       telemetry report
  discover [n] [--same-source]  coherent-but-unproposed bridges between nodes
  importance [n]              rank nodes by surprise+recency+usage (keep/evict)
  ark [n]                     cluster nodes; one representative each (coverage)
  verify                      check a .context container: objects, chain, root
  scrub [--repair]            detect bit rot; repair from a verified replica
  checkpoint                  seal the current state as a new generation
  quarantine                  list objects that failed verification
  demo                        worked example through all four ladder levels
  serve --session-policy <path> [--stop-file <path>] [--port N] [--sessions N]
                              share authenticated workspace sessions on loopback
                              per conversation (default port 7878, 256 sessions)
  bench [--turns N] [--window N]
                              DCR vs full context vs sliding window
        --scaling             does k stay flat while history grows?
        --ablate              which mechanism carries which probe?
        --mutate              is a correction served once the original has dependents?
        --multihop            does graph expansion buy anything when a join is needed?
        --decay               does a recency prefilter buy latency without costing recall?
        --consolidate         correctness when the store is written mid-turn
        --diverse             scaling on a lexically varied corpus, to millions of tokens
        --subject             does it identify the subject, or the document that mentions it?
        --cache               how much of each turn is a cacheable prefix of the last?
        --recall              approximate top-k overlap against the exact scan
        --fusion              reciprocal rank fusion against the linear blend
        --sweep               correctness and cost against B_attention
        --coverage            read coverage as history grows (offline dual)
        --poison              positive control: can stale_fact_read_rate fire?
        --baselines           DCR vs RAG, summarize-all and recursive context
        --rebuild             what does destroying and rebuilding the workspace cost?
        --tamper              can the container actually detect tampering?

options:
  --store PATH                persisted memory (default: .dcr.json).
                              No extension (.context, memory/) is a tamper-evident
                              container; a file extension is the plain JSON store.
  --replica PATH              extra full copy of the object store; repeatable.
                              Repair reads only from a copy that verifies.
  --budget N                  B_attention, in tokens (default: 1200)
  --prefix-stable             ask/plan: render with a turn-invariant header and
                              content-addressed ordering, so consecutive turns
                              share a cacheable prefix (see bench --cache)
  --stickiness W              ask/plan: utility bonus W for nodes retained from
                              the previous window (default: 0, off)
  --endpoint HOST:PORT        ask: answer with an OpenAI-compatible local server
                              (peregrine-serve, vLLM) instead of the offline
                              line-matcher
  --model NAME                model field sent to --endpoint (default: peregrine)
  --lexical-only              context-read: compare against lexical retrieval
  --character PATH            plan --identity-core: read live character.jsonl
  --fit-gate                  ask: when the whole store fits in the window, send
                              raw history instead of planning (needs a reasoner
                              that reads raw text — see --endpoint)
";

struct Args {
    store: PathBuf,
    budget: usize,
    command: String,
    positional: Vec<String>,
    flags: Vec<String>,
    turns: usize,
    window: usize,
    replicas: Vec<PathBuf>,
    stickiness: Option<f32>,
    endpoint: Option<String>,
    model: Option<String>,
    semantic_model: Option<PathBuf>,
    character: Option<PathBuf>,
    port: u16,
    sessions: usize,
    session_policy: Option<PathBuf>,
    stop_file: Option<PathBuf>,
    // Opt-in research and data-protection options.
    target_risk: f64,
    threshold_file: Option<PathBuf>,
    cases_out: Option<PathBuf>,
    evidence_budget: Option<usize>,
    allowed_use: Option<String>,
    retention_days: Option<u64>,
    approved_by: Option<String>,
    session: Option<String>,
    sources: Vec<String>,
    out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut store = PathBuf::from(DEFAULT_STORE);
    let mut budget = 1200usize;
    let mut turns = 300usize;
    let mut window = 8000usize;
    let mut command = String::new();
    let mut positional = Vec::new();
    let mut flags = Vec::new();
    let mut replicas: Vec<PathBuf> = Vec::new();
    let mut stickiness: Option<f32> = None;
    let mut endpoint: Option<String> = None;
    let mut model: Option<String> = None;
    let mut semantic_model = None;
    let mut character: Option<PathBuf> = None;
    let mut port: u16 = 7878;
    let mut sessions: usize = 256;
    let mut session_policy = None;
    let mut stop_file = None;
    let mut target_risk = 0.10f64;
    let mut threshold_file = None;
    let mut cases_out = None;
    let mut evidence_budget = None;
    let mut allowed_use = None;
    let mut retention_days = None;
    let mut approved_by = None;
    let mut session = None;
    let mut sources = Vec::new();
    let mut out = None;

    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--target-risk" => {
                target_risk = argv
                    .next()
                    .ok_or("--target-risk needs a number")?
                    .parse()
                    .map_err(|_| "--target-risk must be a number")?;
                if !(0.0..=1.0).contains(&target_risk) {
                    return Err("--target-risk must be between 0 and 1".into());
                }
            }
            "--threshold-file" => {
                threshold_file = Some(PathBuf::from(
                    argv.next().ok_or("--threshold-file needs a path")?,
                ))
            }
            "--cases-out" => {
                cases_out = Some(PathBuf::from(argv.next().ok_or("--cases-out needs a path")?))
            }
            "--evidence-budget" => {
                evidence_budget = Some(
                    argv.next()
                        .ok_or("--evidence-budget needs a number")?
                        .parse()
                        .map_err(|_| "--evidence-budget must be a number")?,
                )
            }
            "--allowed-use" => {
                allowed_use = Some(argv.next().ok_or("--allowed-use needs a value")?)
            }
            "--retention-days" => {
                retention_days = Some(
                    argv.next()
                        .ok_or("--retention-days needs a number")?
                        .parse()
                        .map_err(|_| "--retention-days must be a number")?,
                )
            }
            "--approved-by" => {
                approved_by = Some(argv.next().ok_or("--approved-by needs a name")?)
            }
            "--session" => session = Some(argv.next().ok_or("--session needs an id")?),
            "--source" => sources.push(argv.next().ok_or("--source needs an id or path")?),
            "--out" => out = Some(PathBuf::from(argv.next().ok_or("--out needs a path")?)),
            "--store" => store = PathBuf::from(argv.next().ok_or("--store needs a path")?),
            "--replica" => {
                replicas.push(PathBuf::from(argv.next().ok_or("--replica needs a path")?))
            }
            "--budget" => {
                budget = argv
                    .next()
                    .ok_or("--budget needs a number")?
                    .parse()
                    .map_err(|_| "--budget must be a number")?
            }
            "--turns" => {
                turns = argv
                    .next()
                    .ok_or("--turns needs a number")?
                    .parse()
                    .map_err(|_| "--turns must be a number")?
            }
            "--window" => {
                window = argv
                    .next()
                    .ok_or("--window needs a number")?
                    .parse()
                    .map_err(|_| "--window must be a number")?
            }
            "--stickiness" => {
                stickiness = Some(
                    argv.next()
                        .ok_or("--stickiness needs a weight")?
                        .parse()
                        .map_err(|_| "--stickiness must be a number")?,
                )
            }
            "--endpoint" => endpoint = Some(argv.next().ok_or("--endpoint needs host:port")?),
            "--model" => model = Some(argv.next().ok_or("--model needs a name")?),
            "--semantic-model" => {
                semantic_model = Some(PathBuf::from(
                    argv.next().ok_or("--semantic-model needs a directory")?,
                ));
            }
            "--character" => {
                character = Some(PathBuf::from(
                    argv.next()
                        .ok_or("--character needs a path to character.jsonl")?,
                ))
            }
            "--port" => {
                port = argv
                    .next()
                    .ok_or("--port needs a number")?
                    .parse()
                    .map_err(|_| "--port must be a number")?
            }
            "--sessions" => {
                sessions = argv
                    .next()
                    .ok_or("--sessions needs a number")?
                    .parse()
                    .map_err(|_| "--sessions must be a number")?
            }
            "--session-policy" => {
                session_policy = Some(PathBuf::from(
                    argv.next().ok_or("--session-policy needs a path")?,
                ));
            }
            "--stop-file" => {
                stop_file = Some(PathBuf::from(
                    argv.next().ok_or("--stop-file needs a path")?,
                ));
            }
            "-h" | "--help" => return Err(USAGE.to_string()),
            flag if flag.starts_with("--") => flags.push(flag.to_string()),
            value if command.is_empty() => command = value.to_string(),
            value => positional.push(value.to_string()),
        }
    }
    if command.is_empty() {
        return Err(USAGE.to_string());
    }
    Ok(Args {
        store,
        budget,
        command,
        positional,
        flags,
        turns,
        window,
        replicas,
        stickiness,
        endpoint,
        model,
        semantic_model,
        character,
        port,
        sessions,
        session_policy,
        stop_file,
        target_risk,
        threshold_file,
        cases_out,
        evidence_budget,
        allowed_use,
        retention_days,
        approved_by,
        session,
        sources,
        out,
    })
}

/// Which format `--store` names.
///
/// An existing directory is a container. A path that does not exist yet is a
/// container when it has no file extension (`.context`, `memory/`) and a plain
/// JSON store when it has one (`.dcr.json`) — so the same flag creates either,
/// the default `.dcr.json` keeps working, and the choice can be read off the
/// path instead of remembered. A leading dot is not an extension, which is
/// what makes `.context` a directory rather than a file.
fn is_container(store: &Path) -> bool {
    if store.is_dir() {
        return true;
    }
    if store.is_file() {
        return false;
    }
    store.extension().is_none()
}

/// Does a container already exist here, as opposed to being where one goes?
fn container_exists(store: &Path) -> bool {
    store.join("manifest").is_file()
}

fn open(store: &Path, budget: usize) -> Result<Dcr, DcrError> {
    if is_container(store) {
        if !container_exists(store) {
            // The directory is where the container will be written, not one to
            // read. First ingest creates it.
            return Ok(Dcr::new(budget));
        }
        let mut runtime = Dcr::open_context(store, budget)?;
        runtime.set_budget(budget);
        return Ok(runtime);
    }
    if store.exists() {
        let mut runtime = Dcr::load(store, budget)?;
        runtime.set_budget(budget);
        Ok(runtime)
    } else {
        Ok(Dcr::new(budget))
    }
}

/// Persist back to whichever format the store is in. Sealing a container is a
/// new generation, so every write is an appended, chained state rather than an
/// overwrite.
fn persist(runtime: &Dcr, store: &Path) -> Result<(), DcrError> {
    if is_container(store) {
        let checkpoint = runtime.save_context(store, None)?;
        println!(
            "generation {} · root {} · {} objects",
            checkpoint.generation,
            checkpoint.merkle_root.short(12),
            checkpoint.object_count
        );
        Ok(())
    } else {
        runtime.save(store)
    }
}

/// Open the container behind `--store`, or explain that there is not one.
fn container(store: &Path) -> Result<ContextStore, String> {
    if !container_exists(store) {
        return Err(format!(
            "{} is not a .context container.\n\
             Create one with: dcr ingest <path> --store {}",
            store.display(),
            store.display()
        ));
    }
    ContextStore::open(store).map_err(|e| e.to_string())
}

/// A file, or every file under a directory — modification-time ordered.
///
/// Ingest order is revision order, so a directory listed by name would let
/// `a.md` supersede `z.md`.
fn expand(pattern: &str) -> Vec<PathBuf> {
    let path = Path::new(pattern);
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    if path.is_dir() {
        let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        let mut stack = vec![path.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if let Ok(meta) = entry.metadata() {
                    let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    found.push((modified, path));
                }
            }
        }
        found.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        return found.into_iter().map(|(_, p)| p).collect();
    }
    Vec::new()
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let to_err = |e: DcrError| e.to_string();

    match args.command.as_str() {
        "ingest" => {
            // Opt-in: redaction and the source ledger. Without these flags and
            // without an existing ledger, ingest behaves exactly as before.
            let redact = args.flags.iter().any(|f| f == "--redact");
            let ledger_path = Ledger::path_for(&args.store);
            let ledger_wanted = redact
                || args.allowed_use.is_some()
                || args.retention_days.is_some()
                || args.approved_by.is_some()
                || args.session.is_some()
                || ledger_path.exists();
            let mut ledger = if ledger_wanted {
                Ledger::load(&ledger_path)?
            } else {
                Ledger::default()
            };
            let mut runtime = open(&args.store, args.budget).map_err(to_err)?;
            let mut total = 0usize;
            for pattern in &args.positional {
                let matches = expand(pattern);
                if matches.is_empty() {
                    eprintln!("no match: {pattern}");
                }
                for path in matches {
                    let mut redacted = None;
                    let result = if ledger_wanted {
                        let text = std::fs::read_to_string(&path)
                            .map_err(|e| to_err(DcrError::Io(e.to_string())))?;
                        let redaction = redact.then(|| dcr::privacy::redact(&text));
                        let stored = redaction.as_ref().map_or(text.as_str(), |r| r.text.as_str());
                        let name = path.display().to_string();
                        let result = runtime
                            .ingest_with_source(stored, Some(&name), Some(name.clone()))
                            .map_err(to_err)?;
                        let now = dcr::ledger::now_unix();
                        ledger.record(LedgerRecord {
                            source_id: name.clone(),
                            origin: name,
                            session: args.session.clone(),
                            allowed_use: args
                                .allowed_use
                                .clone()
                                .unwrap_or_else(|| "unspecified".to_string()),
                            retention_days: args.retention_days,
                            expires_at: args
                                .retention_days
                                .map(|d| now.saturating_add(d.saturating_mul(86_400))),
                            approved_by: args.approved_by.clone(),
                            recorded_at: now,
                            redaction_applied: redact,
                            redaction_policy: redact
                                .then(|| dcr::privacy::POLICY_VERSION.to_string()),
                            redaction_counts: redaction
                                .as_ref()
                                .map(|r| r.counts())
                                .unwrap_or_default(),
                            content_sha256: dcr::sha256(stored.as_bytes()).to_hex(),
                            status: RecordStatus::Active,
                            removed_at: None,
                            removal_verified: None,
                        });
                        redacted = redaction.map(|r| r.counts());
                        result
                    } else {
                        runtime.ingest_file(&path).map_err(to_err)?
                    };
                    total += result.nodes.len();
                    println!("{}: {}", path.display(), result.summary());
                    for (old, new) in &result.contradictions {
                        println!("  contradiction: {old} superseded by {new}");
                    }
                    if let Some(counts) = redacted.filter(|c| !c.is_empty()) {
                        let labels: Vec<String> =
                            counts.iter().map(|(k, v)| format!("{k}×{v}")).collect();
                        println!("  redacted before storing: {}", labels.join(", "));
                    }
                }
            }
            persist(&runtime, &args.store).map_err(to_err)?;
            dcr::semantic::refresh(&runtime, &args.store)
                .map_err(|error| format!("Memory saved. Semantic index refresh failed: {error}"))?;
            println!("\n{total} state nodes; store: {}", args.store.display());
            if ledger_wanted {
                ledger.save(&ledger_path)?;
                println!(
                    "ledger: {} ({} records)",
                    ledger_path.display(),
                    ledger.records.len()
                );
            }
        }
        "help-extended" => println!("{EXTENDED_USAGE}"),
        "privacy-audit" => {
            let strict = args.flags.iter().any(|f| f == "--strict");
            let audit = dcr::privacy::audit_fixtures();
            print!("{audit}");
            let mut problems = usize::from(!audit.complete());
            if args.store.is_file() || container_exists(&args.store) {
                let runtime = open(&args.store, args.budget).map_err(to_err)?;
                let store_audit = dcr::privacy::audit_runtime(&runtime);
                println!("\nstore {}", args.store.display());
                print!("{store_audit}");
                problems += store_audit.findings();
                let ledger_path = Ledger::path_for(&args.store);
                if ledger_path.exists() {
                    let ledger = Ledger::load(&ledger_path)?;
                    let unrecorded = ledger.unrecorded(&runtime);
                    let expired = ledger.expired(dcr::ledger::now_unix());
                    println!(
                        "ledger {}: {} records · {} stored sources without an active record · {} past retention",
                        ledger_path.display(),
                        ledger.records.len(),
                        unrecorded.len(),
                        expired.len()
                    );
                    for id in &unrecorded {
                        println!("  unrecorded: {id}");
                    }
                    for record in &expired {
                        println!("  past retention: {}", record.source_id);
                    }
                    problems += unrecorded.len() + expired.len();
                } else {
                    println!("no ledger at {}", ledger_path.display());
                }
            } else {
                println!("\nno store at {} — fixture audit only", args.store.display());
            }
            if strict && problems > 0 {
                return Err(format!("privacy audit: {problems} problem(s)"));
            }
        }
        "ledger" => {
            let ledger_path = Ledger::path_for(&args.store);
            let ledger = Ledger::load(&ledger_path)?;
            if ledger.records.is_empty() {
                println!("no ledger records at {}", ledger_path.display());
            } else {
                print!("{ledger}");
            }
            if args.store.is_file() || container_exists(&args.store) {
                let runtime = open(&args.store, args.budget).map_err(to_err)?;
                for id in ledger.unrecorded(&runtime) {
                    println!("unrecorded: {id}");
                }
            }
            for record in ledger.expired(dcr::ledger::now_unix()) {
                println!("past retention: {}", record.source_id);
            }
        }
        "forget" => {
            let expired = args.flags.iter().any(|f| f == "--expired");
            if args.sources.is_empty() && args.session.is_none() && !expired {
                return Err(format!(
                    "forget needs --source ID, --session ID or --expired\n\n{EXTENDED_USAGE}"
                ));
            }
            if !args.store.is_file() && !container_exists(&args.store) {
                return Err(format!("no context store at {}", args.store.display()));
            }
            let runtime = open(&args.store, args.budget).map_err(to_err)?;
            let ledger_path = Ledger::path_for(&args.store);
            let mut ledger = Ledger::load(&ledger_path)?;
            let now = dcr::ledger::now_unix();
            let ids = dcr::ledger::select_sources(
                &runtime,
                &ledger,
                &args.sources,
                args.session.as_deref(),
                expired.then_some(now),
            );
            if ids.is_empty() {
                return Err("no stored source matches; nothing removed".into());
            }
            let container_out = if is_container(&args.store) {
                Some(args.out.as_deref().ok_or(
                    "a .context container is append-only and hash-chained: pass --out NEW to \
                     write the remaining sources to a new container",
                )?)
            } else {
                if args.out.is_some() {
                    return Err("--out applies to .context containers only".into());
                }
                None
            };
            let report =
                dcr::ledger::remove_and_verify(&runtime, &ids, &args.store, container_out)?;
            println!("{report}");
            if !ledger.records.is_empty() {
                ledger.mark_removed(&ids, now, report.verified());
                let target = container_out.map_or(ledger_path.clone(), Ledger::path_for);
                ledger.save(&target)?;
                println!("ledger updated: {}", target.display());
            }
            if let Some(out) = container_out {
                println!(
                    "the remaining sources are in {}; the old container {} still holds the removed \
                     objects in its history — destroy it once you have checked the new one",
                    out.display(),
                    args.store.display()
                );
            }
            if !report.verified() {
                return Err("removal could not be verified".into());
            }
        }
        "ask" => {
            let query = args.positional.first().ok_or("ask needs a query")?;
            let mut runtime = open(&args.store, args.budget).map_err(to_err)?;
            runtime.prefix_stable = args.flags.iter().any(|f| f == "--prefix-stable");
            runtime.fit_gate = args.flags.iter().any(|f| f == "--fit-gate");
            if let Some(w) = args.stickiness {
                runtime.planner.weights.stickiness = w;
            }
            if let Some(endpoint) = &args.endpoint {
                runtime.set_reasoner(Box::new(dcr::llm::HttpReasoner::new(
                    endpoint.clone(),
                    args.model
                        .clone()
                        .unwrap_or_else(|| "peregrine".to_string()),
                )));
            }
            let answer = runtime.ask(query, None);
            println!("{}", answer.text);
            println!(
                "\n-- {}/{} tokens, {} nodes, {} escalation(s), cited {}{}{}",
                answer.tokens,
                args.budget,
                answer.context.entries.len(),
                answer.escalations,
                if answer.cited.is_empty() {
                    "nothing".to_string()
                } else {
                    answer.cited.join(", ")
                },
                if answer.skills.is_empty() {
                    String::new()
                } else {
                    format!(", skills active: {}", answer.skills.join(", "))
                },
                if answer.bypassed { ", fit bypass" } else { "" }
            );
            if args.flags.iter().any(|f| f == "--show-context") {
                println!("\n{}", answer.context.render());
            }
            persist(&runtime, &args.store).map_err(to_err)?;
        }
        "context-read" => {
            use dcr::json::Json;

            if !args.positional.is_empty()
                || args.flags.iter().any(|flag| flag != "--lexical-only")
                || args.endpoint.is_some()
                || args.semantic_model.is_some()
                || !(1..=4096).contains(&args.budget)
            {
                return Err(
                    "context-read needs a budget from 1 to 4096 and a query on stdin".into(),
                );
            }
            if !args.store.is_file() && !container_exists(&args.store) {
                return Err(format!("no context store at {}", args.store.display()));
            }
            let mut query = String::new();
            std::io::stdin()
                .take(16_385)
                .read_to_string(&mut query)
                .map_err(|e| format!("read context query: {e}"))?;
            if query.trim().is_empty() || query.len() > 16_384 {
                return Err("context query is empty or exceeds the byte budget".into());
            }
            let mut encoded_bytes = match std::env::var("DCR_EVIDENCE_BYTES") {
                Ok(value) => Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| "DCR_EVIDENCE_BYTES must be a byte count")?,
                ),
                Err(std::env::VarError::NotPresent) => None,
                Err(error) => return Err(format!("invalid DCR_EVIDENCE_BYTES: {error}")),
            };
            let mut runtime = open(&args.store, args.budget).map_err(to_err)?;
            let plan = if args.flags.iter().any(|flag| flag == "--lexical-only") {
                runtime
                    .plan_evidence_limited(&query, None, encoded_bytes)
                    .map_err(to_err)?
            } else {
                dcr::semantic::plan(&mut runtime, &args.store, &query, encoded_bytes)?
            };
            let mut entries = plan.entries;
            entries.sort_by(|a, b| {
                b.terms
                    .similarity
                    .total_cmp(&a.terms.similarity)
                    .then_with(|| b.utility.total_cmp(&a.utility))
                    .then(a.node_id.cmp(&b.node_id))
            });
            let mut seen = std::collections::HashSet::new();
            let hits = entries
                .into_iter()
                .filter(|entry| seen.insert(entry.rendered.clone()))
                .filter(|entry| {
                    let Some(remaining) = encoded_bytes.as_mut() else {
                        return true;
                    };
                    let size = dcr::json::evidence_line_bytes(entry.rendered.trim());
                    if size > *remaining {
                        return false;
                    }
                    *remaining -= size;
                    true
                })
                .take(8)
                .map(|entry| {
                    let score = if entry.utility.is_finite() {
                        f64::from(entry.utility)
                    } else {
                        0.0
                    };
                    let path = if entry.kind == dcr::Kind::Evidence {
                        runtime.graph.node(entry.node).source_spans.first().cloned()
                    } else {
                        None
                    }
                    .unwrap_or_else(|| entry.node_id.clone());
                    Json::obj(vec![
                        ("version", Json::num(1)),
                        ("id", Json::str(entry.node_id)),
                        ("text", Json::str(entry.rendered)),
                        ("score", Json::num(score)),
                        (
                            "provenance",
                            Json::obj(vec![
                                ("source", Json::str("subnext")),
                                ("path", Json::str(path)),
                            ]),
                        ),
                    ])
                })
                .collect();
            println!("{}", Json::Arr(hits).to_json_string());
        }
        "semantic-index" => {
            if !args.store.is_file() && !container_exists(&args.store) {
                return Err(format!("no context store at {}", args.store.display()));
            }
            let model = args
                .semantic_model
                .as_deref()
                .ok_or("semantic-index needs --semantic-model PATH")?;
            let runtime = open(&args.store, args.budget).map_err(to_err)?;
            let (path, count) = dcr::semantic::build(&runtime, &args.store, model)?;
            println!(
                "Indexed {count} passages and state entries in {}",
                path.display()
            );
        }
        "plan" => {
            let query = args.positional.first().ok_or("plan needs a query")?;
            let mut runtime = open(&args.store, args.budget).map_err(to_err)?;
            if let Some(w) = args.stickiness {
                runtime.planner.weights.stickiness = w;
            }
            let context = runtime.plan(query, None);
            if args.flags.iter().any(|f| f == "--identity-core") {
                print!(
                    "{}",
                    dcr::identity::render(args.character.as_deref(), dcr::identity::MAX_CORE_CHARS)
                );
            }
            if args.flags.iter().any(|f| f == "--prefix-stable") {
                println!("{}", context.render_prefix_stable());
            } else {
                println!("{}", context.render());
            }
            if args.flags.iter().any(|f| f == "--explain") {
                println!("\n{}", runtime.explain_plan(&context));
            }
        }
        "skill" => {
            let mut runtime = open(&args.store, args.budget).map_err(to_err)?;
            match args.positional.first().map(String::as_str) {
                Some("add") => {
                    let name = args.positional.get(1).ok_or("skill add needs a name")?;
                    let adapter = args
                        .positional
                        .get(2)
                        .ok_or("skill add needs an adapter reference (hash or URI)")?;
                    let description = match args.positional.get(3..) {
                        Some(words) if !words.is_empty() => words.join(" "),
                        _ => name.clone(),
                    };
                    runtime
                        .add_skill(name, &description, adapter)
                        .map_err(to_err)?;
                    persist(&runtime, &args.store).map_err(to_err)?;
                    println!("skill {name} registered ({adapter})");
                }
                Some("list") => {
                    let mut found = false;
                    for node in runtime.graph.nodes() {
                        if node.kind != dcr::Kind::Skill {
                            continue;
                        }
                        found = true;
                        println!(
                            "{:<20} {:<40} {}",
                            node.key.as_deref().unwrap_or("-"),
                            node.meta.source.as_deref().unwrap_or("-"),
                            node.value
                        );
                    }
                    if !found {
                        println!("no skills registered");
                    }
                }
                _ => {
                    return Err(
                        "usage: dcr skill add <name> <adapter> [description...] | dcr skill list"
                            .to_string(),
                    );
                }
            }
        }
        "explain" => {
            let node_id = args.positional.first().ok_or("explain needs a node id")?;
            let mut runtime = open(&args.store, args.budget).map_err(to_err)?;
            println!("{}", runtime.explain(node_id).map_err(to_err)?);
        }
        "stats" => {
            let runtime = open(&args.store, args.budget).map_err(to_err)?;
            print!("{}", runtime.report());
        }
        "discover" => {
            let runtime = open(&args.store, args.budget).map_err(to_err)?;
            let mut opts = DiscoverOpts::default();
            if let Some(n) = args
                .positional
                .first()
                .and_then(|x| x.parse::<usize>().ok())
            {
                opts.top = n;
            }
            if args.flags.iter().any(|f| f == "--same-source") {
                opts.cross_source = false;
            }
            print!("{}", run_discover(&runtime.graph, &runtime.raw, &opts));
        }
        "importance" => {
            let runtime = open(&args.store, args.budget).map_err(to_err)?;
            let top = args
                .positional
                .first()
                .and_then(|x| x.parse::<usize>().ok())
                .unwrap_or(10);
            print!("{}", dcr::importance::run(runtime.graph.nodes(), top));
        }
        "ark" => {
            let runtime = open(&args.store, args.budget).map_err(to_err)?;
            let top = args
                .positional
                .first()
                .and_then(|x| x.parse::<usize>().ok())
                .unwrap_or(20);
            print!("{}", dcr::ark::run(runtime.graph.nodes(), 0.5, top));
        }
        "verify" => {
            let store = container(&args.store)?;
            let report = store.verify(None);
            println!("{report}");
            println!(
                "\ngeneration {} · root {} · {}",
                store.generation(),
                store.root_hash().short(12),
                if store.manifest().signing_key_id.is_some() {
                    match store.manifest().signing_is_cryptographic {
                        true => "signed",
                        // Never let a development signature read as protection.
                        false => "signed with a NON-CRYPTOGRAPHIC key",
                    }
                } else {
                    "unsigned"
                }
            );
            if !report.ok() {
                return Err("verification failed".to_string());
            }
        }
        "scrub" => {
            let mut store = container(&args.store)?;
            for replica in args.replicas.iter() {
                store.add_replica(replica);
            }
            let options = if args.flags.iter().any(|f| f == "--repair") {
                ScrubOptions::repairing(store.generation() + 1)
            } else {
                ScrubOptions::default()
            };
            let report = scrub(&mut store, &options, None).map_err(|e| e.to_string())?;
            print!("{report}");
            if !report.clean() {
                return Err("scrub found unrepaired corruption".to_string());
            }
        }
        "checkpoint" => {
            let mut store = container(&args.store)?;
            let checkpoint = store
                .commit(store.generation() + 1, None)
                .map_err(|e| e.to_string())?;
            println!(
                "generation {} · root {} · parent {} · {} objects",
                checkpoint.generation,
                checkpoint.merkle_root.short(12),
                checkpoint.parent_root.short(12),
                checkpoint.object_count
            );
        }
        "quarantine" => {
            let store = container(&args.store)?;
            let entries = store.quarantined();
            if entries.is_empty() {
                println!("quarantine is empty");
            }
            for (id, reason) in entries {
                println!("{} — {reason}", &id[..id.len().min(16)]);
            }
        }
        "demo" => {
            run_demo(args.budget).map_err(to_err)?;
        }
        "serve" => {
            let file = args.session_policy.ok_or("serve needs --session-policy")?;
            let stop = args
                .stop_file
                .unwrap_or_else(|| file.with_file_name("stop"));
            let policy = dcr::SessionPolicy::open(file, Some(stop))?;
            let listener = std::net::TcpListener::bind(("127.0.0.1", args.port))
                .map_err(|e| format!("bind 127.0.0.1:{}: {e}", args.port))?;
            println!(
                "dcr serve listening on 127.0.0.1:{} — {} session slots, budget {}",
                args.port, args.sessions, args.budget
            );
            let router = std::sync::Arc::new(std::sync::Mutex::new(dcr::SessionRouter::new(
                args.budget,
                args.sessions,
            )));
            dcr::sessions::serve(listener, router, policy).map_err(|error| error.to_string())?;
        }
        "bench" => {
            let has = |name: &str| args.flags.iter().any(|f| f == name);
            if has("--scaling") {
                run_scaling(&[100, 300, 1000, 3000], args.budget).map_err(to_err)?;
            } else if has("--recall") {
                run_recall(&[300, 1000, 3000], args.budget).map_err(to_err)?;
            } else if has("--fusion") {
                run_fusion(args.turns, args.budget).map_err(to_err)?;
            } else if has("--cache") {
                run_cache_layout(args.turns, args.budget).map_err(to_err)?;
            } else if has("--instrument") {
                run_cache_instrument(args.turns, args.budget).map_err(to_err)?;
            } else if has("--subject") {
                run_subject_control(args.turns, args.budget).map_err(to_err)?;
            } else if has("--reactivation") {
                run_reactivation(args.turns, args.budget).map_err(to_err)?;
            } else if has("--diverse") {
                run_scaling_diverse(&[3_000, 10_000, 30_000, 80_000], args.budget)
                    .map_err(to_err)?;
            } else if has("--consolidate") {
                run_consolidation(args.turns, args.budget).map_err(to_err)?;
            } else if has("--decay") {
                run_decay(args.turns, args.budget).map_err(to_err)?;
            } else if has("--multihop") {
                run_multi_hop(args.turns, args.budget).map_err(to_err)?;
            } else if has("--mutate") {
                run_mutation_probe(args.turns, args.budget).map_err(to_err)?;
            } else if has("--channels") {
                run_channels(args.turns, args.budget).map_err(to_err)?;
            } else if has("--stages") {
                run_stages(&[100, 300, 1000, 3000], args.budget).map_err(to_err)?;
            } else if has("--ablate") {
                run_ablation(args.turns, args.budget).map_err(to_err)?;
            } else if has("--sweep") {
                run_sweep(args.turns, &[120, 200, 300, 500, 800, 1200, 2000, 4000])
                    .map_err(to_err)?;
            } else if has("--coverage") {
                run_coverage(&[100, 300, 1000, 3000], args.budget).map_err(to_err)?;
            } else if has("--poison") {
                run_poison(args.budget).map_err(to_err)?;
            } else if has("--grounding") {
                dcr::grounding::run_grounding(
                    args.evidence_budget
                        .unwrap_or(dcr::grounding::EVIDENCE_BUDGET),
                    args.target_risk,
                    args.threshold_file.as_deref(),
                    args.cases_out.as_deref(),
                )?;
            } else if has("--baselines") && has("--paired") {
                run_baselines_paired(args.turns, args.budget, args.cases_out.as_deref())
                    .map_err(to_err)?;
            } else if has("--baselines") {
                run_baselines(args.turns, args.budget).map_err(to_err)?;
            } else if has("--rebuild") {
                run_rebuild(args.turns, args.budget).map_err(to_err)?;
            } else if has("--tamper") {
                run_tamper(args.budget).map_err(to_err)?;
            } else {
                run_benchmark(args.turns, args.budget, args.window).map_err(to_err)?;
            }
        }
        other => return Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
