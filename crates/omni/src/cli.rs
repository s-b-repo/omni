//! Argument parsing and the subcommand table.
//!
//! Hand-rolled on purpose. The binary is a harness front door, and a front door
//! that can panic while parsing `--help` is a front door that fails exactly when
//! someone is trying to find out why it is failing. Every path here returns a
//! `Result`; unknown input is an error that names the thing it did not
//! recognise, never a default that silently does something else.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::model;
use omni_core::{Error, contract};



/// A usage error: bad input, as opposed to a failure doing the thing asked.
///
/// A separate type from [`Error`] because the two want different exit codes and
/// different wording. "You typed it wrong" and "the operation failed" are
/// different problems, and a CLI that reports both as `omni: <error>` sends the
/// reader to the wrong place.
#[derive(Debug)]
pub struct Usage(pub String);

impl Usage {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

/// Run one invocation.
///
/// `args` is the argument vector with the program name already removed.
pub fn dispatch(args: &[String]) -> Result<ExitCode, Error> {
    let Some(cmd) = args.first() else {
        print_usage();
        return Ok(ExitCode::from(2));
    };

    match cmd.as_str() {
        "verify" => cmd_verify(&args[1..]),
        "list" => cmd_list(),
        "contract" => cmd_contract(&args[1..]),
        "context-respond" => cmd_context_respond(&args[1..]),
        "model" => model::dispatch(&args[1..]).map_err(|u| Error::Format(u.0)),
        "rollout" => crate::rollout::dispatch(&args[1..]),
        "tui" => crate::tui::dispatch(&args[1..]),
        "providers" if args.len() == 1 => crate::tui::providers(),
        "harness" => crate::quality_cli::harness(&args[1..]),
        "audit" => crate::quality_cli::audit(&args[1..]),
        "route" => crate::route_cli::dispatch(&args[1..]),
        "lifecycle" => crate::route_cli::lifecycle(&args[1..]),
        "readiness" => crate::readiness::dispatch(&args[1..]),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(ExitCode::SUCCESS)
        }
        "version" | "--version" | "-V" => {
            println!("omni {}", env!("CARGO_PKG_VERSION"));
            Ok(ExitCode::SUCCESS)
        }
        other => Err(Error::Format(format!(
            "unknown subcommand {other:?}; try `omni help`"
        ))),
    }
}

fn print_usage() {
    println!(
        "\
omni — an agent harness whose runtime is itself editable

USAGE
    omni <SUBCOMMAND>

SUBCOMMANDS
    tui --provider NAME --model MODEL [--workspace PATH]
                                   interactive context-aware coding and tool calls
    providers                      list local and hosted provider presets
    harness [--workspace PATH] [--packet PATH] [--patch-out PATH]
                                   inspect feedback and export a validated candidate
    audit [--workspace PATH] [--path PATH] [--json]
                                   bounded code review for ignored errors and encoding
    verify [--group <NAME>]        run the certificate suite; non-zero on failure
    list                           list the certificate groups
    contract [--json]              print the cross-process contracts this build speaks
    context-respond CHANNEL DCR STORE [BUDGET]
                                   answer pending file-channel queries using Subnext
    model peregrine [--url U] [--key K] [--model NAME] [--prompt S]
                    [--max-tokens N] [--complete] [--stream]
                                   Use --model nina/auto for Nina module routing.
                                   The default prompt asks for exactly 'ok'.
                                   Print the request and probe /health.
                                   --complete sends the request. --stream
                                   implies --complete and prints each delta.
    model unifur --binary P --checkpoint P [--complete] [--prompt S] [--max-tokens N]
                                   smoke-test the dblocks-backed Model impl
                                   (feature-gated on `dblocks`; without the
                                   feature the subcommand reports the absence).
                                   Mirrors the peregrine entry: show argv,
                                   probe the preconditions, only call on --complete.
    model nina --binary P --generator P --tokenizer P
               [--backend cpu|wgpu [--device DEVICE]]
               [--decode-policy P | --compare-decode-policy P]
               [--dcr P --context-store P [--context-budget N]]
                                   Read a question on stdin and run native NCM.
                                   Use Subnext for the optional working set.
    model nina --binary DBLOCKS --modules STORE [--domain auto|BOX/KEY[,..]]
               [--domain-file PATH]... [--route-threshold P] [--max-new-tokens N]
               [--nina-root DIR] [--dcr P --context-store P [--context-budget N]]
               [--registry R --route NAME]
                                   Serve a Nina expert-module store: base plus the
                                   expert the domain selects (explicit wins; auto
                                   classifies; below the threshold the base serves
                                   alone). The answer names the store and expert
                                   (served_by); --route pins the store.
    model dialects                 print where peregrine differs from OpenAI
    rollout --out PATH [--tasks-file PATH] [--patch-file PATH | --patch-stdin]
                       [--packet-out PATH] [--graph-out PATH]
                                   compare a scripted baseline and a patch;
                                   or --live --url URL [--model NAME] for
                                   live AdaptiveHarness tool-call rollouts
    help                           this text

GATES
    cargo test --workspace
    cargo clippy --workspace --all-targets
    scripts/audit-bad-patterns.sh --strict
    scripts/verify-certificates.sh"
    );
}

fn cmd_context_respond(args: &[String]) -> Result<ExitCode, Error> {
    use omni_ctx::channel::{Channel, ChannelOptions};

    let (directory, dcr, store, budget) = match args {
        [directory, dcr, store] => (directory, dcr, store, 120),
        [directory, dcr, store, budget] => {
            let budget = budget
                .parse::<usize>()
                .ok()
                .filter(|budget| (1..=4096).contains(budget))
                .ok_or_else(|| Error::Format("BUDGET must be between 1 and 4096".into()))?;
            (directory, dcr, store, budget)
        }
        _ => return Err(Error::Format("usage: context-respond CHANNEL DCR STORE [BUDGET]".into())),
    };
    let channel = Channel::new(ChannelOptions {
        dir: PathBuf::from(directory),
        ..ChannelOptions::default()
    });
    let count = channel.respond_once(|query| {
        crate::nina::context(Path::new(dcr), Path::new(store), &query.text, budget, None)
    })?;
    println!("Published {count} context responses");
    Ok(ExitCode::SUCCESS)
}

fn cmd_verify(args: &[String]) -> Result<ExitCode, Error> {
    let mut group: Option<&str> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--group" => {
                let Some(value) = args.get(i + 1) else {
                    return Err(Error::Format("--group needs a name; see `omni list`".into()));
                };
                group = Some(value.as_str());
                i += 2;
            }
            other => {
                return Err(Error::Format(format!(
                    "unknown option {other:?} for `omni verify`; the only option is --group"
                )))
            }
        }
    }

    let report = match group {
        Some(g) => omni_verify::run_group(g).map_err(Error::Format)?,
        None => omni_verify::run_all(),
    };

    print!("{}", report.render());
    if report.passed() {
        Ok(ExitCode::SUCCESS)
    } else {
        // The reason is on stdout in the table; this line names the exit so a
        // CI log that truncates still says what happened.
        eprintln!("omni: certificate suite FAILED");
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_list() -> Result<ExitCode, Error> {
    println!("certificate groups:");
    for g in omni_verify::GROUPS {
        println!("    {g}");
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_contract(args: &[String]) -> Result<ExitCode, Error> {
    match args {
        [] => {}
        [flag] if flag == "--json" => {
            let report = serde_json::json!({
                "protocol": contract::PROTOCOL,
                "request_suffix": contract::REQUEST_SUFFIX,
                "response_suffix": contract::RESPONSE_SUFFIX,
                "messages": omni_verify::contract::wire_shapes()?,
            });
            println!("{report}");
            return Ok(ExitCode::SUCCESS);
        }
        _ => return Err(Error::Format("usage: contract [--json]".into())),
    }
    // The deployed context contract, plus omni's own. Printed by the binary
    // that enforces them, so a reader comparing against a peer's `contract.json`
    // is comparing against what this build actually speaks rather than against
    // a document that can drift from the code.
    println!("protocol: {}", contract::PROTOCOL);
    println!("channel directory: {}", contract::INTEROP_DIR);
    println!("  (read, never assumed to exist, never created as a side effect)");
    println!("contract document: {}", contract::CONTRACT_FILE);
    println!("request suffix:   {}", contract::REQUEST_SUFFIX);
    println!("response suffix:  {}", contract::RESPONSE_SUFFIX);
    println!();

    let deployed = "deployed (unifur <-> subnext)";
    let omni_own = "omni's own (harness-edit evidence)";
    let rows: [(&str, u32, &str); 5] = [
        ("ContextQuery", contract::CONTEXT_QUERY_VERSION, deployed),
        ("ContextHit", contract::CONTEXT_HIT_VERSION, deployed),
        ("ChannelRequest", contract::CHANNEL_ENVELOPE_VERSION, deployed),
        ("ChannelResponse", contract::CHANNEL_ENVELOPE_VERSION, deployed),
        ("HookPacket", contract::HOOK_PACKET_VERSION, omni_own),
    ];

    let (header_name, header_status) = ("message", "status");
    println!("{:<18} {:>8}  {}", header_name, "version", header_status);
    for (name, version, status) in rows {
        println!("{name:<18} {version:>8}  {status}");
    }

    println!();
    println!("An unknown version, and a missing one, are both refused: a missing");
    println!("field parses as 0 and 0 is simply an unknown version.");
    Ok(ExitCode::SUCCESS)
}
