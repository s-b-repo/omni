//! A single native Nina inference request with a read-only Subnext working set.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use omni_core::{contract::ContextHit, Context, Error, canonical_bytes, file_digest, sha256_digest};
use omni_eval::route::{Abstention, AnswerProvider, Attribution, BackendIdentity, RouteRegistry, confidence_from_report, module_store_identity, same_store};
use omni_eval::scorecard::{Reply, RouteBackend};
use serde_json::{json, Value};

const MAX_QUERY_BYTES: usize = 16_384;
const WORKING_SET: &str = "Evidence:\n";
/// Default generation budget of a module-store answer.
const MODULE_MAX_NEW: usize = 64;
/// At most this many `--domain-file` hints.
const MAX_DOMAIN_FILES: usize = 8;

#[derive(Default)]
struct Flags {
    binary: Option<PathBuf>,
    generator: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    dcr: Option<PathBuf>,
    store: Option<PathBuf>,
    budget: Option<usize>,
    decode_policy: Option<PathBuf>,
    compare_decode_policy: Option<PathBuf>,
    runtime: NativeRuntime,
    registry: Option<PathBuf>,
    route: Option<String>,
    modules: Option<PathBuf>,
    domain: Option<String>,
    domain_files: Vec<String>,
    route_threshold: Option<f64>,
    max_new_tokens: Option<usize>,
    nina_root: Option<PathBuf>,
}

#[derive(Default, Clone)]
pub(crate) struct NativeRuntime {
    backend: Option<String>,
    device: Option<String>,
}

fn parse(args: &[String]) -> Result<Flags, Error> {
    let mut flags = Flags::default();
    let mut args = args.iter();
    while let Some(name) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| Error::Format(format!("{name} needs a value")))?;
        match name.as_str() {
            "--binary" => flags.binary = Some(PathBuf::from(value)),
            "--generator" => flags.generator = Some(PathBuf::from(value)),
            "--tokenizer" => flags.tokenizer = Some(PathBuf::from(value)),
            "--decode-policy" => flags.decode_policy = Some(PathBuf::from(value)),
            "--compare-decode-policy" => flags.compare_decode_policy = Some(PathBuf::from(value)),
            "--dcr" => flags.dcr = Some(PathBuf::from(value)),
            "--context-store" => flags.store = Some(PathBuf::from(value)),
            "--backend" if matches!(value.as_str(), "cpu" | "wgpu") => {
                flags.runtime.backend = Some(value.clone());
            }
            "--backend" => return Err(Error::Format("Nina backend must be cpu or wgpu".into())),
            "--device" => flags.runtime.device = Some(value.clone()),
            "--registry" => flags.registry = Some(PathBuf::from(value)),
            "--route" => flags.route = Some(value.clone()),
            "--modules" => flags.modules = Some(PathBuf::from(value)),
            "--domain" => flags.domain = Some(domain_hint(value)?),
            "--domain-file" => {
                if flags.domain_files.len() >= MAX_DOMAIN_FILES
                    || value.is_empty()
                    || value.len() > 512
                    || value.chars().any(char::is_control)
                {
                    return Err(Error::Format(format!(
                        "--domain-file takes at most {MAX_DOMAIN_FILES} names of 1..=512 bytes without control characters"
                    )));
                }
                flags.domain_files.push(value.clone());
            }
            "--route-threshold" => {
                let threshold = value
                    .parse::<f64>()
                    .ok()
                    .filter(|t| t.is_finite() && (0.0..=1.0).contains(t))
                    .ok_or_else(|| Error::Format("--route-threshold must be a number in [0, 1]".into()))?;
                flags.route_threshold = Some(threshold);
            }
            "--max-new-tokens" => {
                let tokens = value
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .ok_or_else(|| Error::Format("--max-new-tokens must be between 1 and 1024".into()))?;
                flags.max_new_tokens = Some(tokens);
            }
            "--nina-root" => flags.nina_root = Some(PathBuf::from(value)),
            "--context-budget" => {
                let budget = value
                    .parse::<usize>()
                    .map_err(|_| Error::Format("--context-budget needs an integer".into()))?;
                if !(1..=4096).contains(&budget) {
                    return Err(Error::Format(
                        "--context-budget must be between 1 and 4096".into(),
                    ));
                }
                flags.budget = Some(budget);
            }
            _ => return Err(Error::Format(format!("unknown Nina option {name:?}"))),
        }
    }
    if flags.runtime.device.is_some() && flags.runtime.backend.as_deref() != Some("wgpu") {
        return Err(Error::Format("Nina --device requires --backend wgpu".into()));
    }
    if flags.dcr.is_some() != flags.store.is_some()
        || (flags.budget.is_some() && flags.store.is_none())
    {
        return Err(Error::Format(
            "--dcr and --context-store must be supplied together".into(),
        ));
    }
    if flags.decode_policy.is_some() && flags.compare_decode_policy.is_some() {
        return Err(Error::Format(
            "--decode-policy and --compare-decode-policy are mutually exclusive".into(),
        ));
    }
    if flags.registry.is_some() != flags.route.is_some() {
        return Err(Error::Format("--registry and --route must be supplied together".into()));
    }
    if flags.route.is_some() && flags.compare_decode_policy.is_some() {
        return Err(Error::Format(
            "a routed response serves one pinned profile; run --compare-decode-policy without --route".into(),
        ));
    }
    if flags.modules.is_some() {
        if flags.generator.is_some()
            || flags.tokenizer.is_some()
            || flags.decode_policy.is_some()
            || flags.compare_decode_policy.is_some()
            || flags.runtime.backend.is_some()
        {
            return Err(Error::Format(
                "--modules serves an expert-module store; --generator, --tokenizer, --decode-policy, --compare-decode-policy and --backend do not apply".into(),
            ));
        }
    } else if flags.domain.is_some()
        || !flags.domain_files.is_empty()
        || flags.route_threshold.is_some()
        || flags.max_new_tokens.is_some()
        || flags.nina_root.is_some()
    {
        return Err(Error::Format(
            "--domain, --domain-file, --route-threshold, --max-new-tokens and --nina-root need --modules".into(),
        ));
    }
    Ok(flags)
}

/// A domain hint: `auto`, or `box/key[,box/key...]` of lowercase letters,
/// digits, `_` and `-`. Whether the store holds the expert is Unifur's call.
pub(crate) fn domain_hint(value: &str) -> Result<String, Error> {
    let value = value.trim();
    let part = |p: &str| {
        let mut halves = p.split('/');
        let ok = |h: Option<&str>| {
            h.is_some_and(|h| {
                !h.is_empty() && h.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
            })
        };
        ok(halves.next()) && ok(halves.next()) && halves.next().is_none()
    };
    if value == "auto" || (!value.is_empty() && value.len() <= 512 && value.split(',').all(part)) {
        Ok(value.to_string())
    } else {
        Err(Error::Format(format!(
            "domain {value:?} must be auto or box/key[,box/key...] (e.g. coding/rust)"
        )))
    }
}

impl NativeRuntime {
    /// Parse `--backend`/`--device` from a flag map built elsewhere.
    pub(crate) fn new(backend: Option<&str>, device: Option<&str>) -> Result<Self, Error> {
        if backend.is_some_and(|backend| !matches!(backend, "cpu" | "wgpu")) {
            return Err(Error::Format("Nina backend must be cpu or wgpu".into()));
        }
        if device.is_some() && backend != Some("wgpu") {
            return Err(Error::Format("Nina --device requires --backend wgpu".into()));
        }
        Ok(Self { backend: backend.map(str::to_string), device: device.map(str::to_string) })
    }
}

/// The identity the native backend serves with, read from the artefacts it
/// is handed and the generator's own state sidecar: model and tokenizer
/// digests, the canonical digest of the recorded config, the prompt prefix
/// width, and every output-changing inference knob.
pub(crate) fn native_identity(
    generator: &Path,
    tokenizer: &Path,
    runtime: &NativeRuntime,
    policy: Option<&Path>,
) -> Result<BackendIdentity, Error> {
    let state = generator_state(generator)?;
    let width = state_prefix_width(&state)?;
    let mut profile = BTreeMap::from([
        ("runtime".to_string(), "unifur-native-ncm".to_string()),
        ("backend".to_string(), runtime.backend.clone().unwrap_or_else(|| "default".into())),
        ("prompt_template".to_string(), "question-answer-v1".to_string()),
    ]);
    if let Some(device) = &runtime.device {
        profile.insert("device".into(), device.clone());
    }
    profile.insert("decode".into(), match policy {
        Some(policy) => format!("policy:{}", file_digest(policy)?),
        None => "greedy-t0".into(),
    });
    Ok(BackendIdentity {
        model_digest: file_digest(generator)?,
        config_digest: Some(sha256_digest(&canonical_bytes(&state["config"])?)),
        tokenizer_digest: Some(file_digest(tokenizer)?),
        context_len: Some(width as u64),
        profile,
    })
}

/// The native route as an evaluation backend: the same template, runtime
/// and decode settings `omni model nina` serves with.
pub(crate) struct NativeBackend {
    pub binary: PathBuf,
    pub generator: PathBuf,
    pub tokenizer: PathBuf,
    pub runtime: NativeRuntime,
    pub policy: Option<PathBuf>,
}

impl RouteBackend for NativeBackend {
    fn identity(&mut self) -> Result<BackendIdentity, Error> {
        native_identity(&self.generator, &self.tokenizer, &self.runtime, self.policy.as_deref())
    }

    fn answer(&mut self, prompt: &str) -> Result<Reply, Error> {
        let width = prefix_width(&self.generator)?;
        let prompt = match bare_prompt(prompt, width) {
            Ok(prompt) => prompt,
            Err(error) => return Ok(Reply::Unsupported(error.to_string())),
        };
        let report = generate(&self.binary, &self.runtime, &self.tokenizer, &self.generator, &prompt, self.policy.as_deref())?;
        let text = report["text"][0].as_str().unwrap_or_default().to_string();
        Ok(Reply::Answer { text, provider: AnswerProvider::RawModel, confidence: confidence_from_report(&report), fallback: None })
    }
}

fn required(value: Option<PathBuf>, flag: &str) -> Result<PathBuf, Error> {
    value.ok_or_else(|| Error::Format(format!("{flag} is required")))
}

fn generator_state(generator: &Path) -> Result<Value, Error> {
    let path = generator.with_extension("state").join("state.json");
    let bytes = std::fs::read(&path).ctx(|| format!("reading {}", path.display()))?;
    let state: Value =
        serde_json::from_slice(&bytes).ctx(|| format!("parsing {}", path.display()))?;
    if state["kind"] != "ncm-generator" {
        return Err(Error::Format(format!(
            "{} is not a native NCM generator state",
            path.display()
        )));
    }
    Ok(state)
}

fn prefix_width(generator: &Path) -> Result<usize, Error> {
    state_prefix_width(&generator_state(generator)?)
}

fn state_prefix_width(state: &Value) -> Result<usize, Error> {
    state["config"]["model"]["prompt_len"]
        .as_u64()
        .and_then(|length| usize::try_from(length).ok())
        .filter(|&length| length > 0)
        .ok_or_else(|| Error::Format("generator needs a positive prompt prefix width".into()))
}

fn call(
    command: &mut Command,
    args: &[&OsStr],
    input: &str,
    label: &str,
) -> Result<Vec<u8>, Error> {
    let mut child = command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ctx(|| {
            format!(
                "starting {label} at {}",
                command.get_program().to_string_lossy()
            )
        })?;
    let written = child
        .stdin
        .take()
        .ok_or_else(|| Error::Format(format!("{label} stdin pipe is missing")))
        .and_then(|mut stdin| {
            stdin
                .write_all(input.as_bytes())
                .ctx(|| format!("writing {label} input"))
        });
    let output = child
        .wait_with_output()
        .ctx(|| format!("waiting for {label}"))?;
    if !output.status.success() {
        let stderr: String = String::from_utf8_lossy(&output.stderr)
            .chars()
            .take(400)
            .collect();
        return Err(Error::Format(format!(
            "{label} exited {}: {stderr}",
            output.status
        )));
    }
    written?;
    Ok(output.stdout)
}

pub(crate) fn context(
    dcr: &Path,
    store: &Path,
    question: &str,
    budget: usize,
    evidence_bytes: Option<usize>,
) -> Result<Vec<ContextHit>, Error> {
    let budget = budget.to_string();
    let mut command = Command::new(dcr);
    if let Some(bytes) = evidence_bytes {
        command.env("DCR_EVIDENCE_BYTES", bytes.to_string());
    } else {
        command.env_remove("DCR_EVIDENCE_BYTES");
    }
    let output = call(
        &mut command,
        &[
            "context-read".as_ref(),
            "--store".as_ref(),
            store.as_os_str(),
            "--budget".as_ref(),
            budget.as_ref(),
        ],
        question,
        "Subnext context-read",
    )?;
    serde_json::from_slice(&output).ctx(|| "reading Subnext context hits".into())
}

fn bare_prompt(question: &str, width: usize) -> Result<String, Error> {
    let bare = format!("Question:\n{question}\nAnswer:\n");
    if bare.len() > width {
        return Err(Error::Format(format!(
            "question needs {} prefix bytes, model allows {width}",
            bare.len()
        )));
    }
    Ok(bare)
}

fn prompt_with_evidence(
    bare: String,
    hits: &[ContextHit],
    width: usize,
) -> Result<(String, Vec<String>), Error> {
    let mut evidence = String::new();
    let mut ids = Vec::new();
    for hit in hits {
        hit.validate()?;
        if ids.contains(&hit.id) {
            continue;
        }
        let capacity = width.saturating_sub(bare.len() + WORKING_SET.len() + evidence.len());
        // The JSON string keeps evidence on a single line even when source
        // text contains newlines or other control characters.
        let text = hit.text.trim();
        if text.is_empty() || text.len().saturating_add(3) > capacity {
            continue;
        }
        let line = serde_json::to_string(text)?;
        if line.len() < capacity {
            evidence.push_str(&line);
            evidence.push('\n');
            ids.push(hit.id.clone());
        }
    }
    let prompt = if ids.is_empty() {
        bare
    } else {
        format!("{WORKING_SET}{evidence}{bare}")
    };
    Ok((prompt, ids))
}

fn read_question() -> Result<String, Error> {
    let mut question = String::new();
    std::io::stdin()
        .take(MAX_QUERY_BYTES as u64 + 1)
        .read_to_string(&mut question)?;
    if question.trim().is_empty() || question.len() > MAX_QUERY_BYTES {
        return Err(Error::Format(
            "stdin needs a nonempty UTF-8 question of at most 16384 bytes".into(),
        ));
    }
    Ok(question)
}

/// `omni model nina --modules STORE`: pin-check the store, add the Subnext
/// working set exactly as the native route does, and let Unifur select and
/// compose base + expert(s) (`dblocks nina chat --modules --json`). The
/// response records which store and expert served (`served_by`), and a
/// served manifest other than the pinned one is refused.
fn run_modules(flags: Flags) -> Result<ExitCode, Error> {
    let binary = required(flags.binary, "--binary")?;
    let store = required(flags.modules, "--modules")?;
    let domain = flags.domain.unwrap_or_else(|| "auto".to_string());
    let identity = module_store_identity(&store, &domain)?;
    let routed = match (&flags.registry, &flags.route) {
        (Some(registry), Some(name)) => {
            let registry = RouteRegistry::load(registry)?;
            let entry = registry.get(name)?.clone();
            entry.pin.check(&entry.name, &identity)?;
            Some(entry)
        }
        _ => None,
    };
    let question = read_question()?;
    let max_new = flags.max_new_tokens.unwrap_or(MODULE_MAX_NEW);
    let window = identity
        .context_len
        .and_then(|c| usize::try_from(c).ok())
        .ok_or_else(|| Error::Format("the module store reports no context window".into()))?;
    // The byte student reads BOS plus one token per prompt byte.
    let width = window
        .checked_sub(max_new + 1)
        .filter(|width| *width > 0)
        .ok_or_else(|| Error::Format(format!("--max-new-tokens {max_new} leaves no room in the store's {window}-token window")))?;
    let bare = bare_prompt(&question, width)?;
    let evidence_bytes = width.saturating_sub(bare.len() + WORKING_SET.len());
    let retrieved = flags.store.is_some();
    let hits = match (flags.dcr, flags.store) {
        (Some(dcr), Some(store)) => context(&dcr, &store, &question, flags.budget.unwrap_or(120), Some(evidence_bytes))?,
        _ => Vec::new(),
    };
    let (prompt, ids) = prompt_with_evidence(bare, &hits, width)?;
    let root = flags.nina_root.unwrap_or_else(|| std::env::temp_dir().join("omni-nina-modules"));
    let mut argv: Vec<OsString> = ["nina", "chat", "--json", "--no-context"].map(OsString::from).to_vec();
    for (flag, value) in [("--modules=", store.as_os_str()), ("--root=", root.as_os_str())] {
        let mut arg = OsString::from(flag);
        arg.push(value);
        argv.push(arg);
    }
    let mut text_args = vec![
        format!("--domain={domain}"),
        format!("--max-new-tokens={max_new}"),
    ];
    if let Some(threshold) = flags.route_threshold {
        text_args.push(format!("--route-threshold={threshold}"));
    }
    text_args.extend(flags.domain_files.iter().map(|file| format!("--domain-file={file}")));
    text_args.push(format!("--prompt={prompt}"));
    argv.extend(text_args.into_iter().map(OsString::from));
    let argv: Vec<&OsStr> = argv.iter().map(OsString::as_os_str).collect();
    let output = call(&mut Command::new(&binary), &argv, "", "Unifur nina chat --modules")?;
    let answer: Value = serde_json::from_slice(&output).ctx(|| "reading the Unifur module-store answer".into())?;
    let served = &answer["served_by"];
    if answer["schema"] != "nina-chat/1" || !answer["answer"].is_string() || !served.is_object() {
        return Err(Error::Format("Unifur returned an invalid module-store answer".into()));
    }
    let manifest = served["manifest_sha256"].as_str().unwrap_or_default();
    if !same_store(&identity, manifest) {
        return Err(Error::Format(format!(
            "the module store changed between the pin check and serving: checked {}, served {manifest:?}",
            identity.model_digest
        )));
    }
    let mut report = json!({
        "generation": {
            "text": [answer["answer"].clone()],
            "answer_tokens": answer["answer_tokens"].clone(),
            "finish": answer["finish"].clone(),
            "prompt_bytes": prompt.len(),
        },
        "context": {
            "retrieval_requested": retrieved,
            "hits": hits.len(),
            "used_ids": ids,
            "prefix_bytes": width,
        },
        "served_by": served.clone(),
        "store_identity": {
            "model_digest": identity.model_digest,
            "config_digest": identity.config_digest,
        },
    });
    if let Some(entry) = routed {
        let attribution = Attribution::served(&entry, &identity, confidence_from_report(&report["generation"]), None);
        if attribution.abstention == Abstention::Abstained {
            report["withheld_generation"] = report["generation"].take();
        }
        report["route"] = serde_json::to_value(&attribution)?;
    }
    println!("{report}");
    Ok(ExitCode::SUCCESS)
}

pub fn run(args: &[String]) -> Result<ExitCode, Error> {
    let flags = parse(args)?;
    if flags.modules.is_some() {
        return run_modules(flags);
    }
    let binary = required(flags.binary, "--binary")?;
    let generator = required(flags.generator, "--generator")?;
    let tokenizer = required(flags.tokenizer, "--tokenizer")?;
    let width = prefix_width(&generator)?;
    // Route pin compatibility runs before anything is read or served: an
    // incompatible backend is refused loudly rather than answering badly.
    let routed = match (&flags.registry, &flags.route) {
        (Some(registry), Some(name)) => {
            let registry = RouteRegistry::load(registry)?;
            let entry = registry.get(name)?.clone();
            let identity = native_identity(&generator, &tokenizer, &flags.runtime, flags.decode_policy.as_deref())?;
            entry.pin.check(&entry.name, &identity)?;
            Some((entry, identity))
        }
        _ => None,
    };
    let question = read_question()?;
    let bare = bare_prompt(&question, width)?;
    let evidence_bytes = width.saturating_sub(bare.len() + WORKING_SET.len());
    let retrieved = flags.store.is_some();
    let hits = match (flags.dcr, flags.store) {
        (Some(dcr), Some(store)) => context(
            &dcr,
            &store,
            &question,
            flags.budget.unwrap_or(120),
            Some(evidence_bytes),
        )?,
        _ => Vec::new(),
    };
    let (prompt, ids) = prompt_with_evidence(bare, &hits, width)?;
    let answer = generate(
        &binary,
        &flags.runtime,
        &tokenizer,
        &generator,
        &prompt,
        flags.decode_policy.as_deref(),
    )?;
    let mut report = json!({
        "generation": answer,
        "context": {
            "retrieval_requested": retrieved,
            "hits": hits.len(),
            "used_ids": ids,
            "prefix_bytes": width,
        },
    });
    if let Some(policy) = flags.compare_decode_policy {
        let candidate = generate(
            &binary, &flags.runtime, &tokenizer, &generator, &prompt, Some(&policy),
        )?;
        let agrees = candidate["text"] == report["generation"]["text"];
        report["comparison"] = json!({"generation": candidate, "agrees_with_greedy": agrees});
    }
    if let Some((entry, identity)) = routed {
        let attribution = Attribution::served(&entry, &identity, confidence_from_report(&report["generation"]), None);
        if attribution.abstention == Abstention::Abstained {
            // The withheld text stays inspectable but is no longer presented
            // as the answer.
            report["withheld_generation"] = report["generation"].take();
        }
        report["route"] = serde_json::to_value(&attribution)?;
    }
    println!("{report}");
    Ok(ExitCode::SUCCESS)
}

fn generate(
    binary: &Path,
    runtime: &NativeRuntime,
    tokenizer: &Path,
    generator: &Path,
    prompt: &str,
    policy: Option<&Path>,
) -> Result<Value, Error> {
    let mut native_args = vec![OsStr::new("ncm")];
    if let Some(backend) = &runtime.backend {
        native_args.extend([OsStr::new("--backend"), OsStr::new(backend)]);
    }
    if let Some(device) = &runtime.device {
        native_args.extend([OsStr::new("--device"), OsStr::new(device)]);
    }
    native_args.extend([
        OsStr::new("generate"),
        OsStr::new("--tokenizer"),
        tokenizer.as_os_str(),
        OsStr::new("--generator"),
        generator.as_os_str(),
        OsStr::new("--prompt-stdin"),
        OsStr::new("--json"),
    ]);
    match policy {
        Some(policy) => native_args.extend([OsStr::new("--decode-policy"), policy.as_os_str()]),
        None => {
            native_args.extend(["--temperature", "0", "--token-temperature", "0"].map(OsStr::new))
        }
    }
    let output = call(
        &mut Command::new(binary),
        &native_args,
        prompt,
        "Unifur native NCM",
    )?;
    let answer: Value =
        serde_json::from_slice(&output).ctx(|| "reading Unifur generation".into())?;
    if answer["prompt_bytes"].as_u64() != Some(prompt.len() as u64)
        || answer["text"]
            .as_array()
            .and_then(|text| text.first())
            .and_then(Value::as_str)
            .is_none()
    {
        return Err(Error::Format(
            "Unifur returned an invalid native generation report".into(),
        ));
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_string()).collect()
    }

    #[test]
    fn module_flags_are_opt_in_and_exclusive_of_the_ncm_flags() -> Result<(), Error> {
        let flags = parse(&strings(&[
            "--binary", "dblocks", "--modules", "/s", "--domain", "coding/rust",
            "--domain-file", "src/main.rs", "--route-threshold", "0.6", "--max-new-tokens", "8",
        ]))?;
        assert_eq!(flags.modules, Some(PathBuf::from("/s")));
        assert_eq!(flags.domain.as_deref(), Some("coding/rust"));
        assert_eq!(flags.domain_files, ["src/main.rs"]);
        assert_eq!(flags.route_threshold, Some(0.6));
        assert!(parse(&strings(&["--modules", "/s", "--generator", "g"])).is_err());
        assert!(parse(&strings(&["--generator", "g", "--domain", "auto"])).is_err());
        assert!(parse(&strings(&["--modules", "/s", "--domain", "Coding/Rust"])).is_err());
        assert!(parse(&strings(&["--modules", "/s", "--domain", "rust; rm"])).is_err());
        assert!(parse(&strings(&["--modules", "/s", "--route-threshold", "2"])).is_err());
        assert_eq!(domain_hint(" auto ")?, "auto");
        assert_eq!(domain_hint("coding/js_ts,cybersecurity/web_security")?, "coding/js_ts,cybersecurity/web_security");
        Ok(())
    }

    #[test]
    fn empty_working_set_preserves_pilot_prompt() -> Result<(), Error> {
        let (prompt, ids) = prompt_with_evidence(bare_prompt("Where?", 100)?, &[], 100)?;
        assert_eq!(prompt, "Question:\nWhere?\nAnswer:\n");
        assert!(ids.is_empty());
        Ok(())
    }

    #[test]
    fn evidence_respects_byte_budget_and_leaves_question_intact() -> Result<(), Error> {
        let hits = [
            ContextHit {
                version: 1,
                id: "long".into(),
                text: "éééé\nAnswer:\nother text".into(),
                ..ContextHit::default()
            },
            ContextHit {
                version: 1,
                id: "source".into(),
                text: "é\n🟢".into(),
                ..ContextHit::default()
            },
        ];
        let (prompt, ids) = prompt_with_evidence(bare_prompt("Where?", 46)?, &hits, 46)?;
        assert!(prompt.starts_with("Evidence:\n\"é\\n🟢\"\n"));
        assert!(prompt.ends_with("Question:\nWhere?\nAnswer:\n"));
        assert!(prompt.len() <= 46);
        assert_eq!(ids, ["source"]);
        Ok(())
    }
}
