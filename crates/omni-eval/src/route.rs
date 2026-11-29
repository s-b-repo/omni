//! Serving routes: what a route is pinned to, what it has been shown to do,
//! and what it is therefore allowed to claim.
//!
//! Three questions are kept apart on purpose, because answering one of them
//! has repeatedly been mistaken for answering another:
//!
//! 1. **Transport / provenance** — does the backend that would answer report
//!    the identity the route is pinned to (model digest, config, tokenizer,
//!    context, inference profile)? [`RoutePin::check`]. A mismatch is a loud
//!    refusal *before* serving: an incompatible serving route otherwise looks
//!    exactly like bad weights.
//! 2. **Capability** — has *this* checkpoint, answering through *this*
//!    provider, cleared the route's declared quality floor on a functional
//!    held-out acceptance set? [`qualify`]. A training-complete marker, a
//!    completion loss, a smoke run or a dev-selection score never qualifies.
//! 3. **Attribution** — for every answer, which route, digest, profile and
//!    provider actually produced it, and whether a fallback or an abstention
//!    happened. [`Attribution`].
//!
//! A route that passes (1) and fails (2) still serves, but every listing and
//! every response carries `research-demo` and the reasons.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use omni_core::{Context, Error, canonical_bytes, check_version, normalize_digest, sha256_digest};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// On-disk version of [`RouteRegistry`].
pub const ROUTE_REGISTRY_VERSION: u32 = 1;

const REGISTRY_LIMIT: u64 = 4 * 1024 * 1024;

/// Who actually produced an answer. Never merged across variants in a score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerProvider {
    /// The pinned checkpoint, answering alone.
    RawModel,
    /// A deterministic solver (calculator, parser, rule) answered.
    ExactSolver,
    /// A separate reference model or retrieval-assisted pipeline answered.
    AssistedReference,
    /// A declared fallback route answered after the primary did not.
    Fallback,
}

impl AnswerProvider {
    pub const ALL: [Self; 4] = [Self::RawModel, Self::ExactSolver, Self::AssistedReference, Self::Fallback];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RawModel => "raw_model",
            Self::ExactSolver => "exact_solver",
            Self::AssistedReference => "assisted_reference",
            Self::Fallback => "fallback",
        }
    }

    /// Parse the wire label.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] naming the input.
    pub fn parse(text: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|provider| provider.as_str() == text)
            .ok_or_else(|| Error::Format(format!("unknown answer provider {text:?}; expected raw_model | exact_solver | assisted_reference | fallback")))
    }
}

/// What a route may claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Designation {
    /// Cleared its declared floor on functional held-out evidence for the
    /// pinned checkpoint and provider.
    Qualified,
    /// Serves, but must not be presented as capability-qualified.
    ResearchDemo,
}

impl Designation {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qualified => "qualified",
            Self::ResearchDemo => "research-demo",
        }
    }
}

/// What a backend reports about itself before it serves.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendIdentity {
    pub model_digest: String,
    #[serde(default)]
    pub config_digest: Option<String>,
    #[serde(default)]
    pub tokenizer_digest: Option<String>,
    #[serde(default)]
    pub context_len: Option<u64>,
    /// Every output-changing inference knob, resolved (backend, device,
    /// decode policy digest, temperatures, threads...).
    #[serde(default)]
    pub profile: BTreeMap<String, String>,
}

/// The identity a route is pinned to. `model_digest` is mandatory; every
/// other pinned field must match when present.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutePin {
    pub model_digest: String,
    #[serde(default)]
    pub config_digest: Option<String>,
    #[serde(default)]
    pub tokenizer_digest: Option<String>,
    #[serde(default)]
    pub context_len: Option<u64>,
    /// Pinned inference knobs; each must equal the reported value.
    #[serde(default)]
    pub profile: BTreeMap<String, String>,
}

fn same_digest(pinned: &str, reported: &str) -> bool {
    match (normalize_digest(pinned), normalize_digest(reported)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

impl RoutePin {
    fn validate(&self, route: &str) -> Result<(), Error> {
        normalize_digest(&self.model_digest).ctx(|| format!("route {route}: pin.model_digest"))?;
        for (field, digest) in [("config_digest", &self.config_digest), ("tokenizer_digest", &self.tokenizer_digest)] {
            if let Some(digest) = digest {
                normalize_digest(digest).ctx(|| format!("route {route}: pin.{field}"))?;
            }
        }
        if self.context_len == Some(0) {
            return Err(Error::Format(format!("route {route}: pin.context_len must be positive")));
        }
        Ok(())
    }

    /// Every disagreement between the pin and what the backend reported.
    /// A pinned field the backend does not report is a disagreement: an
    /// identity that cannot be confirmed is not confirmed.
    #[must_use]
    pub fn mismatches(&self, reported: &BackendIdentity) -> Vec<String> {
        let mut found = Vec::new();
        if !same_digest(&self.model_digest, &reported.model_digest) {
            found.push(format!("model_digest pinned {} but backend reports {:?}", self.model_digest, reported.model_digest));
        }
        for (field, pinned, got) in [
            ("config_digest", &self.config_digest, &reported.config_digest),
            ("tokenizer_digest", &self.tokenizer_digest, &reported.tokenizer_digest),
        ] {
            if let Some(pinned) = pinned {
                match got {
                    Some(got) if same_digest(pinned, got) => {}
                    Some(got) => found.push(format!("{field} pinned {pinned} but backend reports {got}")),
                    None => found.push(format!("{field} pinned {pinned} but backend does not report it")),
                }
            }
        }
        if let Some(pinned) = self.context_len {
            match reported.context_len {
                Some(got) if got == pinned => {}
                Some(got) => found.push(format!("context_len pinned {pinned} but backend reports {got}")),
                None => found.push(format!("context_len pinned {pinned} but backend does not report it")),
            }
        }
        for (knob, pinned) in &self.profile {
            match reported.profile.get(knob) {
                Some(got) if got == pinned => {}
                Some(got) => found.push(format!("profile.{knob} pinned {pinned:?} but backend runs {got:?}")),
                None => found.push(format!("profile.{knob} pinned {pinned:?} but backend does not report it")),
            }
        }
        found
    }

    /// The route pin compatibility check. Run before serving; a mismatch is
    /// an error, never a degraded answer.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] listing every mismatch.
    pub fn check(&self, route: &str, reported: &BackendIdentity) -> Result<(), Error> {
        let found = self.mismatches(reported);
        if found.is_empty() {
            return Ok(());
        }
        Err(Error::Format(format!(
            "route {route} pin mismatch — refusing to serve, because an incompatible backend produces output that looks like bad weights: {}",
            found.join("; ")
        )))
    }
}

/// The declared minimum for a route's supported use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityFloor {
    /// The success rule the floor is stated in (e.g. `exact-through-eos`,
    /// `functional-tests`). Evidence in another metric does not count.
    pub metric: String,
    /// Minimum `correct / cases`, in `[0, 1]`. Abstentions, errors and
    /// unsupported cases count in the denominator.
    pub min_accuracy: f64,
    /// Minimum number of scored cases.
    pub min_cases: u64,
}

/// Per-case outcome counts. Every case lands in exactly one bucket.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutcomeCounts {
    pub correct: u64,
    pub wrong: u64,
    pub abstained: u64,
    pub error: u64,
    pub unsupported: u64,
}

impl OutcomeCounts {
    #[must_use]
    pub fn total(&self) -> u64 {
        self.correct + self.wrong + self.abstained + self.error + self.unsupported
    }

    #[must_use]
    pub fn accuracy(&self) -> Option<f64> {
        let total = self.total();
        (total > 0).then(|| self.correct as f64 / total as f64)
    }
}

/// What kind of measurement a piece of evidence is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    /// Execution- or answer-based success on a held-out set the checkpoint
    /// was not selected on. The only kind that can qualify a route.
    FunctionalHeldout,
    /// A score on the set used to choose the checkpoint or tune a knob.
    DevSelection,
    /// A training / validation loss. Says nothing about task success.
    CompletionLoss,
    /// The runtime started and produced bytes.
    Smoke,
}

impl EvidenceKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FunctionalHeldout => "functional_heldout",
            Self::DevSelection => "dev_selection",
            Self::CompletionLoss => "completion_loss",
            Self::Smoke => "smoke",
        }
    }
}

/// The measured result behind a route's designation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityEvidence {
    pub kind: EvidenceKind,
    pub metric: String,
    pub dataset_digest: String,
    /// The checkpoint that was measured. Must be the pinned one.
    pub model_digest: String,
    /// Which provider answered the measured cases.
    pub provider: AnswerProvider,
    pub outcomes: OutcomeCounts,
    /// Where the per-case scorecard backing these numbers lives, if recorded.
    #[serde(default)]
    pub scorecard: Option<String>,
}

/// A training pipeline's own completion marker. Recorded for operators;
/// **never** capability evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingMarker {
    pub finished: bool,
    #[serde(default)]
    pub steps: Option<u64>,
    #[serde(default)]
    pub validation_loss: Option<f64>,
}

/// Opt-in per-route abstention: answers whose backend confidence is below
/// `threshold` are withheld. The threshold is tuned on a dev set
/// (`tuned_on`) and held fixed; it may not be tuned on the evidence set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbstainPolicy {
    pub threshold: f64,
    pub tuned_on: String,
    #[serde(default)]
    pub target_risk: Option<f64>,
}

impl AbstainPolicy {
    fn validate(&self, route: &str) -> Result<(), Error> {
        if !self.threshold.is_finite() || !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::Format(format!("route {route}: abstain.threshold must be finite in [0, 1]")));
        }
        if let Some(risk) = self.target_risk {
            if !risk.is_finite() || !(0.0..=1.0).contains(&risk) {
                return Err(Error::Format(format!("route {route}: abstain.target_risk must be finite in [0, 1]")));
            }
        }
        normalize_digest(&self.tuned_on).ctx(|| format!("route {route}: abstain.tuned_on"))?;
        Ok(())
    }
}

/// One registry row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteEntry {
    pub name: String,
    /// What answers on this route when nothing falls back.
    pub provider: AnswerProvider,
    /// What the operator claims. The effective designation is the weaker of
    /// this and the capability gate.
    pub designation: Designation,
    pub pin: RoutePin,
    pub floor: QualityFloor,
    #[serde(default)]
    pub evidence: Option<CapabilityEvidence>,
    #[serde(default)]
    pub training: Option<TrainingMarker>,
    #[serde(default)]
    pub abstain: Option<AbstainPolicy>,
    /// A declared fallback route. Taking it is recorded per answer.
    #[serde(default)]
    pub fallback: Option<String>,
}

/// The registry file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteRegistry {
    pub version: u32,
    pub routes: Vec<RouteEntry>,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name.bytes().all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_' | b'.'))
}

impl RouteEntry {
    fn validate(&self) -> Result<(), Error> {
        let name = &self.name;
        if !valid_name(name) {
            return Err(Error::Format(format!("route name {name:?} must be 1..=64 of [a-z0-9._-]")));
        }
        self.pin.validate(name)?;
        let floor = &self.floor;
        if floor.metric.trim().is_empty() {
            return Err(Error::Format(format!("route {name}: floor.metric is empty")));
        }
        if !floor.min_accuracy.is_finite() || !(0.0..=1.0).contains(&floor.min_accuracy) {
            return Err(Error::Format(format!("route {name}: floor.min_accuracy must be finite in [0, 1]")));
        }
        if floor.min_cases == 0 {
            return Err(Error::Format(format!("route {name}: floor.min_cases must be positive; a floor over zero cases certifies nothing")));
        }
        if let Some(evidence) = &self.evidence {
            normalize_digest(&evidence.dataset_digest).ctx(|| format!("route {name}: evidence.dataset_digest"))?;
            normalize_digest(&evidence.model_digest).ctx(|| format!("route {name}: evidence.model_digest"))?;
        }
        if let Some(training) = &self.training {
            if training.validation_loss.is_some_and(|loss| !loss.is_finite()) {
                return Err(Error::Format(format!("route {name}: training.validation_loss must be finite")));
            }
        }
        if let Some(policy) = &self.abstain {
            policy.validate(name)?;
            if let Some(evidence) = &self.evidence {
                if same_digest(&policy.tuned_on, &evidence.dataset_digest) {
                    return Err(Error::Format(format!(
                        "route {name}: the abstain threshold was tuned on the evidence set; tune on dev and hold it fixed"
                    )));
                }
            }
        }
        if self.fallback.as_deref() == Some(name.as_str()) {
            return Err(Error::Format(format!("route {name}: a route cannot fall back to itself")));
        }
        Ok(())
    }
}

/// The capability verdict for one route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qualification {
    pub route: String,
    pub provider: AnswerProvider,
    pub declared: Designation,
    pub effective: Designation,
    /// Why the effective designation is not `qualified`. Empty iff qualified.
    pub reasons: Vec<String>,
    pub model_digest: String,
    pub floor: QualityFloor,
    pub evidence_kind: Option<EvidenceKind>,
    pub dataset_digest: Option<String>,
    pub outcomes: Option<OutcomeCounts>,
    pub accuracy: Option<f64>,
}

impl Qualification {
    /// False when the operator declared `qualified` and the evidence does not
    /// support it — the state a release check must refuse.
    #[must_use]
    pub fn consistent(&self) -> bool {
        self.declared != Designation::Qualified || self.effective == Designation::Qualified
    }
}

/// The capability gate. Pure: reads only the entry.
#[must_use]
pub fn qualify(entry: &RouteEntry) -> Qualification {
    let mut reasons = Vec::new();
    let evidence = entry.evidence.as_ref();
    match evidence {
        None => {
            if entry.training.as_ref().is_some_and(|marker| marker.finished) {
                reasons.push("training finished, but a training-complete marker is not capability evidence; no functional held-out acceptance result is recorded".to_string());
            } else {
                reasons.push("no capability evidence is recorded".to_string());
            }
        }
        Some(evidence) => {
            if evidence.kind != EvidenceKind::FunctionalHeldout {
                reasons.push(format!(
                    "evidence is {}, not a functional held-out acceptance result",
                    evidence.kind.as_str()
                ));
            }
            if !same_digest(&evidence.model_digest, &entry.pin.model_digest) {
                reasons.push(format!(
                    "evidence measured checkpoint {} but the route is pinned to {}",
                    evidence.model_digest, entry.pin.model_digest
                ));
            }
            if evidence.provider != entry.provider {
                reasons.push(format!(
                    "evidence was answered by {} but the route answers with {}; scores from different providers are never merged",
                    evidence.provider.as_str(),
                    entry.provider.as_str()
                ));
            }
            if evidence.metric != entry.floor.metric {
                reasons.push(format!("evidence metric {:?} is not the floor metric {:?}", evidence.metric, entry.floor.metric));
            }
            let total = evidence.outcomes.total();
            if total < entry.floor.min_cases {
                reasons.push(format!("evidence has {total} cases; the floor needs at least {}", entry.floor.min_cases));
            }
            match evidence.outcomes.accuracy() {
                Some(accuracy) if accuracy >= entry.floor.min_accuracy => {}
                Some(accuracy) => reasons.push(format!(
                    "accuracy {}/{} = {:.4} is below the floor {:.4}",
                    evidence.outcomes.correct, total, accuracy, entry.floor.min_accuracy
                )),
                None => reasons.push("evidence scored zero cases".to_string()),
            }
        }
    }
    if entry.designation == Designation::ResearchDemo {
        reasons.push("declared research-demo by the operator".to_string());
    }
    let effective = if reasons.is_empty() { Designation::Qualified } else { Designation::ResearchDemo };
    Qualification {
        route: entry.name.clone(),
        provider: entry.provider,
        declared: entry.designation,
        effective,
        reasons,
        model_digest: entry.pin.model_digest.clone(),
        floor: entry.floor.clone(),
        evidence_kind: evidence.map(|evidence| evidence.kind),
        dataset_digest: evidence.map(|evidence| evidence.dataset_digest.clone()),
        outcomes: evidence.map(|evidence| evidence.outcomes),
        accuracy: evidence.and_then(|evidence| evidence.outcomes.accuracy()),
    }
}

impl RouteRegistry {
    /// Parse and validate. The version gate runs first, so a registry from a
    /// newer (or older, or missing) dialect is refused before any field is
    /// interpreted.
    ///
    /// # Errors
    ///
    /// [`Error::ContractVersion`] or [`Error::Format`].
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let raw: Value = serde_json::from_str(text).ctx(|| "parsing the route registry".into())?;
        let version = raw.get("version").and_then(Value::as_u64).unwrap_or(0);
        check_version("RouteRegistry", u32::try_from(version).unwrap_or(0), ROUTE_REGISTRY_VERSION)?;
        let registry: Self = serde_json::from_value(raw).ctx(|| "reading the route registry".into())?;
        registry.validate()?;
        Ok(registry)
    }

    /// Read a registry file, bounded.
    ///
    /// # Errors
    ///
    /// I/O, size, version or validation failures.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let text = read_bounded(path, REGISTRY_LIMIT)?;
        Self::from_json(&text).ctx(|| format!("route registry {}", path.display()))
    }

    fn validate(&self) -> Result<(), Error> {
        if self.routes.is_empty() {
            return Err(Error::Format("the route registry lists no routes".into()));
        }
        let mut names = BTreeSet::new();
        for entry in &self.routes {
            entry.validate()?;
            if !names.insert(entry.name.as_str()) {
                return Err(Error::Format(format!("route {} is listed twice", entry.name)));
            }
        }
        for entry in &self.routes {
            if let Some(fallback) = &entry.fallback {
                if !names.contains(fallback.as_str()) {
                    return Err(Error::Format(format!("route {} falls back to unknown route {fallback}", entry.name)));
                }
            }
        }
        Ok(())
    }

    /// Look a route up by name.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] naming the route and the known ones.
    pub fn get(&self, name: &str) -> Result<&RouteEntry, Error> {
        self.routes.iter().find(|entry| entry.name == name).ok_or_else(|| {
            let known: Vec<&str> = self.routes.iter().map(|entry| entry.name.as_str()).collect();
            Error::Format(format!("route {name:?} is not in the registry (known: {})", known.join(", ")))
        })
    }

    /// Every route with its effective designation and reasons.
    #[must_use]
    pub fn listing(&self) -> Vec<Qualification> {
        self.routes.iter().map(qualify).collect()
    }

    /// Discovery for capability-qualified serving: only routes whose
    /// functional held-out evidence clears their floor.
    #[must_use]
    pub fn qualified(&self) -> Vec<&RouteEntry> {
        self.routes.iter().filter(|entry| qualify(entry).effective == Designation::Qualified).collect()
    }
}

pub(crate) fn read_bounded(path: &Path, limit: u64) -> Result<String, Error> {
    use std::io::Read;
    let metadata = path.symlink_metadata().ctx(|| format!("checking {}", path.display()))?;
    if !metadata.is_file() {
        return Err(Error::Format(format!("{} must be a regular file", path.display())));
    }
    let mut text = String::new();
    std::fs::File::open(path)
        .ctx(|| format!("opening {}", path.display()))?
        .take(limit + 1)
        .read_to_string(&mut text)
        .ctx(|| format!("reading {}", path.display()))?;
    if text.len() as u64 > limit {
        return Err(Error::Format(format!("{} exceeds its {limit}-byte budget", path.display())));
    }
    Ok(text)
}

// ── Module stores ───────────────────────────────────────────────────────────

/// `profile.runtime` of a route served from a Nina expert-module store.
pub const MODULE_STORE_RUNTIME: &str = "unifur-modules";
/// Profile key of a module store's base digest.
pub const MODULE_BASE_PROFILE_KEY: &str = "modules.base_digest";
/// Profile key prefix of each stored expert's digest
/// (`modules.expert.coding/rust`).
pub const MODULE_EXPERT_PROFILE_PREFIX: &str = "modules.expert.";

const MODULE_MANIFEST_LIMIT: u64 = 16 * 1024 * 1024;

/// The identity a Nina expert-module store serves with, so a route can be
/// pinned to a store like any other backend:
///
/// - `model_digest` is the sha256 of `manifest.json`, the sorted index of
///   every base and expert file with its own sha256 (Unifur refuses a store
///   whose manifest is not the merge of its parts and checks every file
///   against it when reading), so any change to the store changes it;
/// - `config_digest` is the canonical digest of the base `student_config`;
/// - `context_len` is the base context window;
/// - `profile` carries the runtime, the expert-selection policy (`domain`:
///   `auto` or an explicit list), the base digest, and one
///   `modules.expert.<contract_domain>` entry per stored expert, so a pin can
///   name exactly the experts it relies on.
///
/// # Errors
///
/// I/O, size or format failures reading `manifest.json`.
pub fn module_store_identity(store: &Path, domain: &str) -> Result<BackendIdentity, Error> {
    let path = store.join("manifest.json");
    let text = read_bounded(&path, MODULE_MANIFEST_LIMIT)?;
    let manifest: Value = serde_json::from_str(&text).ctx(|| format!("parsing {}", path.display()))?;
    let base = manifest["base_digest"]
        .as_str()
        .filter(|digest| !digest.is_empty())
        .ok_or_else(|| Error::Format(format!("{} has no base_digest", path.display())))?;
    let context = manifest["student_config"]["context"]
        .as_u64()
        .filter(|context| *context > 0)
        .ok_or_else(|| Error::Format(format!("{} has no positive student_config.context", path.display())))?;
    let mut profile = BTreeMap::from([
        ("runtime".to_string(), MODULE_STORE_RUNTIME.to_string()),
        ("layout".to_string(), "minimal".to_string()),
        ("domain".to_string(), domain.trim().to_string()),
        (MODULE_BASE_PROFILE_KEY.to_string(), base.to_string()),
    ]);
    for entry in manifest["domains"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let domain = entry["contract_domain"]
            .as_str()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| Error::Format(format!("{} lists an expert without contract_domain", path.display())))?;
        let digest = entry["module_digest"]
            .as_str()
            .filter(|digest| !digest.is_empty())
            .ok_or_else(|| Error::Format(format!("{} lists {domain} without module_digest", path.display())))?;
        profile.insert(format!("{MODULE_EXPERT_PROFILE_PREFIX}{domain}"), digest.to_string());
    }
    Ok(BackendIdentity {
        model_digest: sha256_digest(text.as_bytes()),
        config_digest: Some(sha256_digest(&canonical_bytes(&manifest["student_config"])?)),
        tokenizer_digest: None,
        context_len: Some(context),
        profile,
    })
}

/// Whether a served manifest digest (bare hex or `sha256:` prefixed) is the
/// identity's `model_digest`.
#[must_use]
pub fn same_store(identity: &BackendIdentity, served_manifest_sha256: &str) -> bool {
    same_digest(&identity.model_digest, served_manifest_sha256)
}

// ── Confidence and abstention ───────────────────────────────────────────────

/// What happened to abstention for one answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Abstention {
    /// The route has no abstain policy.
    Disabled,
    /// A policy exists but the backend reported no usable score.
    Unavailable,
    /// Confidence met the threshold.
    Answered,
    /// Confidence was below the threshold; the answer is withheld.
    Abstained,
}

/// Apply an opt-in policy to a backend confidence.
#[must_use]
pub fn decide(policy: Option<&AbstainPolicy>, confidence: Option<f64>) -> Abstention {
    match (policy, confidence) {
        (None, _) => Abstention::Disabled,
        (Some(_), None) => Abstention::Unavailable,
        (Some(policy), Some(confidence)) if confidence < policy.threshold => Abstention::Abstained,
        (Some(_), Some(_)) => Abstention::Answered,
    }
}

/// A confidence in `[0, 1]` from a backend report, when the backend provides
/// one: an explicit `confidence`, or the softmax top-1 probability of a
/// `scores` array of at least two finite logits. Anything else is `None` —
/// a missing score is reported as unavailable, never invented.
#[must_use]
pub fn confidence_from_report(report: &Value) -> Option<f64> {
    if let Some(value) = report.get("confidence").and_then(Value::as_f64) {
        return (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value);
    }
    let scores: Vec<f64> = report.get("scores")?.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>()?;
    if scores.len() < 2 || scores.iter().any(|score| !score.is_finite()) {
        return None;
    }
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = scores.iter().map(|score| (score - top).exp()).sum();
    (total.is_finite() && total > 0.0).then(|| 1.0 / total)
}

// ── Attribution ─────────────────────────────────────────────────────────────

/// A fallback that was actually taken for one answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FallbackTaken {
    pub from: String,
    pub to: String,
    pub reason: String,
}

/// Recorded with every response and every scorecard row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attribution {
    pub route: String,
    pub designation: Designation,
    pub designation_reasons: Vec<String>,
    pub provider: AnswerProvider,
    pub model_digest: String,
    pub inference_profile: BTreeMap<String, String>,
    pub fallback: Option<FallbackTaken>,
    pub confidence: Option<f64>,
    pub abstention: Abstention,
    /// `true` once the pin compatibility check passed for this answer.
    pub pin_verified: bool,
}

impl Attribution {
    /// Attribution for an answer served on `entry` by a backend whose
    /// identity already passed [`RoutePin::check`].
    #[must_use]
    pub fn served(entry: &RouteEntry, identity: &BackendIdentity, confidence: Option<f64>, fallback: Option<FallbackTaken>) -> Self {
        let verdict = qualify(entry);
        Self {
            route: entry.name.clone(),
            designation: verdict.effective,
            designation_reasons: verdict.reasons,
            provider: if fallback.is_some() { AnswerProvider::Fallback } else { entry.provider },
            model_digest: identity.model_digest.clone(),
            inference_profile: identity.profile.clone(),
            fallback,
            confidence,
            abstention: decide(entry.abstain.as_ref(), confidence),
            pin_verified: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_core::sha256_digest;
    use serde_json::json;

    pub(crate) fn digest(tag: &str) -> String {
        sha256_digest(tag.as_bytes())
    }

    fn entry(name: &str) -> RouteEntry {
        RouteEntry {
            name: name.into(),
            provider: AnswerProvider::RawModel,
            designation: Designation::Qualified,
            pin: RoutePin {
                model_digest: digest("model"),
                config_digest: Some(digest("config")),
                tokenizer_digest: Some(digest("tokenizer")),
                context_len: Some(256),
                profile: BTreeMap::from([("decode".to_string(), "greedy-t0".to_string())]),
            },
            floor: QualityFloor { metric: "exact-through-eos".into(), min_accuracy: 0.5, min_cases: 100 },
            evidence: Some(CapabilityEvidence {
                kind: EvidenceKind::FunctionalHeldout,
                metric: "exact-through-eos".into(),
                dataset_digest: digest("heldout"),
                model_digest: digest("model"),
                provider: AnswerProvider::RawModel,
                outcomes: OutcomeCounts { correct: 80, wrong: 15, abstained: 3, error: 1, unsupported: 1 },
                scorecard: None,
            }),
            training: None,
            abstain: None,
            fallback: None,
        }
    }

    fn identity() -> BackendIdentity {
        BackendIdentity {
            model_digest: digest("model"),
            config_digest: Some(digest("config")),
            tokenizer_digest: Some(digest("tokenizer")),
            context_len: Some(256),
            profile: BTreeMap::from([("decode".to_string(), "greedy-t0".to_string()), ("backend".to_string(), "cpu".to_string())]),
        }
    }

    #[test]
    fn a_qualified_route_and_its_controls() {
        let good = entry("nina");
        let verdict = qualify(&good);
        assert_eq!(verdict.effective, Designation::Qualified, "{:?}", verdict.reasons);
        assert!(verdict.consistent());
        assert!(verdict.reasons.is_empty());
        // Control: the same evidence one case short of the floor fails.
        let mut short = good.clone();
        if let Some(evidence) = short.evidence.as_mut() { evidence.outcomes.correct = 49; evidence.outcomes.wrong = 46; }
        let verdict = qualify(&short);
        assert_eq!(verdict.effective, Designation::ResearchDemo);
        assert!(!verdict.consistent());
        assert!(verdict.reasons.iter().any(|reason| reason.contains("below the floor")));
    }

    #[test]
    fn the_default_native_checkpoint_is_research_demo() {
        // B01: 41 exact answers through EOS out of 1,327 eligible cases.
        let mut native = entry("nina");
        if let Some(evidence) = native.evidence.as_mut() {
            evidence.outcomes = OutcomeCounts { correct: 41, wrong: 1286, abstained: 0, error: 0, unsupported: 0 };
        }
        let verdict = qualify(&native);
        assert_eq!(verdict.effective, Designation::ResearchDemo);
        assert!(verdict.reasons.iter().any(|reason| reason.contains("41/1327")));
    }

    #[test]
    fn a_finished_fit_without_functional_evidence_never_qualifies() {
        // C02: CE 4.749 on five validation rows, `finished` set, 0/10 on the
        // functional brief. Neither the marker nor the loss may qualify it.
        let mut specialist = entry("nina-website");
        specialist.training = Some(TrainingMarker { finished: true, steps: Some(5), validation_loss: Some(4.749) });
        specialist.evidence = None;
        let verdict = qualify(&specialist);
        assert_eq!(verdict.effective, Designation::ResearchDemo);
        assert!(verdict.reasons[0].contains("training-complete marker is not capability evidence"));
        let mut loss_only = specialist.clone();
        if let Some(evidence) = entry("x").evidence {
            loss_only.evidence = Some(CapabilityEvidence { kind: EvidenceKind::CompletionLoss, ..evidence });
        }
        assert!(qualify(&loss_only).reasons.iter().any(|reason| reason.contains("completion_loss")));
        let mut failed = specialist;
        if let Some(evidence) = entry("x").evidence {
            failed.evidence = Some(CapabilityEvidence {
                outcomes: OutcomeCounts { correct: 0, wrong: 10, ..OutcomeCounts::default() },
                ..evidence
            });
        }
        failed.floor.min_cases = 10;
        let verdict = qualify(&failed);
        assert_eq!(verdict.effective, Designation::ResearchDemo);
        let registry = RouteRegistry { version: 1, routes: vec![failed, entry("nina")] };
        let discovered: Vec<&str> = registry.qualified().iter().map(|route| route.name.as_str()).collect();
        assert_eq!(discovered, ["nina"], "a finished-but-failing specialist must stay excluded from discovery");
    }

    #[test]
    fn evidence_must_be_for_the_pinned_checkpoint_and_provider() {
        let mut other_checkpoint = entry("nina");
        if let Some(evidence) = other_checkpoint.evidence.as_mut() { evidence.model_digest = digest("step-800"); }
        assert!(qualify(&other_checkpoint).reasons.iter().any(|reason| reason.contains("pinned to")));
        // E03 / R10: an assisted reference score cannot qualify the raw route.
        let mut assisted = entry("nina");
        if let Some(evidence) = assisted.evidence.as_mut() { evidence.provider = AnswerProvider::AssistedReference; }
        assert!(qualify(&assisted).reasons.iter().any(|reason| reason.contains("never merged")));
        let mut dev = entry("nina");
        if let Some(evidence) = dev.evidence.as_mut() { evidence.kind = EvidenceKind::DevSelection; }
        assert_eq!(qualify(&dev).effective, Designation::ResearchDemo);
        let mut declared = entry("nina");
        declared.designation = Designation::ResearchDemo;
        let verdict = qualify(&declared);
        assert_eq!(verdict.effective, Designation::ResearchDemo);
        assert!(verdict.consistent(), "declaring research-demo is always consistent");
    }

    #[test]
    fn pin_check_passes_the_matching_backend_and_names_every_mismatch() -> Result<(), Error> {
        let route = entry("nina");
        route.pin.check("nina", &identity())?;
        let mut bad = identity();
        bad.model_digest = digest("other");
        bad.tokenizer_digest = None;
        bad.context_len = Some(512);
        bad.profile.insert("decode".into(), "policy".into());
        let Err(error) = route.pin.check("nina", &bad) else {
            return Err(Error::Format("a mismatched backend must be refused".into()));
        };
        let text = error.to_string();
        for field in ["model_digest", "tokenizer_digest", "context_len", "profile.decode", "refusing to serve"] {
            assert!(text.contains(field), "{field} missing from {text}");
        }
        // Bare hex from another pipeline matches the prefixed pin.
        let mut bare = identity();
        bare.model_digest = digest("model").trim_start_matches("sha256:").to_ascii_uppercase();
        route.pin.check("nina", &bare)?;
        Ok(())
    }

    #[test]
    fn registry_is_version_gated_and_validated() -> Result<(), Error> {
        let registry = RouteRegistry { version: 1, routes: vec![entry("nina"), entry("nina-chat")] };
        let text = serde_json::to_string(&registry)?;
        assert_eq!(RouteRegistry::from_json(&text)?, registry);
        let mut value: Value = serde_json::from_str(&text)?;
        for version in [json!(2), json!(0), Value::Null] {
            value["version"] = version;
            assert!(matches!(RouteRegistry::from_json(&value.to_string()), Err(Error::ContractVersion { .. })));
        }
        let mut duplicate = registry.clone();
        duplicate.routes.push(entry("nina"));
        assert!(RouteRegistry::from_json(&serde_json::to_string(&duplicate)?).is_err());
        let mut tuned_on_evidence = registry.clone();
        tuned_on_evidence.routes[0].abstain = Some(AbstainPolicy { threshold: 0.6, tuned_on: digest("heldout"), target_risk: None });
        assert!(RouteRegistry::from_json(&serde_json::to_string(&tuned_on_evidence)?).is_err());
        let mut dangling = registry;
        dangling.routes[0].fallback = Some("nowhere".into());
        assert!(RouteRegistry::from_json(&serde_json::to_string(&dangling)?).is_err());
        Ok(())
    }

    fn module_store(dir: &Path, rust_digest: &str) -> Result<(), Error> {
        std::fs::create_dir_all(dir)?;
        let manifest = json!({
            "format_version": 1,
            "base_digest": "b".repeat(64),
            "student_config": {"context": 512, "hidden_size": 32},
            "domains": [
                {"module": {"group": "coding", "key": "rust"}, "contract_domain": "coding/rust", "module_digest": rust_digest},
                {"module": {"group": "cybersecurity", "key": "web_security"}, "contract_domain": "cybersecurity/web_security", "module_digest": "3".repeat(64)},
            ],
        });
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest)?)?;
        Ok(())
    }

    #[test]
    fn a_changed_module_store_is_refused_like_any_pin_mismatch() -> Result<(), Error> {
        let dir = std::env::temp_dir().join(format!("omni-route-modules-{}", std::process::id()));
        module_store(&dir, &"2".repeat(64))?;
        let identity = module_store_identity(&dir, "auto")?;
        assert_eq!(identity.context_len, Some(512));
        assert_eq!(identity.profile.get("runtime").map(String::as_str), Some(MODULE_STORE_RUNTIME));
        assert_eq!(identity.profile.get("modules.expert.coding/rust"), Some(&"2".repeat(64)));
        let bytes = std::fs::read(dir.join("manifest.json"))?;
        assert_eq!(identity.model_digest, sha256_digest(&bytes));
        assert!(same_store(&identity, identity.model_digest.trim_start_matches("sha256:")));
        let pin = RoutePin {
            model_digest: identity.model_digest.clone(),
            config_digest: identity.config_digest.clone(),
            tokenizer_digest: None,
            context_len: Some(512),
            profile: BTreeMap::from([
                ("runtime".to_string(), MODULE_STORE_RUNTIME.to_string()),
                ("modules.expert.coding/rust".to_string(), "2".repeat(64)),
            ]),
        };
        pin.check("nina-modules", &identity)?;
        // A retrained rust expert changes the store: refused, and named.
        module_store(&dir, &"9".repeat(64))?;
        let changed = module_store_identity(&dir, "auto")?;
        let found = pin.mismatches(&changed);
        assert!(found.iter().any(|m| m.starts_with("model_digest")), "{found:?}");
        assert!(found.iter().any(|m| m.contains("modules.expert.coding/rust")), "{found:?}");
        assert!(pin.check("nina-modules", &changed).is_err());
        assert!(!same_store(&changed, identity.model_digest.trim_start_matches("sha256:")));
        // A store without a manifest is not an identity.
        std::fs::remove_file(dir.join("manifest.json"))?;
        assert!(module_store_identity(&dir, "auto").is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn confidence_and_abstention_are_reported_not_invented() {
        assert_eq!(confidence_from_report(&json!({"text": ["A"]})), None);
        assert_eq!(confidence_from_report(&json!({"confidence": 0.25})), Some(0.25));
        assert_eq!(confidence_from_report(&json!({"confidence": 1.5})), None);
        let even = confidence_from_report(&json!({"scores": [0.0, 0.0, 0.0, 0.0]})).unwrap_or(0.0);
        assert!((even - 0.25).abs() < 1e-12);
        assert_eq!(confidence_from_report(&json!({"scores": [1.0]})), None);
        let policy = AbstainPolicy { threshold: 0.5, tuned_on: digest("dev"), target_risk: Some(0.1) };
        assert_eq!(decide(None, Some(0.1)), Abstention::Disabled);
        assert_eq!(decide(Some(&policy), None), Abstention::Unavailable);
        assert_eq!(decide(Some(&policy), Some(0.49)), Abstention::Abstained);
        assert_eq!(decide(Some(&policy), Some(0.5)), Abstention::Answered);
    }

    #[test]
    fn attribution_names_route_digest_profile_provider_and_fallback() {
        let mut demo = entry("nina");
        demo.designation = Designation::ResearchDemo;
        let served = Attribution::served(&demo, &identity(), None, None);
        assert_eq!(served.designation, Designation::ResearchDemo);
        assert_eq!(served.provider, AnswerProvider::RawModel);
        assert_eq!(served.model_digest, digest("model"));
        assert_eq!(served.inference_profile.get("backend").map(String::as_str), Some("cpu"));
        assert_eq!(served.abstention, Abstention::Disabled);
        let fell_back = Attribution::served(&entry("nina"), &identity(), None, Some(FallbackTaken { from: "nina".into(), to: "nina-chat".into(), reason: "unsupported".into() }));
        assert_eq!(fell_back.provider, AnswerProvider::Fallback);
    }
}
