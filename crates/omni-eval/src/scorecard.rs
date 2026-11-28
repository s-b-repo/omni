//! Per-case accounting for route evaluations.
//!
//! A summary number is only as good as its backtrace. A [`Scorecard`] keeps
//! every sampled case ID with exactly one [`CaseOutcome`] and the
//! [`AnswerProvider`] that produced it, and every derived number — per
//! provider, per domain, macro — is recomputed from those rows whenever a
//! scorecard is built or read. A file whose stored tallies disagree with its
//! own rows is refused.
//!
//! There is deliberately **no merged accuracy**. Raw-model, exact-solver,
//! assisted-reference and fallback results are separate fields; a strong
//! assisted score must never stand in for a weak checkpoint.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use omni_core::{Context, Error, check_version, normalize_digest};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::route::{
    AbstainPolicy, Abstention, AnswerProvider, BackendIdentity, CapabilityEvidence, EvidenceKind, FallbackTaken,
    OutcomeCounts, RouteEntry, decide, read_bounded,
};

/// On-disk version of [`Scorecard`].
pub const SCORECARD_VERSION: u32 = 1;

const SCORECARD_LIMIT: u64 = 64 * 1024 * 1024;

/// The one final outcome of a sampled case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseOutcome {
    Correct,
    Wrong,
    Abstained,
    Error,
    Unsupported,
}

/// Which population a scorecard measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Used to select or tune. Never capability evidence.
    Dev,
    /// Held out from selection and tuning.
    Heldout,
}

/// One sampled case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseRecord {
    pub id: String,
    pub domain: String,
    pub outcome: CaseOutcome,
    pub provider: AnswerProvider,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub fallback: Option<FallbackTaken>,
    #[serde(default)]
    pub detail: Option<String>,
}

/// Counts plus the rates derived from them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tally {
    pub outcomes: OutcomeCounts,
    /// `correct / all cases routed here`.
    pub accuracy: Option<f64>,
    /// `correct / (correct + wrong)`: accuracy on the answers actually given.
    pub selective_accuracy: Option<f64>,
    /// `(correct + wrong) / all cases routed here`.
    pub coverage: Option<f64>,
}

impl Tally {
    fn add(&mut self, outcome: CaseOutcome) {
        let counts = &mut self.outcomes;
        match outcome {
            CaseOutcome::Correct => counts.correct += 1,
            CaseOutcome::Wrong => counts.wrong += 1,
            CaseOutcome::Abstained => counts.abstained += 1,
            CaseOutcome::Error => counts.error += 1,
            CaseOutcome::Unsupported => counts.unsupported += 1,
        }
    }

    fn finish(&mut self) {
        let counts = self.outcomes;
        let total = counts.total();
        let answered = counts.correct + counts.wrong;
        self.accuracy = counts.accuracy();
        self.selective_accuracy = (answered > 0).then(|| counts.correct as f64 / answered as f64);
        self.coverage = (total > 0).then(|| answered as f64 / total as f64);
    }
}

/// One tally per provider, as named fields so no reader can sum them by
/// accident.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderTallies {
    pub raw_model: Tally,
    pub exact_solver: Tally,
    pub assisted_reference: Tally,
    pub fallback: Tally,
}

impl ProviderTallies {
    #[must_use]
    pub fn get(&self, provider: AnswerProvider) -> &Tally {
        match provider {
            AnswerProvider::RawModel => &self.raw_model,
            AnswerProvider::ExactSolver => &self.exact_solver,
            AnswerProvider::AssistedReference => &self.assisted_reference,
            AnswerProvider::Fallback => &self.fallback,
        }
    }

    fn get_mut(&mut self, provider: AnswerProvider) -> &mut Tally {
        match provider {
            AnswerProvider::RawModel => &mut self.raw_model,
            AnswerProvider::ExactSolver => &mut self.exact_solver,
            AnswerProvider::AssistedReference => &mut self.assisted_reference,
            AnswerProvider::Fallback => &mut self.fallback,
        }
    }

    fn finish(&mut self) {
        for provider in AnswerProvider::ALL {
            self.get_mut(provider).finish();
        }
    }
}

/// Unweighted mean of per-domain accuracy, per provider, over the domains
/// that provider answered in. Reported beside the pooled tallies so a large
/// domain cannot hide weak small ones.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MacroAccuracy {
    pub raw_model: Option<f64>,
    pub exact_solver: Option<f64>,
    pub assisted_reference: Option<f64>,
    pub fallback: Option<f64>,
}

impl MacroAccuracy {
    #[must_use]
    pub fn get(&self, provider: AnswerProvider) -> Option<f64> {
        match provider {
            AnswerProvider::RawModel => self.raw_model,
            AnswerProvider::ExactSolver => self.exact_solver,
            AnswerProvider::AssistedReference => self.assisted_reference,
            AnswerProvider::Fallback => self.fallback,
        }
    }
}

fn macro_mean(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let present: Vec<f64> = values.flatten().collect();
    (!present.is_empty()).then(|| present.iter().sum::<f64>() / present.len() as f64)
}

/// What every scorecard records about the run itself.
#[derive(Debug, Clone, PartialEq)]
pub struct RunHeader {
    pub route: String,
    pub split: Split,
    pub metric: String,
    pub dataset_digest: String,
    pub model_digest: String,
    pub inference_profile: BTreeMap<String, String>,
    pub abstain: Option<AbstainPolicy>,
}

/// A reconciled per-case evaluation of one route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scorecard {
    pub version: u32,
    pub route: String,
    pub split: Split,
    pub metric: String,
    pub dataset_digest: String,
    pub model_digest: String,
    pub inference_profile: BTreeMap<String, String>,
    #[serde(default)]
    pub abstain: Option<AbstainPolicy>,
    /// Every sampled ID, in sampling order.
    pub sampled: Vec<String>,
    pub cases: Vec<CaseRecord>,
    pub providers: ProviderTallies,
    pub domains: BTreeMap<String, ProviderTallies>,
    pub macro_accuracy: MacroAccuracy,
}

fn derive(cases: &[CaseRecord]) -> (ProviderTallies, BTreeMap<String, ProviderTallies>, MacroAccuracy) {
    let mut providers = ProviderTallies::default();
    let mut domains: BTreeMap<String, ProviderTallies> = BTreeMap::new();
    for case in cases {
        providers.get_mut(case.provider).add(case.outcome);
        domains.entry(case.domain.clone()).or_default().get_mut(case.provider).add(case.outcome);
    }
    providers.finish();
    for tallies in domains.values_mut() {
        tallies.finish();
    }
    let per = |provider| macro_mean(domains.values().map(|tallies| tallies.get(provider).accuracy));
    let macro_accuracy = MacroAccuracy {
        raw_model: per(AnswerProvider::RawModel),
        exact_solver: per(AnswerProvider::ExactSolver),
        assisted_reference: per(AnswerProvider::AssistedReference),
        fallback: per(AnswerProvider::Fallback),
    };
    (providers, domains, macro_accuracy)
}

impl Scorecard {
    /// Build and reconcile.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] when any sampled ID lacks exactly one case, any case
    /// was not sampled, or a row is malformed.
    pub fn new(header: RunHeader, sampled: Vec<String>, cases: Vec<CaseRecord>) -> Result<Self, Error> {
        let (providers, domains, macro_accuracy) = derive(&cases);
        let card = Self {
            version: SCORECARD_VERSION,
            route: header.route,
            split: header.split,
            metric: header.metric,
            dataset_digest: header.dataset_digest,
            model_digest: header.model_digest,
            inference_profile: header.inference_profile,
            abstain: header.abstain,
            sampled,
            cases,
            providers,
            domains,
            macro_accuracy,
        };
        card.reconcile()?;
        Ok(card)
    }

    /// Check the accounting: every sampled ID has exactly one outcome and a
    /// provider, nothing unsampled was scored, and every stored number equals
    /// the number recomputed from the rows.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] naming the first broken invariant.
    pub fn reconcile(&self) -> Result<(), Error> {
        normalize_digest(&self.dataset_digest).ctx(|| "scorecard dataset_digest".into())?;
        normalize_digest(&self.model_digest).ctx(|| "scorecard model_digest".into())?;
        if self.route.trim().is_empty() || self.metric.trim().is_empty() {
            return Err(Error::Format("a scorecard needs a route and a metric".into()));
        }
        if self.sampled.is_empty() {
            return Err(Error::Format("a scorecard that sampled zero cases reports nothing".into()));
        }
        let mut sampled = BTreeSet::new();
        for id in &self.sampled {
            if id.is_empty() || !sampled.insert(id.as_str()) {
                return Err(Error::Format(format!("sampled id {id:?} is empty or sampled twice")));
            }
        }
        let mut seen = BTreeSet::new();
        for case in &self.cases {
            if !sampled.contains(case.id.as_str()) {
                return Err(Error::Format(format!("case {:?} was scored but never sampled", case.id)));
            }
            if !seen.insert(case.id.as_str()) {
                return Err(Error::Format(format!("case {:?} has more than one outcome", case.id)));
            }
            if case.domain.trim().is_empty() {
                return Err(Error::Format(format!("case {:?} has no domain", case.id)));
            }
            if case.confidence.is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value)) {
                return Err(Error::Format(format!("case {:?} confidence must be finite in [0, 1]", case.id)));
            }
            if case.fallback.is_some() != (case.provider == AnswerProvider::Fallback) {
                return Err(Error::Format(format!(
                    "case {:?}: a fallback answer must name the fallback it took, and only a fallback answer may",
                    case.id
                )));
            }
        }
        if let Some(missing) = self.sampled.iter().find(|id| !seen.contains(id.as_str())) {
            return Err(Error::Format(format!("sampled case {missing:?} has no final outcome")));
        }
        let (providers, domains, macro_accuracy) = derive(&self.cases);
        if providers != self.providers || domains != self.domains || macro_accuracy != self.macro_accuracy {
            return Err(Error::Format("stored tallies disagree with the per-case rows; summaries must be recomputed from cases".into()));
        }
        Ok(())
    }

    /// Parse, version-gate and reconcile.
    ///
    /// # Errors
    ///
    /// [`Error::ContractVersion`] or [`Error::Format`].
    pub fn from_json(text: &str) -> Result<Self, Error> {
        let raw: Value = serde_json::from_str(text).ctx(|| "parsing the scorecard".into())?;
        let version = raw.get("version").and_then(Value::as_u64).unwrap_or(0);
        check_version("Scorecard", u32::try_from(version).unwrap_or(0), SCORECARD_VERSION)?;
        let card: Self = serde_json::from_value(raw).ctx(|| "reading the scorecard".into())?;
        card.reconcile()?;
        Ok(card)
    }

    /// Read a scorecard file, bounded.
    ///
    /// # Errors
    ///
    /// As [`Scorecard::from_json`], plus I/O.
    pub fn load(path: &Path) -> Result<Self, Error> {
        Self::from_json(&read_bounded(path, SCORECARD_LIMIT)?).ctx(|| format!("scorecard {}", path.display()))
    }

    /// The capability evidence this scorecard supports for one provider.
    ///
    /// Cases another provider answered count as `unsupported` for this one,
    /// so sending hard cases elsewhere cannot raise a provider's accuracy.
    /// A dev scorecard yields `dev_selection` evidence, which never qualifies.
    #[must_use]
    pub fn evidence(&self, provider: AnswerProvider) -> CapabilityEvidence {
        let mut outcomes = self.providers.get(provider).outcomes;
        let others = (self.sampled.len() as u64).saturating_sub(outcomes.total());
        outcomes.unsupported += others;
        CapabilityEvidence {
            kind: match self.split {
                Split::Heldout => EvidenceKind::FunctionalHeldout,
                Split::Dev => EvidenceKind::DevSelection,
            },
            metric: self.metric.clone(),
            dataset_digest: self.dataset_digest.clone(),
            model_digest: self.model_digest.clone(),
            provider,
            outcomes,
            scorecard: None,
        }
    }
}

// ── Selective prediction ────────────────────────────────────────────────────

/// One point on a risk–coverage curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RiskPoint {
    pub threshold: f64,
    pub answered: u64,
    pub coverage: f64,
    pub risk: f64,
}

fn scored(card: &Scorecard, provider: AnswerProvider) -> Vec<(f64, bool)> {
    card.cases
        .iter()
        .filter(|case| case.provider == provider)
        .filter_map(|case| match (case.outcome, case.confidence) {
            (CaseOutcome::Correct, Some(confidence)) => Some((confidence, true)),
            (CaseOutcome::Wrong, Some(confidence)) => Some((confidence, false)),
            _ => None,
        })
        .collect()
}

/// The selective risk–coverage curve over answered cases that carry a
/// backend confidence, one point per distinct confidence.
#[must_use]
pub fn risk_coverage(card: &Scorecard, provider: AnswerProvider) -> Vec<RiskPoint> {
    let points = scored(card, provider);
    let mut thresholds: Vec<f64> = points.iter().map(|(confidence, _)| *confidence).collect();
    thresholds.sort_by(f64::total_cmp);
    thresholds.dedup();
    let total = points.len() as f64;
    thresholds
        .into_iter()
        .map(|threshold| {
            let kept: Vec<&(f64, bool)> = points.iter().filter(|(confidence, _)| *confidence >= threshold).collect();
            let wrong = kept.iter().filter(|(_, correct)| !correct).count() as f64;
            let answered = kept.len() as u64;
            RiskPoint { threshold, answered, coverage: answered as f64 / total, risk: wrong / answered as f64 }
        })
        .collect()
}

/// Tune an abstain threshold on a **dev** scorecard: the lowest confidence
/// threshold whose selective risk is at most `max_risk`, i.e. the one with
/// the most coverage. The result is recorded against the dev digest and is
/// then held fixed.
///
/// # Errors
///
/// [`Error::Format`] for a held-out scorecard, no confidences, or no
/// threshold meeting the target.
pub fn tune_threshold(dev: &Scorecard, provider: AnswerProvider, max_risk: f64) -> Result<AbstainPolicy, Error> {
    if dev.split != Split::Dev {
        return Err(Error::Format("abstain thresholds are tuned on a dev scorecard, never on held-out evidence".into()));
    }
    if !max_risk.is_finite() || !(0.0..=1.0).contains(&max_risk) {
        return Err(Error::Format("max risk must be finite in [0, 1]".into()));
    }
    let curve = risk_coverage(dev, provider);
    if curve.is_empty() {
        return Err(Error::Format(format!(
            "no {} answers carry a backend confidence; abstention cannot be tuned for a backend that reports no scores",
            provider.as_str()
        )));
    }
    let point = curve.iter().find(|point| point.risk <= max_risk).ok_or_else(|| {
        Error::Format(format!("no threshold reaches selective risk {max_risk} on dev; the route should not answer at this risk"))
    })?;
    Ok(AbstainPolicy { threshold: point.threshold, tuned_on: dev.dataset_digest.clone(), target_risk: Some(max_risk) })
}

/// Re-score a scorecard under a fixed abstain policy. Answers below the
/// threshold become `abstained`, reported separately from wrong answers and
/// errors. Refused on the set the threshold was tuned on.
///
/// # Errors
///
/// [`Error::Format`] when the policy was tuned on this dataset or the
/// scorecard already carries a policy.
pub fn apply_policy(card: &Scorecard, policy: &AbstainPolicy) -> Result<Scorecard, Error> {
    if normalize_digest(&policy.tuned_on)? == normalize_digest(&card.dataset_digest)? {
        return Err(Error::Format("this threshold was tuned on this dataset; evaluate it on a different, held-out set".into()));
    }
    if card.abstain.is_some() {
        return Err(Error::Format("this scorecard was already produced under an abstain policy".into()));
    }
    let cases = card
        .cases
        .iter()
        .map(|case| {
            let answered = matches!(case.outcome, CaseOutcome::Correct | CaseOutcome::Wrong);
            if answered && decide(Some(policy), case.confidence) == Abstention::Abstained {
                let was = if case.outcome == CaseOutcome::Correct { "correct" } else { "wrong" };
                CaseRecord {
                    outcome: CaseOutcome::Abstained,
                    detail: Some(format!("withheld below threshold {}; the answer was {was}", policy.threshold)),
                    ..case.clone()
                }
            } else {
                case.clone()
            }
        })
        .collect();
    Scorecard::new(
        RunHeader {
            route: card.route.clone(),
            split: card.split,
            metric: card.metric.clone(),
            dataset_digest: card.dataset_digest.clone(),
            model_digest: card.model_digest.clone(),
            inference_profile: card.inference_profile.clone(),
            abstain: Some(policy.clone()),
        },
        card.sampled.clone(),
        cases,
    )
}

// ── Per-domain lexical fallback ─────────────────────────────────────────────

/// One domain's measured choice between the primary selector and the
/// lexical comparator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DomainChoice {
    pub cases: u64,
    pub primary_accuracy: Option<f64>,
    pub lexical_accuracy: Option<f64>,
    pub use_lexical: bool,
}

/// A per-domain fallback plan fixed on dev.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackPlan {
    pub tuned_on: String,
    pub domains: BTreeMap<String, DomainChoice>,
    pub primary_macro: Option<f64>,
    pub lexical_macro: Option<f64>,
    pub planned_macro: Option<f64>,
}

impl FallbackPlan {
    /// Refuse to report this plan's effect on the set it was chosen on.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] when `digest` is the dev digest.
    pub fn check_heldout(&self, digest: &str) -> Result<(), Error> {
        if normalize_digest(digest)? == normalize_digest(&self.tuned_on)? {
            return Err(Error::Format("the fallback plan was chosen on this dataset; measure it on held-out evidence".into()));
        }
        Ok(())
    }
}

/// Choose, per domain, whether the lexical comparator replaces the primary
/// selector, from paired dev scorecards. Aggregate lift cannot hide a weaker
/// domain: each domain is compared on its own cases.
///
/// # Errors
///
/// [`Error::Format`] when either scorecard is not dev or the two are not
/// paired on the same dataset and sampled IDs.
pub fn lexical_fallback_plan(
    primary: (&Scorecard, AnswerProvider),
    lexical: (&Scorecard, AnswerProvider),
) -> Result<FallbackPlan, Error> {
    let ((primary, primary_provider), (lexical, lexical_provider)) = (primary, lexical);
    if primary.split != Split::Dev || lexical.split != Split::Dev {
        return Err(Error::Format("a fallback plan is chosen on dev scorecards".into()));
    }
    let same_set = primary.sampled.iter().collect::<BTreeSet<_>>() == lexical.sampled.iter().collect::<BTreeSet<_>>();
    if normalize_digest(&primary.dataset_digest)? != normalize_digest(&lexical.dataset_digest)? || !same_set {
        return Err(Error::Format("primary and lexical scorecards must be paired on one dataset and the same sampled IDs".into()));
    }
    let names: BTreeSet<&String> = primary.domains.keys().chain(lexical.domains.keys()).collect();
    let mut domains = BTreeMap::new();
    for name in names {
        let primary_tally = primary.domains.get(name).map(|tallies| *tallies.get(primary_provider)).unwrap_or_default();
        let lexical_tally = lexical.domains.get(name).map(|tallies| *tallies.get(lexical_provider)).unwrap_or_default();
        let use_lexical = match (primary_tally.accuracy, lexical_tally.accuracy) {
            (Some(p), Some(l)) => l > p,
            (None, Some(_)) => true,
            _ => false,
        };
        domains.insert(name.clone(), DomainChoice {
            cases: primary_tally.outcomes.total().max(lexical_tally.outcomes.total()),
            primary_accuracy: primary_tally.accuracy,
            lexical_accuracy: lexical_tally.accuracy,
            use_lexical,
        });
    }
    let planned = domains.values().map(|choice| if choice.use_lexical { choice.lexical_accuracy } else { choice.primary_accuracy });
    Ok(FallbackPlan {
        tuned_on: primary.dataset_digest.clone(),
        primary_macro: primary.macro_accuracy.get(primary_provider),
        lexical_macro: lexical.macro_accuracy.get(lexical_provider),
        planned_macro: macro_mean(planned),
        domains,
    })
}

// ── Running a route over a dataset ──────────────────────────────────────────

/// What a backend returned for one prompt.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Answer { text: String, provider: AnswerProvider, confidence: Option<f64>, fallback: Option<FallbackTaken> },
    /// The backend declined the input as outside what it supports.
    Unsupported(String),
}

/// A backend that can identify itself and answer prompts. The native CLI
/// backend and test doubles implement it.
pub trait RouteBackend {
    /// The identity checked against the route pin before any case runs.
    ///
    /// # Errors
    ///
    /// When the backend cannot report its identity.
    fn identity(&mut self) -> Result<BackendIdentity, Error>;

    /// Answer one prompt.
    ///
    /// # Errors
    ///
    /// A failure to answer, recorded as that case's `error` outcome.
    fn answer(&mut self, prompt: &str) -> Result<Reply, Error>;
}

/// One evaluation item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalCase {
    pub id: String,
    #[serde(default = "general")]
    pub domain: String,
    pub prompt: String,
    pub expected: String,
}

fn general() -> String {
    "general".into()
}

/// Exact match after trimming surrounding whitespace.
#[must_use]
pub fn exact_match(case: &EvalCase, answer: &str) -> bool {
    case.expected.trim() == answer.trim()
}

/// Run `cases` through `backend` on `entry`'s route.
///
/// The pin is checked first: an incompatible backend fails the whole run
/// loudly instead of producing a low score. Each case then gets exactly one
/// outcome; a backend error is that case's `error`, never a wrong answer.
/// `progress` sees every record as it is produced (heartbeats, logs).
///
/// # Errors
///
/// Pin mismatch, a threshold tuned on this held-out set, a `progress`
/// failure, or a reconciliation failure.
pub fn evaluate(
    entry: &RouteEntry,
    backend: &mut dyn RouteBackend,
    split: Split,
    dataset_digest: &str,
    cases: &[EvalCase],
    grade: &dyn Fn(&EvalCase, &str) -> bool,
    progress: &mut dyn FnMut(&CaseRecord) -> Result<(), Error>,
) -> Result<Scorecard, Error> {
    let identity = backend.identity().ctx(|| format!("route {}: reading the backend identity", entry.name))?;
    entry.pin.check(&entry.name, &identity)?;
    if let Some(policy) = &entry.abstain {
        if split == Split::Heldout && normalize_digest(&policy.tuned_on)? == normalize_digest(dataset_digest)? {
            return Err(Error::Format(format!("route {}: its abstain threshold was tuned on this held-out set", entry.name)));
        }
    }
    let mut records = Vec::with_capacity(cases.len());
    for case in cases {
        let record = match backend.answer(&case.prompt) {
            Ok(Reply::Answer { text, provider, confidence, fallback }) => {
                let provider = if fallback.is_some() { AnswerProvider::Fallback } else { provider };
                let outcome = if decide(entry.abstain.as_ref(), confidence) == Abstention::Abstained {
                    CaseOutcome::Abstained
                } else if grade(case, &text) {
                    CaseOutcome::Correct
                } else {
                    CaseOutcome::Wrong
                };
                CaseRecord { id: case.id.clone(), domain: case.domain.clone(), outcome, provider, confidence, fallback, detail: None }
            }
            Ok(Reply::Unsupported(reason)) => CaseRecord {
                id: case.id.clone(), domain: case.domain.clone(), outcome: CaseOutcome::Unsupported,
                provider: entry.provider, confidence: None, fallback: None, detail: Some(reason),
            },
            Err(error) => CaseRecord {
                id: case.id.clone(), domain: case.domain.clone(), outcome: CaseOutcome::Error,
                provider: entry.provider, confidence: None, fallback: None,
                detail: Some(error.to_string().chars().take(400).collect()),
            },
        };
        progress(&record)?;
        records.push(record);
    }
    Scorecard::new(
        RunHeader {
            route: entry.name.clone(),
            split,
            metric: entry.floor.metric.clone(),
            dataset_digest: dataset_digest.to_string(),
            model_digest: identity.model_digest,
            inference_profile: identity.profile,
            abstain: entry.abstain.clone(),
        },
        cases.iter().map(|case| case.id.clone()).collect(),
        records,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::route::{Designation, QualityFloor, RoutePin, qualify};
    use omni_core::sha256_digest;

    fn digest(tag: &str) -> String {
        sha256_digest(tag.as_bytes())
    }

    fn header(split: Split, dataset: &str) -> RunHeader {
        RunHeader {
            route: "nina".into(), split, metric: "exact".into(), dataset_digest: digest(dataset),
            model_digest: digest("model"), inference_profile: BTreeMap::new(), abstain: None,
        }
    }

    fn case(id: &str, domain: &str, outcome: CaseOutcome, provider: AnswerProvider) -> CaseRecord {
        let fallback = (provider == AnswerProvider::Fallback).then(|| FallbackTaken { from: "nina".into(), to: "nina-chat".into(), reason: "unsupported".into() });
        CaseRecord { id: id.into(), domain: domain.into(), outcome, provider, confidence: None, fallback, detail: None }
    }

    fn identity() -> BackendIdentity {
        BackendIdentity { model_digest: digest("model"), context_len: Some(64), ..BackendIdentity::default() }
    }

    fn route(min_accuracy: f64) -> RouteEntry {
        RouteEntry {
            name: "nina".into(), provider: AnswerProvider::RawModel, designation: Designation::Qualified,
            pin: RoutePin { model_digest: digest("model"), config_digest: None, tokenizer_digest: None, context_len: Some(64), profile: BTreeMap::new() },
            floor: QualityFloor { metric: "exact".into(), min_accuracy, min_cases: 40 },
            evidence: None, training: None, abstain: None, fallback: None,
        }
    }

    /// A packaged negative-control model: well-formed, correctly pinned, and
    /// always answers "A" — the letter-position artifact.
    struct AlwaysA(BackendIdentity);
    impl RouteBackend for AlwaysA {
        fn identity(&mut self) -> Result<BackendIdentity, Error> { Ok(self.0.clone()) }
        fn answer(&mut self, _prompt: &str) -> Result<Reply, Error> {
            Ok(Reply::Answer { text: "A".into(), provider: AnswerProvider::RawModel, confidence: None, fallback: None })
        }
    }

    /// The positive control: answers from the key.
    struct Oracle(BackendIdentity, BTreeMap<String, String>);
    impl RouteBackend for Oracle {
        fn identity(&mut self) -> Result<BackendIdentity, Error> { Ok(self.0.clone()) }
        fn answer(&mut self, prompt: &str) -> Result<Reply, Error> {
            match self.1.get(prompt) {
                Some(text) => Ok(Reply::Answer { text: text.clone(), provider: AnswerProvider::RawModel, confidence: None, fallback: None }),
                None => Err(Error::Format("no key".into())),
            }
        }
    }

    fn letters(count: usize) -> Vec<EvalCase> {
        (0..count)
            .map(|index| EvalCase {
                id: format!("q{index}"),
                domain: if index % 2 == 0 { "science".into() } else { "general".into() },
                prompt: format!("question {index}"),
                expected: ["A", "B", "C", "D"][index % 4].into(),
            })
            .collect()
    }

    #[test]
    fn negative_control_passes_transport_and_fails_capability() -> Result<(), Error> {
        let cases = letters(40);
        let mut entry = route(0.5);
        let mut beats = 0;
        let card = evaluate(&entry, &mut AlwaysA(identity()), Split::Heldout, &digest("heldout"), &cases, &exact_match, &mut |_| { beats += 1; Ok(()) })?;
        assert_eq!(beats, 40, "every case reported progress");
        assert_eq!(card.providers.raw_model.outcomes.correct, 10);
        assert_eq!(card.providers.raw_model.outcomes.total(), 40);
        entry.evidence = Some(card.evidence(AnswerProvider::RawModel));
        let verdict = qualify(&entry);
        assert_eq!(verdict.effective, Designation::ResearchDemo, "transport passed, capability must not");
        assert!(verdict.reasons.iter().any(|reason| reason.contains("10/40")));
        // Positive control under the same gate.
        let key = cases.iter().map(|case| (case.prompt.clone(), case.expected.clone())).collect();
        let card = evaluate(&entry, &mut Oracle(identity(), key), Split::Heldout, &digest("heldout"), &cases, &exact_match, &mut |_| Ok(()))?;
        entry.evidence = Some(card.evidence(AnswerProvider::RawModel));
        assert_eq!(qualify(&entry).effective, Designation::Qualified);
        Ok(())
    }

    #[test]
    fn a_mismatched_backend_fails_loudly_before_any_case() {
        let mut other = identity();
        other.model_digest = digest("step-800");
        let mut ran = 0;
        let result = evaluate(&route(0.5), &mut AlwaysA(other), Split::Heldout, &digest("heldout"), &letters(4), &exact_match, &mut |_| { ran += 1; Ok(()) });
        assert!(result.is_err_and(|error| error.to_string().contains("pin mismatch")));
        assert_eq!(ran, 0);
    }

    #[test]
    fn errors_and_unsupported_are_not_wrong_answers() -> Result<(), Error> {
        let cases = letters(3);
        let key = BTreeMap::from([("question 0".to_string(), "A".to_string())]);
        struct Mixed(Oracle);
        impl RouteBackend for Mixed {
            fn identity(&mut self) -> Result<BackendIdentity, Error> { self.0.identity() }
            fn answer(&mut self, prompt: &str) -> Result<Reply, Error> {
                if prompt == "question 2" { return Ok(Reply::Unsupported("prompt exceeds the prefix".into())); }
                self.0.answer(prompt)
            }
        }
        let card = evaluate(&route(0.5), &mut Mixed(Oracle(identity(), key)), Split::Dev, &digest("dev"), &cases, &exact_match, &mut |_| Ok(()))?;
        let counts = card.providers.raw_model.outcomes;
        assert_eq!((counts.correct, counts.wrong, counts.error, counts.unsupported), (1, 0, 1, 1));
        assert_eq!(card.evidence(AnswerProvider::RawModel).kind, EvidenceKind::DevSelection);
        Ok(())
    }

    #[test]
    fn every_sampled_id_reconciles_to_exactly_one_outcome() -> Result<(), Error> {
        let sampled: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
        let rows = vec![
            case("a", "math", CaseOutcome::Correct, AnswerProvider::RawModel),
            case("b", "math", CaseOutcome::Abstained, AnswerProvider::RawModel),
            case("c", "code", CaseOutcome::Correct, AnswerProvider::ExactSolver),
        ];
        let card = Scorecard::new(header(Split::Heldout, "set"), sampled.clone(), rows.clone())?;
        let text = serde_json::to_string(&card)?;
        assert_eq!(Scorecard::from_json(&text)?, card);
        let missing = Scorecard::new(header(Split::Heldout, "set"), sampled.clone(), rows[..2].to_vec());
        assert!(missing.is_err_and(|error| error.to_string().contains("\"c\" has no final outcome")));
        let mut twice = rows.clone();
        twice.push(case("a", "math", CaseOutcome::Wrong, AnswerProvider::RawModel));
        assert!(Scorecard::new(header(Split::Heldout, "set"), sampled.clone(), twice).is_err());
        let mut extra = rows.clone();
        extra.push(case("z", "math", CaseOutcome::Wrong, AnswerProvider::RawModel));
        assert!(Scorecard::new(header(Split::Heldout, "set"), sampled.clone(), extra).is_err());
        let mut silent_fallback = rows.clone();
        silent_fallback[0].provider = AnswerProvider::Fallback;
        silent_fallback[0].fallback = None;
        assert!(Scorecard::new(header(Split::Heldout, "set"), sampled.clone(), silent_fallback).is_err());
        // A file whose summary was edited without its rows is refused.
        let mut forged: Value = serde_json::from_str(&text)?;
        forged["providers"]["raw_model"]["outcomes"]["correct"] = 2.into();
        assert!(Scorecard::from_json(&forged.to_string()).is_err());
        forged["version"] = 2.into();
        assert!(matches!(Scorecard::from_json(&forged.to_string()), Err(Error::ContractVersion { .. })));
        Ok(())
    }

    #[test]
    fn assisted_and_raw_results_stay_separate_fields() -> Result<(), Error> {
        // E03: the assisted reference answering 9/10 cannot lift the raw
        // checkpoint's 1/10, and no field merges them.
        let mut rows = Vec::new();
        let mut sampled = Vec::new();
        for index in 0..10 {
            sampled.push(format!("raw{index}"));
            rows.push(case(&format!("raw{index}"), "chat", if index == 0 { CaseOutcome::Correct } else { CaseOutcome::Wrong }, AnswerProvider::RawModel));
            sampled.push(format!("ref{index}"));
            rows.push(case(&format!("ref{index}"), "chat", if index == 0 { CaseOutcome::Wrong } else { CaseOutcome::Correct }, AnswerProvider::AssistedReference));
        }
        let card = Scorecard::new(header(Split::Heldout, "chat"), sampled, rows)?;
        assert_eq!(card.providers.raw_model.accuracy, Some(0.1));
        assert_eq!(card.providers.assisted_reference.accuracy, Some(0.9));
        let value = serde_json::to_value(&card)?;
        for merged in ["accuracy", "score", "total_correct"] {
            assert!(value.get(merged).is_none(), "no top-level merged {merged}");
        }
        // The raw evidence counts the reference's cases as unsupported for
        // the raw model rather than dropping them from the denominator.
        let raw = card.evidence(AnswerProvider::RawModel);
        assert_eq!((raw.outcomes.correct, raw.outcomes.total()), (1, 20));
        Ok(())
    }

    #[test]
    fn threshold_is_tuned_on_dev_then_held_fixed() -> Result<(), Error> {
        let confidences = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.55, 0.5, 0.4, 0.3];
        let correct = [true, true, true, true, true, false, true, false, false, false];
        let rows: Vec<CaseRecord> = confidences.iter().zip(correct).enumerate().map(|(index, (confidence, ok))| CaseRecord {
            confidence: Some(*confidence),
            ..case(&format!("d{index}"), "science", if ok { CaseOutcome::Correct } else { CaseOutcome::Wrong }, AnswerProvider::RawModel)
        }).collect();
        let sampled: Vec<String> = rows.iter().map(|row| row.id.clone()).collect();
        let dev = Scorecard::new(header(Split::Dev, "dev"), sampled.clone(), rows.clone())?;
        let policy = tune_threshold(&dev, AnswerProvider::RawModel, 0.0)?;
        assert_eq!(policy.threshold, 0.7);
        assert_eq!(policy.tuned_on, digest("dev"));
        let curve = risk_coverage(&dev, AnswerProvider::RawModel);
        assert_eq!(curve.first().map(|point| point.coverage), Some(1.0));
        assert!(curve.iter().all(|point| point.risk.is_finite()));
        // Held fixed on a different set; abstentions are separate from wrong.
        let heldout = Scorecard::new(header(Split::Heldout, "heldout"), sampled, rows)?;
        let selective = apply_policy(&heldout, &policy)?;
        let counts = selective.providers.raw_model.outcomes;
        assert_eq!((counts.correct, counts.wrong, counts.abstained), (5, 0, 5));
        assert_eq!(selective.providers.raw_model.coverage, Some(0.5));
        assert!(apply_policy(&dev, &policy).is_err(), "never applied to the set it was tuned on");
        assert!(tune_threshold(&heldout, AnswerProvider::RawModel, 0.1).is_err(), "never tuned on held-out evidence");
        let blind = Scorecard::new(header(Split::Dev, "dev"), vec!["x".into()], vec![case("x", "science", CaseOutcome::Correct, AnswerProvider::RawModel)])?;
        assert!(tune_threshold(&blind, AnswerProvider::RawModel, 0.1).is_err_and(|error| error.to_string().contains("reports no scores")));
        Ok(())
    }

    fn domain_card(counts: &[(&str, usize, usize)], provider: AnswerProvider) -> Result<Scorecard, Error> {
        let mut rows = Vec::new();
        for (domain, total, correct) in counts {
            for index in 0..*total {
                rows.push(case(&format!("{domain}-{index}"), domain, if index < *correct { CaseOutcome::Correct } else { CaseOutcome::Wrong }, provider));
            }
        }
        let sampled = rows.iter().map(|row| row.id.clone()).collect();
        Scorecard::new(header(Split::Dev, "cards"), sampled, rows)
    }

    #[test]
    fn per_domain_reporting_keeps_a_measured_lexical_fallback() -> Result<(), Error> {
        // E01: NCM 457/526 beats lexical 433/526 overall while losing coding,
        // general, science and defensive security.
        let ncm = domain_card(&[("coding", 30, 24), ("general", 3, 2), ("science", 130, 104), ("defensive", 90, 75), ("mathematics", 150, 140), ("technology", 123, 112)], AnswerProvider::RawModel)?;
        let lexical = domain_card(&[("coding", 30, 25), ("general", 3, 3), ("science", 130, 112), ("defensive", 90, 81), ("mathematics", 150, 110), ("technology", 123, 102)], AnswerProvider::ExactSolver)?;
        assert_eq!(ncm.providers.raw_model.outcomes.correct, 457);
        assert_eq!(lexical.providers.exact_solver.outcomes.correct, 433);
        let plan = lexical_fallback_plan((&ncm, AnswerProvider::RawModel), (&lexical, AnswerProvider::ExactSolver))?;
        let chosen: Vec<&str> = plan.domains.iter().filter(|(_, choice)| choice.use_lexical).map(|(name, _)| name.as_str()).collect();
        assert_eq!(chosen, ["coding", "defensive", "general", "science"]);
        assert!(plan.planned_macro > plan.primary_macro && plan.planned_macro > plan.lexical_macro);
        assert!(plan.check_heldout(&digest("cards")).is_err());
        plan.check_heldout(&digest("other"))?;
        Ok(())
    }
}
