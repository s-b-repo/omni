//! Source ledger and verified removal.
//!
//! The store is append-only on purpose: corrections supersede, nothing is
//! overwritten, and the transcript stays an audit log. That is the wrong
//! property for material that must be *removed* — a source whose retention ran
//! out, or a session someone asked to have deleted. This module adds the two
//! things that make removal auditable:
//!
//! * **A ledger** (`<store>.ledger.json`, next to the store) with one record per
//!   stored source: where it came from, what it may be used for, how long it
//!   may be kept, who approved it, whether it was redacted and under which
//!   detector version, and a digest of exactly what was stored. The ledger is
//!   opt-in: it is written only when an ingest asks for it or one already
//!   exists, so default `ingest` is unchanged.
//! * **Removal with verification.** Removing a source rebuilds the runtime from
//!   the *remaining* L0 sources, so every derived structure — graph nodes,
//!   supersession and contradiction edges, the lexical and vector indexes, the
//!   evidence map, cached summaries — is recomputed without it rather than
//!   patched. Skills and committed facts whose provenance survives are carried
//!   over; anything citing a removed span is dropped. The learned semantic
//!   index is a derived sidecar and is deleted (rebuild it with
//!   `semantic-index`). The result is then reloaded *from disk* and checked:
//!   no removed document or span id, no node citing a removed span, no node
//!   value only the removed material contained, no evidence-map entry, nothing
//!   the retrieval index returns that holds removed text, and none of those ids
//!   or sentences anywhere in the persisted bytes.
//!
//! A `.context` container is append-only and hash-chained; deleting objects
//! from it would break every checkpoint after them. Removal therefore writes
//! the remaining state to a **new** container (`--out`), verifies that, and
//! leaves destroying the old container to the operator — the report says so.
//! The ledger keeps the removal record (ids, origin, digest, time, verdict) and
//! not the content.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use crate::embed::embed;
use crate::graph::DcrError;
use crate::index::Namespace;
use crate::json::{Json, parse};
use crate::nodes::Kind;
use crate::runtime::{Dcr, node_from_json, node_to_json};
use crate::text::sentence_ranges;

pub const LEDGER_VERSION: u64 = 1;

/// Seconds since the Unix epoch (0 if the clock is before it).
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordStatus {
    Active,
    Removed,
}

impl RecordStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            RecordStatus::Active => "active",
            RecordStatus::Removed => "removed",
        }
    }
}

/// Provenance, permitted use, retention and redaction for one stored source.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerRecord {
    /// The document id in the store.
    pub source_id: String,
    /// Where the material came from (path or URI as given at ingest).
    pub origin: String,
    /// Optional session or conversation the material belongs to.
    pub session: Option<String>,
    pub allowed_use: String,
    pub retention_days: Option<u64>,
    pub expires_at: Option<u64>,
    pub approved_by: Option<String>,
    pub recorded_at: u64,
    pub redaction_applied: bool,
    pub redaction_policy: Option<String>,
    pub redaction_counts: BTreeMap<String, usize>,
    /// SHA-256 of the text as stored (after redaction).
    pub content_sha256: String,
    pub status: RecordStatus,
    pub removed_at: Option<u64>,
    pub removal_verified: Option<bool>,
}

impl LedgerRecord {
    pub fn expired(&self, now: u64) -> bool {
        self.status == RecordStatus::Active && self.expires_at.is_some_and(|t| t <= now)
    }

    fn to_json(&self) -> Json {
        let opt_str = |v: &Option<String>| v.clone().map_or(Json::Null, Json::Str);
        let opt_num = |v: Option<u64>| v.map_or(Json::Null, |n| Json::num(n as f64));
        Json::obj(vec![
            ("source_id", Json::str(&self.source_id)),
            ("origin", Json::str(&self.origin)),
            ("session", opt_str(&self.session)),
            ("allowed_use", Json::str(&self.allowed_use)),
            ("retention_days", opt_num(self.retention_days)),
            ("expires_at", opt_num(self.expires_at)),
            ("approved_by", opt_str(&self.approved_by)),
            ("recorded_at", Json::num(self.recorded_at as f64)),
            (
                "redaction",
                Json::obj(vec![
                    ("applied", Json::Bool(self.redaction_applied)),
                    ("policy", opt_str(&self.redaction_policy)),
                    (
                        "counts",
                        Json::Obj(
                            self.redaction_counts
                                .iter()
                                .map(|(k, v)| (k.clone(), Json::num(*v as f64)))
                                .collect(),
                        ),
                    ),
                ]),
            ),
            ("content_sha256", Json::str(&self.content_sha256)),
            ("status", Json::str(self.status.as_str())),
            ("removed_at", opt_num(self.removed_at)),
            (
                "removal_verified",
                self.removal_verified.map_or(Json::Null, Json::Bool),
            ),
        ])
    }

    fn from_json(data: &Json) -> Result<LedgerRecord, String> {
        let s = |k: &str| data.get(k).and_then(Json::as_str).map(str::to_string);
        let n = |k: &str| data.get(k).and_then(Json::as_u64);
        let redaction = data.get("redaction");
        Ok(LedgerRecord {
            source_id: s("source_id").ok_or("ledger record without source_id")?,
            origin: s("origin").unwrap_or_default(),
            session: s("session"),
            allowed_use: s("allowed_use").unwrap_or_default(),
            retention_days: n("retention_days"),
            expires_at: n("expires_at"),
            approved_by: s("approved_by"),
            recorded_at: n("recorded_at").unwrap_or(0),
            redaction_applied: redaction
                .and_then(|r| r.get("applied"))
                .and_then(Json::as_bool)
                .unwrap_or(false),
            redaction_policy: redaction
                .and_then(|r| r.get("policy"))
                .and_then(Json::as_str)
                .map(str::to_string),
            redaction_counts: match redaction.and_then(|r| r.get("counts")) {
                Some(Json::Obj(pairs)) => pairs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_usize().unwrap_or(0)))
                    .collect(),
                _ => BTreeMap::new(),
            },
            content_sha256: s("content_sha256").unwrap_or_default(),
            status: match s("status").as_deref() {
                Some("removed") => RecordStatus::Removed,
                _ => RecordStatus::Active,
            },
            removed_at: n("removed_at"),
            removal_verified: data.get("removal_verified").and_then(Json::as_bool),
        })
    }
}

/// Every ledger record for one store.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ledger {
    pub records: Vec<LedgerRecord>,
}

impl Ledger {
    /// `<store>.ledger.json`, next to the store (like the semantic sidecar).
    pub fn path_for(store: &Path) -> PathBuf {
        let mut name = store
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_else(|| "store".into());
        name.push(".ledger.json");
        store.with_file_name(name)
    }

    /// A missing ledger is an empty one.
    pub fn load(path: &Path) -> Result<Ledger, String> {
        if !path.exists() {
            return Ok(Ledger::default());
        }
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let data = parse(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let records = data
            .get("records")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(LedgerRecord::from_json)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Ledger { records })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let data = Json::obj(vec![
            ("version", Json::num(LEDGER_VERSION as f64)),
            (
                "records",
                Json::Arr(self.records.iter().map(LedgerRecord::to_json).collect()),
            ),
        ]);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, data.to_json_string() + "\n")
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("replace {}: {e}", path.display()))
    }

    /// Add a record, replacing an active record for the same source.
    pub fn record(&mut self, record: LedgerRecord) {
        self.records
            .retain(|r| !(r.source_id == record.source_id && r.status == RecordStatus::Active));
        self.records.push(record);
    }

    pub fn active(&self, source_id: &str) -> Option<&LedgerRecord> {
        self.records
            .iter()
            .rev()
            .find(|r| r.source_id == source_id && r.status == RecordStatus::Active)
    }

    /// Active records whose retention has run out.
    pub fn expired(&self, now: u64) -> Vec<&LedgerRecord> {
        self.records.iter().filter(|r| r.expired(now)).collect()
    }

    /// Stored documents that have no active record.
    pub fn unrecorded(&self, runtime: &Dcr) -> Vec<String> {
        runtime
            .raw
            .documents()
            .iter()
            .filter(|d| self.active(&d.id).is_none())
            .map(|d| d.id.clone())
            .collect()
    }

    /// Mark the sources removed, with the verification verdict.
    pub fn mark_removed(&mut self, ids: &[String], at: u64, verified: bool) {
        for record in &mut self.records {
            if record.status == RecordStatus::Active && ids.contains(&record.source_id) {
                record.status = RecordStatus::Removed;
                record.removed_at = Some(at);
                record.removal_verified = Some(verified);
            }
        }
    }
}

impl std::fmt::Display for Ledger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for r in &self.records {
            let redaction = if r.redaction_applied {
                let counts: Vec<String> =
                    r.redaction_counts.iter().map(|(k, v)| format!("{k}×{v}")).collect();
                format!(
                    "redacted ({}){}",
                    r.redaction_policy.as_deref().unwrap_or("?"),
                    if counts.is_empty() {
                        String::new()
                    } else {
                        format!(": {}", counts.join(", "))
                    }
                )
            } else {
                "not redacted".to_string()
            };
            writeln!(
                f,
                "{} [{}] origin={} use={} retention={} approved_by={} session={} {} sha256={}{}",
                r.source_id,
                r.status.as_str(),
                r.origin,
                r.allowed_use,
                r.retention_days
                    .map_or("indefinite".to_string(), |d| format!("{d}d")),
                r.approved_by.as_deref().unwrap_or("-"),
                r.session.as_deref().unwrap_or("-"),
                redaction,
                r.content_sha256.chars().take(12).collect::<String>(),
                match (r.removed_at, r.removal_verified) {
                    (Some(at), Some(v)) => format!(" removed_at={at} verified={v}"),
                    _ => String::new(),
                }
            )?;
        }
        Ok(())
    }
}

/// Document ids matching any of the selectors: an explicit source (document
/// id or origin path), a session recorded in the ledger, or retention expiry.
pub fn select_sources(
    runtime: &Dcr,
    ledger: &Ledger,
    sources: &[String],
    session: Option<&str>,
    expired_at: Option<u64>,
) -> Vec<String> {
    let mut chosen: Vec<String> = Vec::new();
    for doc in runtime.raw.documents() {
        let explicit = sources
            .iter()
            .any(|s| *s == doc.id || doc.source.as_deref() == Some(s.as_str()));
        let record = ledger.active(&doc.id);
        let by_session = session.is_some_and(|s| record.is_some_and(|r| r.session.as_deref() == Some(s)));
        let by_expiry = expired_at.is_some_and(|now| record.is_some_and(|r| r.expired(now)));
        if (explicit || by_session || by_expiry) && !chosen.contains(&doc.id) {
            chosen.push(doc.id.clone());
        }
    }
    chosen
}

/// What a removal changed.
#[derive(Debug, Clone, Default)]
pub struct RebuildStats {
    pub removed_docs: Vec<String>,
    pub removed_spans: usize,
    pub kept_docs: usize,
    /// Skills and committed nodes carried into the rebuilt runtime.
    pub carried_nodes: usize,
    /// Nodes the rebuild did not reproduce and could not carry, because they
    /// cited removed material: what the removed sources contributed to the
    /// graph, plus any commitment grounded in them.
    pub dropped_nodes: Vec<String>,
}

/// Rebuild `runtime` from every L0 source except `remove`.
pub fn rebuild_without(runtime: &Dcr, remove: &[String]) -> Result<(Dcr, RebuildStats), DcrError> {
    let remove: HashSet<&str> = remove.iter().map(String::as_str).collect();
    let mut rebuilt = Dcr::new(runtime.budget);
    let mut stats = RebuildStats::default();
    for doc in runtime.raw.documents() {
        if remove.contains(doc.id.as_str()) {
            stats.removed_docs.push(doc.id.clone());
            stats.removed_spans += runtime.raw.spans_for(&doc.id).len();
            continue;
        }
        rebuilt.ingest_with_source(&doc.text, Some(&doc.id), doc.source.clone())?;
        stats.kept_docs += 1;
    }
    // Nodes that ingest did not reproduce: skills, committed facts, computed
    // values. Carry each one whose provenance survives in full; drop the rest.
    for node in runtime.graph.nodes() {
        if rebuilt.graph.idx_of(&node.id).is_some() || node.kind == Kind::Evidence {
            continue;
        }
        if node.kind == Kind::Skill {
            let adapter = node.meta.source.clone().unwrap_or_default();
            let name = node.key.clone().unwrap_or_else(|| node.id.clone());
            rebuilt.add_skill(&name, &node.value, &adapter)?;
            stats.carried_nodes += 1;
            continue;
        }
        let spans_ok = node.source_spans.iter().all(|s| rebuilt.raw.has_span(s));
        let deps_ok = node
            .dependencies
            .iter()
            .all(|d| rebuilt.graph.idx_of(d).is_some());
        let grounded = !node.source_spans.is_empty() || !node.dependencies.is_empty();
        if spans_ok && deps_ok && grounded {
            let mut data = node_to_json(node);
            if let Json::Obj(pairs) = &mut data {
                // Cached summaries are derived; recompute rather than carry.
                for (key, value) in pairs.iter_mut() {
                    if key == "l1" || key == "l3" {
                        *value = Json::Null;
                    }
                }
            }
            let idx = rebuilt.graph.insert_restored(node_from_json(&data));
            rebuilt.reindex(idx);
            stats.carried_nodes += 1;
        } else {
            stats.dropped_nodes.push(node.id.clone());
        }
    }
    // Edges touching carried nodes, where both ends still exist.
    for idx in 0..runtime.graph.len() {
        for edge in runtime.graph.out_edges(idx) {
            let (src, dst) = (&runtime.graph.node(edge.src).id, &runtime.graph.node(edge.dst).id);
            let (Some(a), Some(b)) = (rebuilt.graph.idx_of(src), rebuilt.graph.idx_of(dst)) else {
                continue;
            };
            let exists = rebuilt
                .graph
                .out_edges(a)
                .iter()
                .any(|e| e.dst == b && e.kind == edge.kind);
            if !exists {
                rebuilt.graph.restore_edge(src, dst, edge.kind);
            }
        }
    }
    Ok((rebuilt, stats))
}

/// What must be gone after a removal.
#[derive(Debug, Clone, Default)]
pub struct Fingerprints {
    pub doc_ids: Vec<String>,
    pub span_ids: Vec<String>,
    /// Sentences of the removed sources that no kept source contains.
    pub sentences: Vec<String>,
    /// The kept sources' text, to tell removed-only content from shared content.
    kept_text: String,
}

/// Collect the ids and the removed-only sentences of `remove`.
pub fn fingerprints(runtime: &Dcr, remove: &[String]) -> Fingerprints {
    let kept_text = runtime
        .raw
        .documents()
        .iter()
        .filter(|d| !remove.contains(&d.id))
        .map(|d| d.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let mut fp = Fingerprints {
        kept_text,
        ..Default::default()
    };
    for doc in runtime.raw.documents().iter().filter(|d| remove.contains(&d.id)) {
        fp.doc_ids.push(doc.id.clone());
        fp.span_ids
            .extend(runtime.raw.spans_for(&doc.id).iter().map(|s| s.id.clone()));
        for (start, end) in sentence_ranges(&doc.text) {
            let sentence = doc.text[start..end].trim();
            if sentence.len() >= 16 && !fp.kept_text.contains(sentence) && !fp.sentences.iter().any(|s| s == sentence) {
                fp.sentences.push(sentence.to_string());
            }
        }
    }
    fp
}

/// One verification check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

fn check(name: &'static str, violations: Vec<String>, what: &str) -> Check {
    Check {
        name,
        ok: violations.is_empty(),
        detail: if violations.is_empty() {
            format!("no {what}")
        } else {
            format!(
                "{} {what}: {}",
                violations.len(),
                violations.iter().take(5).cloned().collect::<Vec<_>>().join(", ")
            )
        },
    }
}

/// Check a (reloaded) runtime for anything of the removed sources.
pub fn verify_memory(runtime: &Dcr, fp: &Fingerprints) -> Vec<Check> {
    let docs: Vec<String> = runtime
        .raw
        .documents()
        .iter()
        .filter(|d| fp.doc_ids.contains(&d.id))
        .map(|d| d.id.clone())
        .collect();
    let spans: Vec<String> = fp
        .span_ids
        .iter()
        .filter(|s| runtime.raw.has_span(s))
        .cloned()
        .collect();
    let mut citing = Vec::new();
    let mut derived = Vec::new();
    for node in runtime.graph.nodes() {
        if node.source_spans.iter().any(|s| fp.span_ids.contains(s)) {
            citing.push(node.id.clone());
        }
        let value = node.value.trim();
        if value.len() >= 12
            && !fp.kept_text.contains(value)
            && fp.sentences.iter().any(|s| s.contains(value))
        {
            derived.push(node.id.clone());
        }
    }
    let evidence: Vec<String> = runtime
        .indexer
        .evidence_by_span
        .keys()
        .filter(|s| fp.span_ids.contains(s))
        .cloned()
        .collect();
    let mut retrievable = Vec::new();
    for sentence in &fp.sentences {
        for (idx, _) in runtime
            .index
            .search(Namespace::Span, sentence, &embed(sentence), 8)
        {
            if idx < runtime.raw.len() {
                let span = runtime.raw.span(idx);
                if runtime.raw.text_of(&span.id).contains(sentence.as_str()) {
                    retrievable.push(span.id.clone());
                }
            }
        }
    }
    let stats = runtime.index.stats();
    vec![
        check("raw store: documents", docs, "removed documents present"),
        check("raw store: spans", spans, "removed spans present"),
        check("graph: provenance", citing, "nodes citing removed spans"),
        check("graph: derived values", derived, "node values only the removed material contained"),
        check("evidence map", evidence, "evidence entries for removed spans"),
        check("retrieval index", retrievable, "removed sentences retrievable"),
        Check {
            name: "retrieval index: size",
            ok: stats.spans_indexed <= runtime.raw.len(),
            detail: format!("{} spans indexed for {} stored", stats.spans_indexed, runtime.raw.len()),
        },
    ]
}

/// Every regular file under `path` (or `path` itself).
pub fn files_under(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    let mut out = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Search persisted bytes for removed ids and sentences, raw or JSON-escaped.
pub fn verify_bytes(files: &[PathBuf], fp: &Fingerprints) -> Check {
    let escaped = |s: &str| {
        let quoted = Json::str(s).to_json_string();
        quoted[1..quoted.len() - 1].to_string()
    };
    let mut needles: Vec<String> = Vec::new();
    needles.extend(fp.span_ids.iter().cloned());
    needles.extend(fp.doc_ids.iter().map(|d| format!("\"{}\"", escaped(d))));
    for s in &fp.sentences {
        needles.push(s.clone());
        needles.push(escaped(s));
    }
    let mut violations = Vec::new();
    for file in files {
        let Ok(bytes) = std::fs::read(file) else {
            violations.push(format!("unreadable {}", file.display()));
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        if needles.iter().any(|n| text.contains(n.as_str())) {
            violations.push(file.display().to_string());
        }
    }
    Check {
        name: "persisted bytes",
        ok: violations.is_empty(),
        detail: if violations.is_empty() {
            format!("{} files scanned, no removed ids or sentences", files.len())
        } else {
            format!("removed material found in: {}", violations.join(", "))
        },
    }
}

/// The learned semantic index sidecar of a store (derived state).
pub fn semantic_sidecar(store: &Path) -> PathBuf {
    let mut name = store
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| "store".into());
    name.push(".semantic.npz");
    store.with_file_name(name)
}

/// The full removal report.
#[derive(Debug, Clone, Default)]
pub struct RemovalReport {
    pub stats: RebuildStats,
    pub checks: Vec<Check>,
    pub sentences_checked: usize,
}

impl RemovalReport {
    pub fn verified(&self) -> bool {
        !self.checks.is_empty() && self.checks.iter().all(|c| c.ok)
    }
}

impl std::fmt::Display for RemovalReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "removed {} source(s), {} spans · kept {} · carried {} non-ingest node(s) · dropped {} node(s) citing removed material",
            self.stats.removed_docs.len(),
            self.stats.removed_spans,
            self.stats.kept_docs,
            self.stats.carried_nodes,
            self.stats.dropped_nodes.len()
        )?;
        for id in &self.stats.removed_docs {
            writeln!(f, "  removed: {id}")?;
        }
        for id in &self.stats.dropped_nodes {
            writeln!(f, "  dropped node: {id}")?;
        }
        writeln!(
            f,
            "verification ({} removed-only sentences used as fingerprints):",
            self.sentences_checked
        )?;
        for c in &self.checks {
            writeln!(f, "  [{}] {:<26} {}", if c.ok { "ok" } else { "FAIL" }, c.name, c.detail)?;
        }
        write!(
            f,
            "{}",
            if self.verified() {
                "removal verified"
            } else {
                "REMOVAL NOT VERIFIED"
            }
        )
    }
}

/// Remove `ids` from the JSON store at `store`, or — for a container — write
/// the remaining state to the new container `out`. Persists, deletes derived
/// sidecars, reloads from disk and verifies.
pub fn remove_and_verify(
    runtime: &Dcr,
    ids: &[String],
    store: &Path,
    container_out: Option<&Path>,
) -> Result<RemovalReport, String> {
    let fp = fingerprints(runtime, ids);
    let (rebuilt, stats) = rebuild_without(runtime, ids).map_err(|e| e.to_string())?;
    let (written, reloaded) = match container_out {
        Some(out) => {
            if out.exists() {
                return Err(format!(
                    "{} already exists; removal writes a new container",
                    out.display()
                ));
            }
            rebuilt.save_context(out, None).map_err(|e| e.to_string())?;
            let reloaded = Dcr::open_context(out, runtime.budget).map_err(|e| e.to_string())?;
            (out.to_path_buf(), reloaded)
        }
        None => {
            rebuilt.save(store).map_err(|e| e.to_string())?;
            let reloaded = Dcr::load(store, runtime.budget).map_err(|e| e.to_string())?;
            (store.to_path_buf(), reloaded)
        }
    };
    let mut sidecars = vec![semantic_sidecar(store)];
    if container_out.is_some() {
        sidecars.push(semantic_sidecar(&written));
    }
    for sidecar in &sidecars {
        if sidecar.exists() {
            std::fs::remove_file(sidecar)
                .map_err(|e| format!("remove derived index {}: {e}", sidecar.display()))?;
        }
    }
    let mut checks = verify_memory(&reloaded, &fp);
    checks.push(verify_bytes(&files_under(&written), &fp));
    let leftover: Vec<String> = sidecars
        .iter()
        .filter(|p| p.exists())
        .map(|p| p.display().to_string())
        .collect();
    checks.push(check("semantic index", leftover, "derived index sidecars left"));
    Ok(RemovalReport {
        stats,
        checks,
        sentences_checked: fp.sentences.len(),
    })
}
