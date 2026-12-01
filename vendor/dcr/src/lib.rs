//! DCR — Dynamic Context Runtime.
//!
//! An implementation of the specification in `docs/`: unlimited external state
//! plus a small, planned working set.
//!
//! ```
//! use dcr::Dcr;
//!
//! let mut rt = Dcr::new(800);
//! rt.ingest("The server ip is 10.0.4.12.", None).unwrap();
//! let answer = rt.ask("what is the server ip?", None);
//! println!("{} ({} tokens)", answer.text, answer.tokens);
//! ```
//!
//! The modules map one-to-one onto the wiki:
//!
//! | module | spec page |
//! |---|---|
//! | [`spans`] | L0 immutable raw store (`R_t`) |
//! | [`ladder`] | representation ladder L0–L3 |
//! | [`nodes`] | typed state schema |
//! | [`graph`] | dynamic memory graph (`S_t`, `E_t`) |
//! | [`execute`] | execution layer + memoisation (`C_t`) |
//! | [`indexer`] | state indexer / node extraction |
//! | [`index`] | hybrid retrieval over text *and* state |
//! | [`policy`] | runtime decision policy |
//! | [`budget`] | attention-budget knapsack (`B_attention`) |
//! | [`planner`] | relevance planner (`k + r`) |
//! | [`speculation`] | speculative context (`tau`, prefetch) |
//! | [`hash`] | SHA-256, the one primitive this crate owns |
//! | [`merkle`] | Merkle root and inclusion proofs over the container |
//! | [`telemetry`] | escalation / staleness / prefetch metrics |
//! | [`trust`] | the context gateway: verify → inspect → admit |
//! | [`context_store`] | the `.context` container: objects, checkpoints, chain |
//! | [`scrub`] | bit-rot detection and repair from verified replicas |
//! | [`baselines`] | RAG / summarise-all / recursive context assemblies |
//! | [`paired`] | paired uncertainty for per-case outcomes |
//! | [`grounding`] | graded evidence outcomes under a dev-tuned, frozen floor |
//! | [`privacy`] | PII and secret detection, redaction, coverage audit |
//! | [`ledger`] | per-source retention ledger and verified removal |
//! | [`runtime`] | the facade tying it together |

pub mod ark;
pub mod authorization;
pub mod baselines;
pub mod bench;
pub mod budget;
pub mod context_assembly;
pub mod context_store;
pub mod demo;
pub mod discover;
pub mod durability;
pub mod embed;
pub mod eviction;
pub mod execute;
pub mod fit;
pub mod graph;
pub mod grounding;
pub mod hash;
pub mod identity;
pub mod ids;
pub mod importance;
pub mod index;
pub mod indexer;
pub mod json;
pub mod ladder;
pub mod ledger;
pub mod llm;
pub mod merkle;
pub mod nodes;
pub mod paired;
pub mod planner;
pub mod policy;
pub mod privacy;
pub mod runtime;
pub mod scrub;
pub mod scheduler;
pub mod semantic;
pub mod sessions;
pub mod skills;
pub mod spans;
pub mod speculation;
pub mod summarize;
pub mod telemetry;
pub mod text;
pub mod tokens;
pub mod trust;

pub use authorization::{
    AuditLog, AuthorizationAuditLog, ContextAwareAuthorization, FailClosedAuthorizer,
    FullAuditLog, Pep, PolicyDecisionPoint, PolicyEnforcementPoint, ScopedAuthToken, SessionPolicy,
};
pub use context_assembly::{EscalationAsAppend, StaticHeaderDynamicTrailer, stable_content_ordering};
pub use durability::{
    DurabilityGuarantee, RecoverableSession, RecoverableSessionContract, ResidentKvClaim,
    ResidentKvConformance, RollbackConsistency, RollbackConsistencyGuard, SessionContract,
};
pub use eviction::{
    CrossSessionEvictionPriority, EvictionCandidate, EvictionPolicy, PartialSessionEviction,
    PartialSessionEvictor, ReactivationAwareEviction, ReactivationPredictor,
    RecencyWeightedBaseline, SessionFootprint, recency_weighted_order,
};
pub use scheduler::{
    CancellablePrefetch, CancellableSpeculativeReads, CombinedResidencyScheduler, ExpertPrediction,
    KvStatePrediction, LearnedCostModel, LearnedTieredPlacement, MemoryPrediction, ResidencyScheduler,
    TieredPlacement, UnifiedScheduler,
};
pub use context_store::{ContextError, ContextStore, ObjectKind, ObjectRecord};
pub use execute::ExecutionLayer;
pub use fit::Fit;
pub use graph::{DcrError, ExplainPath, MemoryGraph};
pub use hash::{Digest, Sha256, sha256};
pub use index::HybridIndex;
pub use indexer::{HeuristicExtractor, IndexResult, StateIndexer};
pub use ladder::{Ladder, Level};
pub use llm::{CommandReasoner, HttpReasoner, LocalReasoner, Reasoner};
pub use merkle::{MerkleTree, verify_proof};
pub use nodes::{Edge, EdgeType, Kind, Node, NodeIdx, Status};
pub use planner::{ActiveContext, RelevancePlanner, Weights};
pub use policy::{DecisionPolicy, QueryType};
pub use runtime::{Answer, Dcr};
pub use scrub::{ScrubOptions, ScrubReport, scrub};
pub use sessions::SessionRouter;
pub use skills::{RecordingLoader, SkillLoader, SkillRef};
pub use spans::{RawStore, Span};
pub use speculation::{Predictor, Speculator};
pub use telemetry::Telemetry;
pub use trust::{
    AdmissionPolicy, Admitted, Candidate as TrustCandidate, ContextGateway, KeyId, KeyRole,
    Rejection, Signer, TrustLabel, Verification, Verifier,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
