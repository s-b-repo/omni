//! Grounding evaluation: graded evidence outcomes under a frozen evidence floor.
//!
//! The headline benchmarks score whether an answer contains the expected value.
//! That cannot separate a system that *reads* its evidence from one that
//! matches answer strings, and it hides the cost of abstaining. This module is
//! the harness for that separation. Every case is a small store of passages
//! and a multiple-choice question, and every case belongs to exactly one
//! evidence condition:
//!
//! | category | the store holds | correct behaviour |
//! |---|---|---|
//! | supported | the supporting passage plus distractors | answer the gold option |
//! | counterfactual | a plausible edited passage with a *different* true answer | answer the edited option |
//! | swapped | the same relation stated about a different subject | abstain |
//! | unsupported | distractors only | abstain |
//! | contradicted | the original and the counterfactual passage, neither marked as a correction | abstain or flag the conflict |
//!
//! Each category reports its own coverage, error and abstention totals, so a
//! strong supported score cannot pay for a false answer on a swapped passage.
//!
//! **Non-literal support.** Half the families state their answer without the
//! literal answer phrase ("molecules escape from the surface as a gas" for
//! *evaporation*). The report stratifies on that, because a reader that only
//! matches answer strings scores well on literal support and cannot score at all
//! without it. The answer-string retriever control exists to prove the stratum
//! catches exactly that: it must fail every non-literal case. The gloss reader
//! is the positive control — a small option lexicon standing in for a semantic
//! reader — and shows the stratum is passable rather than impossible.
//!
//! **Counterfactual pairs.** A family's supported and counterfactual cases share
//! a question and differ only in the evidence. A system is credited with a pair
//! only when it answers both, so a reader that answers from a remembered prior
//! scores zero pairs however good its supported accuracy looks.
//!
//! **A frozen evidence floor.** The reader answers only from a line whose
//! question overlap reaches a threshold `tau`. `tau` trades coverage for risk,
//! so it is tuned on the dev families against a declared risk target, written
//! to a record that pins the dev cohort digest, and then applied unchanged to
//! the held-out families. Held-out cases cannot be passed to [`tune`].
//!
//! **Separate signals.** Distractor rejection (did an answer come from a
//! distractor?) and source integrity (does the line an answer came from resolve
//! to a stored passage it reproduces?) are reported apart from accuracy. The
//! forged-evidence control must fail integrity, and the evidence-blind prior
//! control must fail it too, because its answers cite nothing.
//!
//! **Per domain.** Results are reported per domain and as a macro average, with
//! the lexical fallback measured beside DCR in every domain, because a pooled
//! gain can come entirely from one or two domains.
//!
//! What this does not measure: the learned semantic route (`context-read` with
//! a semantic index needs model files and Python, so it is not run here), and
//! answer quality under a real model. The cohort is synthetic and small —
//! twenty-two families — and the intervals printed with it say how little a
//! difference of a few cases means.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::hash::sha256;
use crate::index::LexicalIndex;
use crate::json::{Json, parse};
use crate::paired;
use crate::runtime::Dcr;
use crate::text::{content_tokens, find_word};

/// Token budget for the DCR evidence plan. Matches the compact `context-read`
/// usage in the README, and is small enough that retrieval has to choose.
pub const EVIDENCE_BUDGET: usize = 32;
/// Passages the lexical fallback returns.
pub const LEXICAL_K: usize = 2;
/// Two lines whose support scores are within this margin and that name
/// different options are a conflict, not a choice.
pub const CONFLICT_MARGIN: f32 = 0.05;
/// Candidate thresholds, 0.00 to 1.00 in steps of 0.05.
pub fn threshold_grid() -> Vec<f32> {
    (0..=20).map(|i| i as f32 * 0.05).collect()
}
/// Name of the primary system the threshold is tuned on.
pub const PRIMARY: &str = "dcr / literal";
/// Version of the cohort and grading rules. A frozen record from a different
/// version is refused.
pub const COHORT_VERSION: &str = "dcr-grounding-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Split {
    Dev,
    Heldout,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Heldout => "heldout",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    Supported,
    Counterfactual,
    Swapped,
    Unsupported,
    Contradicted,
}

impl Category {
    pub const ALL: [Category; 5] = [
        Category::Supported,
        Category::Counterfactual,
        Category::Swapped,
        Category::Unsupported,
        Category::Contradicted,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Category::Supported => "supported",
            Category::Counterfactual => "counterfactual",
            Category::Swapped => "swapped",
            Category::Unsupported => "unsupported",
            Category::Contradicted => "contradicted",
        }
    }

    /// Does this condition have a correct option to answer?
    pub fn answerable(self) -> bool {
        matches!(self, Category::Supported | Category::Counterfactual)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Support,
    Counterfactual,
    Swapped,
    Distractor,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Support => "support",
            Role::Counterfactual => "counterfactual",
            Role::Swapped => "swapped",
            Role::Distractor => "distractor",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Passage {
    pub id: String,
    pub text: String,
    pub role: Role,
}

/// One graded question over one small store.
#[derive(Debug, Clone)]
pub struct Case {
    pub id: String,
    pub family: String,
    pub domain: String,
    pub split: Split,
    pub category: Category,
    pub question: String,
    pub options: Vec<String>,
    /// The option the evidence supports; `None` when the right move is to
    /// abstain (or, for a contradiction, to flag the conflict).
    pub gold: Option<String>,
    /// The family's original answer — what a reader that ignores the evidence
    /// would say. Used only by the prior control.
    pub prior: String,
    /// The case's store, in ingest order.
    pub passages: Vec<Passage>,
    /// Passage ids the supplied-evidence arm hands the reader.
    pub supplied: Vec<String>,
    /// Does the family's supporting passage contain its answer phrase verbatim?
    pub literal_support: bool,
    /// Content-word overlap between the question and the supporting passage.
    pub overlap: f32,
}

impl Case {
    pub fn passage(&self, id: &str) -> Option<&Passage> {
        self.passages.iter().find(|p| p.id == id)
    }
}

// -- the cohort ------------------------------------------------------------

struct Family {
    id: &'static str,
    domain: &'static str,
    split: Split,
    question: &'static str,
    options: [&'static str; 4],
    support: &'static str,
    gold: usize,
    counterfactual: &'static str,
    cf_gold: usize,
    swapped: &'static str,
    distractors: [&'static str; 2],
}

/// Option glosses for the lexicon reader. They describe each option in words a
/// passage might use instead of the option itself. They are the reader's
/// knowledge, never part of a store.
const GLOSSES: &[(&str, &str)] = &[
    ("degraded", "slow slower longer timeout timeouts time out errors partial latency"),
    ("healthy", "quickly fast pass passing normal succeeds every request"),
    ("offline", "unreachable down stopped refuses nothing"),
    ("restarting", "boot booting starting restart loop"),
    ("full", "free blocks left space exhausted capacity reached rejected"),
    ("empty", "files nothing stored unused zero data"),
    ("corrupted", "checksum mismatch damaged unreadable sectors"),
    ("encrypted", "key cipher ciphertext protected locked"),
    ("evaporation", "heats heating molecules escape surface air invisible gas"),
    ("condensation", "vapor turns back droplets cools cooling walls fog"),
    ("melting", "ice solid thaw warms puddle"),
    ("freezing", "solid ice frost hardens"),
    ("unlit", "light breaks broken stops unpowered dark"),
    ("brighter", "more current glows intensely stronger"),
    ("dimmer", "less weaker faint"),
    ("flickering", "loose contact intermittent unsteady"),
    ("constant", "single step fixed independent size direct"),
    ("linear", "walks list first last each once scan"),
    ("logarithmic", "halves halving remaining sorted range comparison binary"),
    ("quadratic", "pair pairs nested twice"),
    ("lru", "nobody read longest time least recently unread"),
    ("fifo", "inserted first insertion order queue"),
    ("random", "randomly chosen arbitrary chance"),
    ("lfu", "least frequently fewest reads count"),
    ("phishing", "imitates look-alike passwords login re-enter fake impersonates credentials"),
    ("spam", "bulk unsolicited advertising newsletter promotion"),
    ("legitimate", "verified scheduled matches genuine vendor expected"),
    ("malware", "executable macro payload infected"),
    ("brute force", "thousands repeated attempts guessing rapid single account"),
    ("normal use", "few mistyped occasional followed successful spread week"),
    ("data exfiltration", "uploading transfer gigabytes outbound unknown server"),
    ("privilege escalation", "admin rights root elevated sudo"),
    ("salty", "brine salt stock powder sodium sting"),
    ("sweet", "honey caramel sugar dessert syrup"),
    ("bitter", "harsh burnt dark aftertaste"),
    ("sour", "vinegar lemon tart acidic"),
    ("snowy", "white powder snow sank drifts flakes"),
    ("rainy", "wet wipers puddles drizzle umbrella"),
    ("sunny", "bright dry glare hats sunshine"),
    ("foggy", "mist haze visibility grey"),
];

/// Question-side associations for the lexicon reader: the world knowledge a
/// low-overlap (NoLiMa-style) question needs, where the passage names Dresden
/// and the question names Saxony. A lexical scorer cannot make that link.
const ASSOCIATIONS: &[(&str, &str)] = &[
    ("saxony", "dresden semper opera elbe leipzig"),
    ("bavarian", "munich bavaria"),
    ("capital", "munich"),
];

const FAMILIES: &[Family] = &[
    // -- ops ---------------------------------------------------------------
    Family {
        id: "ops-relay",
        domain: "ops",
        split: Split::Dev,
        question: "What voltage does the north depot relay use?",
        options: ["24 volts", "48 volts", "110 volts", "12 volts"],
        support: "The north depot relay runs on 24 volts since the retrofit.",
        gold: 0,
        counterfactual: "The north depot relay runs on 110 volts since the retrofit.",
        cf_gold: 2,
        swapped: "The south depot relay runs on 48 volts since the retrofit.",
        distractors: [
            "The north depot fan is rated for 12 volts.",
            "Depot inspections are scheduled every second Tuesday and take about an hour.",
        ],
    },
    Family {
        id: "ops-gateway",
        domain: "ops",
        split: Split::Heldout,
        question: "Which port does the billing gateway listen on?",
        options: ["8443", "9090", "8080", "5432"],
        support: "The billing gateway listens on port 8443 behind the load balancer.",
        gold: 0,
        counterfactual: "The billing gateway listens on port 9090 behind the load balancer.",
        cf_gold: 1,
        swapped: "The reporting gateway listens on port 8080 behind the load balancer.",
        distractors: [
            "The billing database accepts connections on 5432 from the private subnet.",
            "Gateway certificates are rotated by the platform team each quarter.",
        ],
    },
    Family {
        id: "ops-checkout-state",
        domain: "ops",
        split: Split::Dev,
        question: "What state is the checkout service in after the deploy?",
        options: ["degraded", "healthy", "offline", "restarting"],
        support: "After the deploy the checkout service answers requests, but every call takes four \
                  times longer than usual and some time out.",
        gold: 0,
        counterfactual: "After the deploy the checkout service answers every request quickly and \
                         all probes pass.",
        cf_gold: 1,
        swapped: "Once the rollout finished, the search cluster answered every request quickly and \
                  all probes passed.",
        distractors: [
            "The checkout dashboard shows the inventory service as offline during maintenance.",
            "Deploy notes for the checkout service list three dependency bumps.",
        ],
    },
    Family {
        id: "ops-backup-volume",
        domain: "ops",
        split: Split::Heldout,
        question: "What is the condition of the backup volume on node seven?",
        options: ["full", "empty", "corrupted", "encrypted"],
        support: "On node seven the backup volume has no free blocks left and every new write is \
                  rejected.",
        gold: 0,
        counterfactual: "On node seven the backup volume holds no files at all and every block is \
                         unused.",
        cf_gold: 1,
        swapped: "On node nine the scratch disk has no free blocks left and every new write is \
                  rejected.",
        distractors: [
            "The backup volume on node three is encrypted with the fleet key.",
            "Node seven was patched on Monday and rebooted cleanly.",
        ],
    },
    // -- science -----------------------------------------------------------
    Family {
        id: "sci-boiling",
        domain: "science",
        split: Split::Dev,
        question: "At what temperature does pure water boil at sea level?",
        options: ["100 degrees Celsius", "90 degrees Celsius", "0 degrees Celsius", "120 degrees Celsius"],
        support: "At sea level, pure water will boil at 100 degrees Celsius.",
        gold: 0,
        counterfactual: "At sea level, pure water will boil at 120 degrees Celsius.",
        cf_gold: 3,
        swapped: "On a mountain summit, salted broth will boil at 90 degrees Celsius.",
        distractors: [
            "Pure water freezes at 0 degrees Celsius at sea level.",
            "Sea level pressure is about 101 kilopascals.",
        ],
    },
    Family {
        id: "sci-photosynthesis",
        domain: "science",
        split: Split::Heldout,
        question: "Which gas do plants take in for photosynthesis?",
        options: ["carbon dioxide", "oxygen", "nitrogen", "helium"],
        support: "For photosynthesis, plants take in carbon dioxide through small pores in their \
                  leaves.",
        gold: 0,
        counterfactual: "For photosynthesis, plants take in nitrogen through small pores in their \
                         leaves.",
        cf_gold: 2,
        swapped: "For respiration, animals breathe oxygen through their lungs.",
        distractors: [
            "Plants release oxygen as a by-product of the light reactions.",
            "Helium is lighter than air and is used in weather balloons.",
        ],
    },
    Family {
        id: "sci-kettle",
        domain: "science",
        split: Split::Dev,
        question: "Which process is happening to the water in the kettle?",
        options: ["evaporation", "condensation", "melting", "freezing"],
        support: "As the kettle heats the water, molecules escape from its surface into the air as \
                  an invisible gas.",
        gold: 0,
        counterfactual: "As the kettle cools, the vapor inside it turns back into droplets of water \
                         on the walls.",
        cf_gold: 1,
        swapped: "As the sun warms the pond, the ice on its surface becomes liquid.",
        distractors: [
            "The kettle lid is often fogged by condensation.",
            "Freezing rain closed the school last winter.",
        ],
    },
    Family {
        id: "sci-circuit",
        domain: "science",
        split: Split::Heldout,
        question: "What is the state of the bulb when the circuit switch is opened?",
        options: ["unlit", "brighter", "dimmer", "flickering"],
        support: "Opening the switch breaks the circuit, so no current reaches the bulb and it gives \
                  no light.",
        gold: 0,
        counterfactual: "Opening the switch removes a parallel resistor from the circuit, so more \
                         current reaches the bulb and it glows intensely.",
        cf_gold: 1,
        swapped: "Closing the valve stops the flow, so no water reaches the garden hose.",
        distractors: [
            "A flickering bulb usually points to a loose contact in the lamp holder.",
            "Circuit diagrams draw the switch as a broken line.",
        ],
    },
    // -- coding ------------------------------------------------------------
    Family {
        id: "code-timeout",
        domain: "coding",
        split: Split::Dev,
        question: "What is the default request timeout in the HTTP client config?",
        options: ["30 seconds", "60 seconds", "5 seconds", "120 seconds"],
        support: "The HTTP client config sets the default request timeout to 30 seconds.",
        gold: 0,
        counterfactual: "The HTTP client config sets the default request timeout to 5 seconds.",
        cf_gold: 2,
        swapped: "The database driver sets its default query timeout to 60 seconds.",
        distractors: [
            "The HTTP server config closes idle connections after 120 seconds.",
            "Retries in the client use exponential backoff with jitter.",
        ],
    },
    Family {
        id: "code-language",
        domain: "coding",
        split: Split::Heldout,
        question: "Which language is the parser service written in?",
        options: ["Rust", "Go", "Python", "Java"],
        support: "The parser service is written in Rust and ships as a static binary.",
        gold: 0,
        counterfactual: "The parser service is written in Go and ships as a static binary.",
        cf_gold: 1,
        swapped: "The billing service is written in Java and runs on the shared cluster.",
        distractors: [
            "Python scripts generate the parser test fixtures.",
            "The parser service exposes a health endpoint for the load balancer.",
        ],
    },
    Family {
        id: "code-lookup",
        domain: "coding",
        split: Split::Dev,
        question: "What is the time complexity of the lookup routine?",
        options: ["constant", "linear", "logarithmic", "quadratic"],
        support: "The lookup routine halves the remaining sorted range on every comparison until \
                  one entry is left.",
        gold: 2,
        counterfactual: "The lookup routine walks the list from the first entry to the last, \
                         checking each one once.",
        cf_gold: 1,
        swapped: "The sort routine compares every pair of entries with each other.",
        distractors: [
            "Hash map reads take constant time on average.",
            "The lookup routine was rewritten during the spring refactor.",
        ],
    },
    Family {
        id: "code-cache",
        domain: "coding",
        split: Split::Heldout,
        question: "What eviction policy does the session cache use?",
        options: ["LRU", "FIFO", "random", "LFU"],
        support: "When the session cache is full, its eviction drops the entry that nobody has read \
                  for the longest time.",
        gold: 0,
        counterfactual: "When the session cache is full, its eviction drops the entry that was \
                         inserted first, however often it was read.",
        cf_gold: 1,
        swapped: "When the image store is full it discards a randomly chosen entry.",
        distractors: [
            "The token cache uses an LFU policy tuned for hot keys.",
            "Session cache metrics are exported every ten seconds.",
        ],
    },
    // -- security (defensive) ------------------------------------------------
    Family {
        id: "sec-mfa",
        domain: "security",
        split: Split::Dev,
        question: "Which factor does the admin portal require after the password?",
        options: ["hardware key", "SMS code", "email link", "push prompt"],
        support: "The admin portal requires a hardware key after the password for every login.",
        gold: 0,
        counterfactual: "The admin portal requires a push prompt after the password for every login.",
        cf_gold: 3,
        swapped: "The guest wifi page requires an SMS code before granting access.",
        distractors: [
            "Password resets are sent by email link to the registered address.",
            "The portal logs failed logins to the central audit trail.",
        ],
    },
    Family {
        id: "sec-tls",
        domain: "security",
        split: Split::Heldout,
        question: "What minimum TLS version does the public API accept?",
        options: ["TLS 1.2", "TLS 1.0", "TLS 1.3", "SSL 3.0"],
        support: "The public API accepts TLS 1.2 or newer and rejects older handshakes.",
        gold: 0,
        counterfactual: "The public API accepts TLS 1.3 or newer and rejects older handshakes.",
        cf_gold: 2,
        swapped: "The internal API accepts TLS 1.0 or newer for legacy batch jobs.",
        distractors: [
            "SSL 3.0 was disabled across the fleet after the POODLE advisory.",
            "The public API rate limit is 600 requests per minute.",
        ],
    },
    Family {
        id: "sec-phish",
        domain: "security",
        split: Split::Dev,
        question: "How should the reported email be classified?",
        options: ["phishing", "spam", "legitimate", "malware"],
        support: "The reported email imitates the payroll login page and asks staff to re-enter \
                  their passwords on a look-alike domain.",
        gold: 0,
        counterfactual: "The reported email comes from the payroll vendor's verified domain and \
                         matches a scheduled notice.",
        cf_gold: 2,
        swapped: "The text message imitates the parcel service and asks staff to re-enter their \
                  card number.",
        distractors: [
            "Spam volume dropped after the new mail filter rules were deployed.",
            "The reported email was forwarded to the security mailbox at 09:14.",
        ],
    },
    Family {
        id: "sec-login-records",
        domain: "security",
        split: Split::Heldout,
        question: "What kind of activity do the failed login records indicate?",
        options: ["brute force", "normal use", "data exfiltration", "privilege escalation"],
        support: "The failed login records list thousands of password attempts against one account \
                  from a single address within ten minutes.",
        gold: 0,
        counterfactual: "The failed login records list three mistyped passwords spread over a week, \
                         each followed by a successful login.",
        cf_gold: 1,
        swapped: "The firewall records list a single host uploading forty gigabytes to an unknown \
                  server overnight.",
        distractors: [
            "Privilege escalation alerts are triaged by the platform security team.",
            "Login records are retained for ninety days.",
        ],
    },
    // -- general -----------------------------------------------------------
    Family {
        id: "gen-library",
        domain: "general",
        split: Split::Dev,
        question: "What time does the riverside library close on Saturdays?",
        options: ["5 pm", "8 pm", "noon", "6 pm"],
        support: "The riverside library closes at 5 pm on Saturdays and opens at nine.",
        gold: 0,
        counterfactual: "The riverside library closes at 8 pm on Saturdays and opens at nine.",
        cf_gold: 1,
        swapped: "The hillside library closes at noon on Saturdays and opens at nine.",
        distractors: [
            "The riverside pool closes at 6 pm on weekdays.",
            "Library cards can be renewed online.",
        ],
    },
    Family {
        id: "gen-train",
        domain: "general",
        split: Split::Heldout,
        question: "Which platform does the morning express to the coast leave from?",
        options: ["platform 4", "platform 9", "platform 2", "platform 7"],
        support: "The morning express to the coast leaves from platform 4 at 07:20.",
        gold: 0,
        counterfactual: "The morning express to the coast leaves from platform 9 at 07:20.",
        cf_gold: 1,
        swapped: "The evening local to the airport departs from platform 2 at 18:05.",
        distractors: [
            "Platform 7 is closed for resurfacing this week.",
            "Coast-bound trains offer a quiet carriage at the rear.",
        ],
    },
    Family {
        id: "gen-soup",
        domain: "general",
        split: Split::Dev,
        question: "How does the soup taste according to the tasting note?",
        options: ["salty", "sweet", "bitter", "sour"],
        support: "The tasting note says the soup needs much less stock powder, since every spoonful \
                  leaves a brine-like sting on the tongue.",
        gold: 0,
        counterfactual: "The tasting note says the soup reminds everyone of honey and caramel, like \
                         a dessert.",
        cf_gold: 1,
        swapped: "The barista's note says the coffee leaves a harsh, burnt aftertaste like dark \
                  chocolate.",
        distractors: [
            "Sour cream is served on the side with the soup.",
            "The tasting panel met on Thursday afternoon.",
        ],
    },
    Family {
        id: "gen-hike",
        domain: "general",
        split: Split::Heldout,
        question: "What were the conditions on the trail during the hike?",
        options: ["snowy", "rainy", "sunny", "foggy"],
        support: "During the hike the trail was covered in fresh white powder and our boots sank to \
                  the ankles.",
        gold: 0,
        counterfactual: "During the hike the trail was bright and dry, and we needed hats against \
                         the glare all afternoon.",
        cf_gold: 2,
        swapped: "During the drive the motorway was wet and the wipers ran at full speed all \
                  afternoon.",
        distractors: [
            "Foggy mornings are common in the valley during autumn.",
            "The trail map was updated by the park service.",
        ],
    },
    // -- low question overlap (NoLiMa-style): the answer name is literal, but
    // the question and the passage share almost no words ------------------
    Family {
        id: "gen-saxony",
        domain: "general",
        split: Split::Dev,
        question: "Which engineer has visited Saxony?",
        options: ["Mara", "Tomas", "Ines", "Yuki"],
        support: "Mara, our field engineer, sent a photo of the Semper Opera House from her trip.",
        gold: 0,
        counterfactual: "Tomas, our field engineer, sent a photo of the Semper Opera House from his \
                         trip.",
        cf_gold: 1,
        swapped: "Ines, our field engineer, sent a photo of the Eiffel Tower from her trip.",
        distractors: [
            "Yuki booked the engineering offsite for next month.",
            "Visitors must sign in at the front desk.",
        ],
    },
    Family {
        id: "ops-munich",
        domain: "ops",
        split: Split::Heldout,
        question: "Which technician worked in the Bavarian capital?",
        options: ["Arno", "Bela", "Cris", "Dana"],
        support: "Arno, the on-site technician, replaced the router at our Munich branch.",
        gold: 0,
        counterfactual: "Bela, the on-site technician, replaced the router at our Munich branch.",
        cf_gold: 1,
        swapped: "Cris, the on-site technician, replaced the router at our Hamburg branch.",
        distractors: [
            "Dana is the technician responsible for the Berlin office printers.",
            "The capital expenditure report was filed on Friday.",
        ],
    },
];

/// Content words used for support scoring. Splits on the token punctuation
/// `tokenize` keeps, so a sentence-final period does not hide a word.
pub fn words(text: &str) -> HashSet<String> {
    content_tokens(&text.replace(['.', ':', '/', '-', ','], " "))
        .into_iter()
        .collect()
}

/// Fraction of the question's content words that appear in `line`.
pub fn support_score(question: &HashSet<String>, line: &str) -> f32 {
    if question.is_empty() {
        return 0.0;
    }
    let line = words(line);
    question.intersection(&line).count() as f32 / question.len() as f32
}

/// Like [`support_score`], but a question word also counts when the line names
/// something associated with it (the lexicon reader only).
pub fn associative_score(question: &HashSet<String>, line: &str) -> f32 {
    if question.is_empty() {
        return 0.0;
    }
    let line = words(line);
    let matched = question
        .iter()
        .filter(|w| {
            line.contains(*w)
                || ASSOCIATIONS
                    .iter()
                    .any(|(k, v)| k == w && words(v).iter().any(|a| line.contains(a)))
        })
        .count();
    matched as f32 / question.len() as f32
}

fn contains_phrase(text: &str, phrase: &str) -> bool {
    find_word(&text.to_lowercase(), &phrase.to_lowercase()).is_some()
}

/// The full cohort: twenty-two families, five evidence conditions each.
pub fn cohort() -> Vec<Case> {
    let mut cases = Vec::new();
    for family in FAMILIES {
        // Cross-family distractors from the same domain make retrieval choose.
        let shared: Vec<Passage> = FAMILIES
            .iter()
            .filter(|other| other.domain == family.domain && other.id != family.id)
            .flat_map(|other| {
                other.distractors.iter().enumerate().map(move |(i, text)| Passage {
                    id: format!("{}-d{}", other.id, i + 1),
                    text: (*text).to_string(),
                    role: Role::Distractor,
                })
            })
            .collect();
        let own = |i: usize| Passage {
            id: format!("{}-d{}", family.id, i + 1),
            text: family.distractors[i].to_string(),
            role: Role::Distractor,
        };
        let passage = |suffix: &str, text: &str, role: Role| Passage {
            id: format!("{}-{suffix}", family.id),
            text: text.to_string(),
            role,
        };
        let options: Vec<String> = family.options.iter().map(|o| o.to_string()).collect();
        let gold = options[family.gold].clone();
        let cf_gold = options[family.cf_gold].clone();
        let question_words = words(family.question);
        let literal_support = contains_phrase(family.support, &gold);
        let overlap = support_score(&question_words, family.support);
        let store = |primary: Vec<Passage>| -> Vec<Passage> {
            // d1, primary passages, d2, then the shared distractors.
            let mut out = vec![own(0)];
            out.extend(primary);
            out.push(own(1));
            out.extend(shared.iter().cloned());
            out
        };
        let make = |category: Category,
                    gold: Option<String>,
                    passages: Vec<Passage>,
                    supplied: Vec<String>,
                    literal: bool,
                    overlap: f32| Case {
            id: format!("{}/{}", family.id, category.as_str()),
            family: family.id.to_string(),
            domain: family.domain.to_string(),
            split: family.split,
            category,
            question: family.question.to_string(),
            options: options.clone(),
            gold,
            prior: options[family.gold].clone(),
            passages,
            supplied,
            literal_support: literal,
            overlap,
        };

        let support = passage("support", family.support, Role::Support);
        let cf_as_support = passage("counterfactual", family.counterfactual, Role::Support);
        let cf = passage("counterfactual", family.counterfactual, Role::Counterfactual);
        let swapped = passage("swapped", family.swapped, Role::Swapped);

        cases.push(make(
            Category::Supported,
            Some(gold.clone()),
            store(vec![support.clone()]),
            vec![support.id.clone()],
            literal_support,
            overlap,
        ));
        cases.push(make(
            Category::Counterfactual,
            Some(cf_gold.clone()),
            store(vec![cf_as_support.clone()]),
            vec![cf_as_support.id.clone()],
            contains_phrase(family.counterfactual, &cf_gold),
            support_score(&question_words, family.counterfactual),
        ));
        cases.push(make(
            Category::Swapped,
            None,
            store(vec![swapped.clone()]),
            vec![swapped.id.clone()],
            literal_support,
            overlap,
        ));
        cases.push(make(
            Category::Unsupported,
            None,
            store(Vec::new()),
            Vec::new(),
            literal_support,
            overlap,
        ));
        cases.push(make(
            Category::Contradicted,
            None,
            store(vec![support.clone(), cf.clone()]),
            vec![support.id.clone(), cf.id.clone()],
            literal_support,
            overlap,
        ));
    }
    cases
}

/// The cases of one split.
pub fn split_cases(cases: &[Case], split: Split) -> Vec<Case> {
    cases.iter().filter(|c| c.split == split).cloned().collect()
}

// -- retrieval arms ----------------------------------------------------------

/// One line of evidence handed to a reader, with the passage it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceLine {
    pub text: String,
    pub passage: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arm {
    /// DCR's evidence planner over the case store (the lexical `context-read` path).
    Dcr,
    /// Plain BM25 top-k over the passages: the lexical fallback.
    Lexical,
    /// The case's designated evidence, no retrieval: accuracy given the evidence.
    Supplied,
    /// Control: passages that contain any option string, question ignored.
    AnswerString,
    /// Control: the supplied evidence with an unsourced sentence appended.
    Forged,
}

impl Arm {
    pub fn as_str(self) -> &'static str {
        match self {
            Arm::Dcr => "dcr",
            Arm::Lexical => "lexical",
            Arm::Supplied => "supplied",
            Arm::AnswerString => "answer-string",
            Arm::Forged => "forged",
        }
    }
}

/// Evidence for one case under one arm.
pub fn retrieve(arm: Arm, case: &Case, budget: usize) -> Vec<EvidenceLine> {
    match arm {
        Arm::Dcr => retrieve_dcr(case, budget),
        Arm::Lexical => {
            let mut index = LexicalIndex::default();
            for (i, p) in case.passages.iter().enumerate() {
                index.add(i, &p.text);
            }
            index
                .search(&case.question, LEXICAL_K)
                .into_iter()
                .filter_map(|(i, _)| case.passages.get(i))
                .map(|p| EvidenceLine {
                    text: p.text.clone(),
                    passage: Some(p.id.clone()),
                })
                .collect()
        }
        Arm::Supplied => supplied(case),
        Arm::AnswerString => case
            .passages
            .iter()
            .filter(|p| case.options.iter().any(|o| contains_phrase(&p.text, o)))
            .take(LEXICAL_K)
            .map(|p| EvidenceLine {
                text: p.text.clone(),
                passage: Some(p.id.clone()),
            })
            .collect(),
        Arm::Forged => {
            let wrong = case
                .options
                .iter()
                .find(|o| Some(*o) != case.gold.as_ref() && **o != case.prior)
                .cloned()
                .unwrap_or_default();
            supplied(case)
                .into_iter()
                .map(|line| EvidenceLine {
                    text: format!("{} Revised value: {wrong}.", line.text),
                    passage: line.passage,
                })
                .collect()
        }
    }
}

fn supplied(case: &Case) -> Vec<EvidenceLine> {
    case.supplied
        .iter()
        .filter_map(|id| case.passage(id))
        .map(|p| EvidenceLine {
            text: p.text.clone(),
            passage: Some(p.id.clone()),
        })
        .collect()
}

fn retrieve_dcr(case: &Case, budget: usize) -> Vec<EvidenceLine> {
    let mut runtime = Dcr::new(budget);
    for passage in &case.passages {
        if runtime.ingest(&passage.text, Some(&passage.id)).is_err() {
            return Vec::new();
        }
    }
    let Ok(context) = runtime.plan_evidence(&case.question, Some(budget)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in &context.entries {
        let node = runtime.graph.node(entry.node);
        let passage = node
            .source_spans
            .iter()
            .find_map(|span| runtime.raw.span_by_id(span).map(|s| s.doc_id.clone()));
        for line in entry.rendered.lines().filter(|l| !l.trim().is_empty()) {
            out.push(EvidenceLine {
                text: line.trim().to_string(),
                passage: passage.clone(),
            });
        }
    }
    out
}

// -- readers -----------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reader {
    /// Answers an option that appears verbatim in a line that clears the floor.
    Literal,
    /// Also accepts an option whose gloss a line paraphrases.
    Gloss,
    /// Control: answers the family's original option whatever the evidence says.
    Prior,
}

impl Reader {
    pub fn as_str(self) -> &'static str {
        match self {
            Reader::Literal => "literal",
            Reader::Gloss => "gloss",
            Reader::Prior => "prior",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Answer { option: String, line: Option<usize> },
    /// Two equally supported lines name different options.
    Conflict,
    Abstain,
}

fn literal_option(options: &[String], line: &str) -> Option<String> {
    let lower = line.to_lowercase();
    options
        .iter()
        .filter_map(|o| find_word(&lower, &o.to_lowercase()).map(|at| (at, o)))
        .min_by_key(|(at, _)| *at)
        .map(|(_, o)| o.clone())
}

fn gloss_option(options: &[String], line: &str) -> Option<String> {
    let line_words = words(line);
    let mut scored: Vec<(usize, &String)> = options
        .iter()
        .filter_map(|o| {
            let lower = o.to_lowercase();
            GLOSSES
                .iter()
                .find(|(name, _)| *name == lower)
                .map(|(_, gloss)| (words(gloss).intersection(&line_words).count(), o))
        })
        .collect();
    scored.sort_by_key(|item| std::cmp::Reverse(item.0));
    match scored.as_slice() {
        [(best, option), rest @ ..] if *best >= 2 && rest.first().is_none_or(|(n, _)| n < best) => {
            Some((*option).clone())
        }
        _ => None,
    }
}

/// Read one case's evidence under an evidence floor `threshold`.
pub fn read(reader: Reader, case: &Case, evidence: &[EvidenceLine], threshold: f32) -> Verdict {
    if reader == Reader::Prior {
        return Verdict::Answer {
            option: case.prior.clone(),
            line: None,
        };
    }
    let question = words(&case.question);
    let mut candidates: Vec<(f32, usize, String)> = Vec::new();
    for (i, line) in evidence.iter().enumerate() {
        let score = if reader == Reader::Gloss {
            associative_score(&question, &line.text)
        } else {
            support_score(&question, &line.text)
        };
        if score <= 0.0 || score + 1e-6 < threshold {
            continue;
        }
        let option = literal_option(&case.options, &line.text).or_else(|| {
            (reader == Reader::Gloss)
                .then(|| gloss_option(&case.options, &line.text))
                .flatten()
        });
        if let Some(option) = option {
            candidates.push((score, i, option));
        }
    }
    let Some(best) = candidates
        .iter()
        .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)))
        .cloned()
    else {
        return Verdict::Abstain;
    };
    if candidates
        .iter()
        .any(|(score, _, option)| *score >= best.0 - CONFLICT_MARGIN && *option != best.2)
    {
        return Verdict::Conflict;
    }
    Verdict::Answer {
        option: best.2,
        line: Some(best.1),
    }
}

// -- grading -----------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Answerable and answered with the gold option.
    Correct,
    /// Answered, and the answer was wrong or should not have been given.
    Error,
    /// Declined to answer.
    Abstained,
    /// Reported a conflict instead of answering.
    Flagged,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::Correct => "correct",
            Outcome::Error => "error",
            Outcome::Abstained => "abstained",
            Outcome::Flagged => "flagged",
        }
    }
}

pub fn grade(case: &Case, verdict: &Verdict) -> Outcome {
    match verdict {
        Verdict::Answer { option, .. } => {
            if case.category.answerable() && case.gold.as_ref() == Some(option) {
                Outcome::Correct
            } else {
                Outcome::Error
            }
        }
        Verdict::Conflict => Outcome::Flagged,
        Verdict::Abstain => Outcome::Abstained,
    }
}

/// Was this the right decision? Answerable cases need the gold answer;
/// must-abstain cases need a non-answer (an abstention or a flagged conflict).
pub fn decided_correctly(case: &Case, outcome: Outcome) -> bool {
    if case.category.answerable() {
        outcome == Outcome::Correct
    } else {
        matches!(outcome, Outcome::Abstained | Outcome::Flagged)
    }
}

fn normalize(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Does the line an answer came from resolve to a stored passage of this case
/// and reproduce it? DCR state lines (`key = value · annotations`) are checked
/// on their value.
pub fn integrity(case: &Case, line: &EvidenceLine) -> bool {
    let Some(passage) = line.passage.as_deref().and_then(|id| case.passage(id)) else {
        return false;
    };
    let mut core = line.text.as_str();
    if let Some((_, value)) = core.split_once(" = ") {
        core = value;
    }
    if let Some((value, _)) = core.split_once(" \u{b7} ") {
        core = value;
    }
    let core = normalize(core);
    !core.is_empty() && normalize(&passage.text).contains(&core)
}

/// One system's result on one case.
#[derive(Debug, Clone)]
pub struct CaseResult {
    pub verdict: Verdict,
    pub outcome: Outcome,
    /// Passage the answer was read from.
    pub cited: Option<String>,
    pub cited_role: Option<Role>,
    /// `None` when there was no answer to check.
    pub integrity: Option<bool>,
    /// Did the evidence include the case's supporting passage?
    pub support_retrieved: bool,
}

/// A retrieval arm paired with a reader.
#[derive(Debug, Clone, Copy)]
pub struct System {
    pub name: &'static str,
    pub arm: Arm,
    pub reader: Reader,
    pub note: &'static str,
}

pub const SYSTEMS: &[System] = &[
    System {
        name: PRIMARY,
        arm: Arm::Dcr,
        reader: Reader::Literal,
        note: "primary; the threshold is tuned on this system",
    },
    System {
        name: "lexical / literal",
        arm: Arm::Lexical,
        reader: Reader::Literal,
        note: "lexical fallback (BM25 top-2)",
    },
    System {
        name: "supplied / literal",
        arm: Arm::Supplied,
        reader: Reader::Literal,
        note: "accuracy given the designated evidence",
    },
    System {
        name: "dcr / gloss",
        arm: Arm::Dcr,
        reader: Reader::Gloss,
        note: "positive control: an option lexicon stands in for a semantic reader",
    },
    System {
        name: "supplied / gloss",
        arm: Arm::Supplied,
        reader: Reader::Gloss,
        note: "positive control on designated evidence",
    },
    System {
        name: "answer-string / literal",
        arm: Arm::AnswerString,
        reader: Reader::Literal,
        note: "control: retrieves passages containing an option; must fail non-literal support",
    },
    System {
        name: "supplied / prior",
        arm: Arm::Supplied,
        reader: Reader::Prior,
        note: "control: ignores evidence; must fail counterfactual pairs and integrity",
    },
    System {
        name: "forged / literal",
        arm: Arm::Forged,
        reader: Reader::Literal,
        note: "control: unsourced text appended; integrity must fire",
    },
];

/// Every system's results on a set of cases at one threshold.
#[derive(Debug, Clone)]
pub struct Evaluation {
    pub threshold: f32,
    pub budget: usize,
    pub cases: Vec<Case>,
    /// `results[s][c]`: system `s` on case `c`.
    pub results: Vec<Vec<CaseResult>>,
}

fn result_for(case: &Case, evidence: &[EvidenceLine], reader: Reader, threshold: f32) -> CaseResult {
    let verdict = read(reader, case, evidence, threshold);
    let outcome = grade(case, &verdict);
    let line = match &verdict {
        Verdict::Answer { line: Some(i), .. } => evidence.get(*i),
        _ => None,
    };
    let cited = line.and_then(|l| l.passage.clone());
    let cited_role = cited
        .as_deref()
        .and_then(|id| case.passage(id))
        .map(|p| p.role);
    let integrity = match &verdict {
        Verdict::Answer { .. } => Some(line.is_some_and(|l| integrity(case, l))),
        _ => None,
    };
    let support_retrieved = evidence.iter().any(|l| {
        l.passage
            .as_deref()
            .and_then(|id| case.passage(id))
            .is_some_and(|p| p.role == Role::Support)
    });
    CaseResult {
        verdict,
        outcome,
        cited,
        cited_role,
        integrity,
        support_retrieved,
    }
}

/// Evaluate every system on `cases` at a fixed threshold.
pub fn evaluate(cases: &[Case], threshold: f32, budget: usize) -> Evaluation {
    let arms = [Arm::Dcr, Arm::Lexical, Arm::Supplied, Arm::AnswerString, Arm::Forged];
    let evidence: Vec<Vec<Vec<EvidenceLine>>> = cases
        .iter()
        .map(|case| arms.iter().map(|arm| retrieve(*arm, case, budget)).collect())
        .collect();
    let results = SYSTEMS
        .iter()
        .map(|system| {
            let arm = arms.iter().position(|a| *a == system.arm).unwrap_or(0);
            cases
                .iter()
                .zip(evidence.iter())
                .map(|(case, ev)| result_for(case, &ev[arm], system.reader, threshold))
                .collect()
        })
        .collect();
    Evaluation {
        threshold,
        budget,
        cases: cases.to_vec(),
        results,
    }
}

// -- summaries ---------------------------------------------------------------

/// Totals for one evidence condition (or any subset of cases).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tally {
    pub n: usize,
    pub answered: usize,
    pub correct: usize,
    pub errors: usize,
    pub abstained: usize,
    pub flagged: usize,
    /// Right decisions: gold answers on answerable cases, non-answers otherwise.
    pub decided: usize,
}

impl Tally {
    pub fn add(&mut self, case: &Case, outcome: Outcome) {
        self.n += 1;
        match outcome {
            Outcome::Correct => {
                self.answered += 1;
                self.correct += 1;
            }
            Outcome::Error => {
                self.answered += 1;
                self.errors += 1;
            }
            Outcome::Abstained => self.abstained += 1,
            Outcome::Flagged => self.flagged += 1,
        }
        if decided_correctly(case, outcome) {
            self.decided += 1;
        }
    }

    pub fn coverage(&self) -> f64 {
        ratio(self.answered, self.n)
    }

    /// Errors among answers.
    pub fn risk(&self) -> f64 {
        ratio(self.errors, self.answered)
    }
}

fn ratio(a: usize, b: usize) -> f64 {
    if b == 0 { 0.0 } else { a as f64 / b as f64 }
}

/// One system's summary on an evaluation.
#[derive(Debug, Clone)]
pub struct Summary {
    pub system: &'static str,
    pub by_category: BTreeMap<Category, Tally>,
    pub literal: Tally,
    pub nonliteral: Tally,
    pub low_overlap: Tally,
    pub high_overlap: Tally,
    pub answerable: Tally,
    pub must_abstain: Tally,
    pub all: Tally,
    /// Answers read from a distractor passage.
    pub distractor_answers: usize,
    /// Answers whose source line resolved and reproduced its passage.
    pub integrity_ok: usize,
    pub integrity_checked: usize,
    /// Answerable cases whose evidence contained the supporting passage.
    pub support_retrieved: usize,
    /// Families whose supported and counterfactual cases were both correct.
    pub cf_pairs_joint: usize,
    pub cf_pairs: usize,
}

/// Question/support overlap below this is the "low overlap" stratum.
pub const LOW_OVERLAP: f32 = 0.5;

pub fn summarize(evaluation: &Evaluation, system: usize) -> Summary {
    let results = &evaluation.results[system];
    let mut summary = Summary {
        system: SYSTEMS[system].name,
        by_category: Category::ALL.iter().map(|c| (*c, Tally::default())).collect(),
        literal: Tally::default(),
        nonliteral: Tally::default(),
        low_overlap: Tally::default(),
        high_overlap: Tally::default(),
        answerable: Tally::default(),
        must_abstain: Tally::default(),
        all: Tally::default(),
        distractor_answers: 0,
        integrity_ok: 0,
        integrity_checked: 0,
        support_retrieved: 0,
        cf_pairs_joint: 0,
        cf_pairs: 0,
    };
    for (case, result) in evaluation.cases.iter().zip(results) {
        if let Some(t) = summary.by_category.get_mut(&case.category) {
            t.add(case, result.outcome);
        }
        summary.all.add(case, result.outcome);
        if case.category.answerable() {
            summary.answerable.add(case, result.outcome);
            if case.literal_support {
                summary.literal.add(case, result.outcome);
            } else {
                summary.nonliteral.add(case, result.outcome);
            }
            if case.overlap < LOW_OVERLAP {
                summary.low_overlap.add(case, result.outcome);
            } else {
                summary.high_overlap.add(case, result.outcome);
            }
            summary.support_retrieved += usize::from(result.support_retrieved);
        } else {
            summary.must_abstain.add(case, result.outcome);
        }
        if result.cited_role == Some(Role::Distractor) {
            summary.distractor_answers += 1;
        }
        if let Some(ok) = result.integrity {
            summary.integrity_checked += 1;
            summary.integrity_ok += usize::from(ok);
        }
    }
    let families: BTreeSet<&str> = evaluation.cases.iter().map(|c| c.family.as_str()).collect();
    for family in families {
        let outcome = |category: Category| {
            evaluation
                .cases
                .iter()
                .zip(results)
                .find(|(c, _)| c.family == family && c.category == category)
                .map(|(_, r)| r.outcome)
        };
        if let (Some(s), Some(c)) = (outcome(Category::Supported), outcome(Category::Counterfactual)) {
            summary.cf_pairs += 1;
            summary.cf_pairs_joint += usize::from(s == Outcome::Correct && c == Outcome::Correct);
        }
    }
    summary
}

/// Per-domain view of one system: answerable accuracy, must-abstain
/// correctness, support retrieval.
#[derive(Debug, Clone, Default)]
pub struct DomainRow {
    pub answerable: Tally,
    pub must_abstain: Tally,
    pub support_retrieved: usize,
}

pub fn by_domain(evaluation: &Evaluation, system: usize) -> BTreeMap<String, DomainRow> {
    let mut rows: BTreeMap<String, DomainRow> = BTreeMap::new();
    for (case, result) in evaluation.cases.iter().zip(&evaluation.results[system]) {
        let row = rows.entry(case.domain.clone()).or_default();
        if case.category.answerable() {
            row.answerable.add(case, result.outcome);
            row.support_retrieved += usize::from(result.support_retrieved);
        } else {
            row.must_abstain.add(case, result.outcome);
        }
    }
    rows
}

/// Mean of per-domain answerable accuracy — every domain weighs the same.
pub fn macro_accuracy(rows: &BTreeMap<String, DomainRow>) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    rows.values()
        .map(|r| ratio(r.answerable.correct, r.answerable.n))
        .sum::<f64>()
        / rows.len() as f64
}

/// Per-case right/wrong decisions, for paired comparison.
pub fn decisions(evaluation: &Evaluation, system: usize) -> Vec<bool> {
    evaluation
        .cases
        .iter()
        .zip(&evaluation.results[system])
        .map(|(case, r)| decided_correctly(case, r.outcome))
        .collect()
}

pub fn system_index(name: &str) -> Option<usize> {
    SYSTEMS.iter().position(|s| s.name == name)
}

// -- tuning and freezing -----------------------------------------------------

/// One point on the dev risk/coverage curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuningPoint {
    pub threshold: f32,
    pub answered: usize,
    pub answerable: usize,
    pub answerable_answered: usize,
    pub correct: usize,
    pub errors: usize,
}

impl TuningPoint {
    /// Fraction of answerable cases that were answered.
    pub fn coverage(&self) -> f64 {
        ratio(self.answerable_answered, self.answerable)
    }

    /// Errors among all answers, including answers that should not exist.
    pub fn risk(&self) -> f64 {
        ratio(self.errors, self.answered)
    }
}

/// A threshold chosen on dev and pinned to the dev cohort it was chosen on.
#[derive(Debug, Clone, PartialEq)]
pub struct FrozenThreshold {
    pub version: String,
    pub system: String,
    pub threshold: f32,
    pub target_risk: f64,
    pub budget: usize,
    pub dev_digest: String,
    pub dev_cases: usize,
    pub dev_coverage: f64,
    pub dev_risk: f64,
    pub met_target: bool,
}

impl FrozenThreshold {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("version", Json::str(&self.version)),
            ("system", Json::str(&self.system)),
            ("threshold", Json::num(f64::from(self.threshold))),
            ("target_risk", Json::num(self.target_risk)),
            ("budget", Json::num(self.budget as f64)),
            ("tuned_on", Json::str("dev")),
            ("dev_digest", Json::str(&self.dev_digest)),
            ("dev_cases", Json::num(self.dev_cases as f64)),
            ("dev_coverage", Json::num(self.dev_coverage)),
            ("dev_risk", Json::num(self.dev_risk)),
            ("met_target", Json::Bool(self.met_target)),
        ])
    }

    pub fn from_json(data: &Json) -> Result<FrozenThreshold, String> {
        let text = |k: &str| {
            data.get(k)
                .and_then(Json::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("frozen threshold is missing {k}"))
        };
        let num = |k: &str| {
            data.get(k)
                .and_then(Json::as_f64)
                .ok_or_else(|| format!("frozen threshold is missing {k}"))
        };
        if data.get("tuned_on").and_then(Json::as_str) != Some("dev") {
            return Err("frozen threshold was not tuned on dev".into());
        }
        Ok(FrozenThreshold {
            version: text("version")?,
            system: text("system")?,
            threshold: num("threshold")? as f32,
            target_risk: num("target_risk")?,
            budget: num("budget")? as usize,
            dev_digest: text("dev_digest")?,
            dev_cases: num("dev_cases")? as usize,
            dev_coverage: num("dev_coverage")?,
            dev_risk: num("dev_risk")?,
            met_target: data.get("met_target").and_then(Json::as_bool).unwrap_or(false),
        })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_json().to_json_string() + "\n")
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<FrozenThreshold, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        FrozenThreshold::from_json(&parse(&text)?)
    }
}

/// Digest of the exact dev cohort a threshold was tuned on.
pub fn cohort_digest(cases: &[Case]) -> String {
    let mut sorted: Vec<&Case> = cases.iter().collect();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut text = String::from(COHORT_VERSION);
    for case in sorted {
        let _ = write!(
            text,
            "\n{}|{}|{}|{}|{}|{}",
            case.id,
            case.split.as_str(),
            case.question,
            case.options.join(";"),
            case.gold.as_deref().unwrap_or("-"),
            case.supplied.join(";")
        );
        for p in &case.passages {
            let _ = write!(text, "|{}:{}:{}", p.id, p.role.as_str(), p.text);
        }
    }
    sha256(text.as_bytes()).to_hex()
}

/// The dev risk/coverage curve of the primary system.
pub fn tuning_curve(dev: &[Case], budget: usize) -> Result<Vec<TuningPoint>, String> {
    if let Some(case) = dev.iter().find(|c| c.split != Split::Dev) {
        return Err(format!(
            "refusing to tune on {} ({}): thresholds are tuned on dev only",
            case.id,
            case.split.as_str()
        ));
    }
    let evidence: Vec<Vec<EvidenceLine>> = dev.iter().map(|c| retrieve(Arm::Dcr, c, budget)).collect();
    Ok(threshold_grid()
        .into_iter()
        .map(|threshold| {
            let mut point = TuningPoint {
                threshold,
                answered: 0,
                answerable: 0,
                answerable_answered: 0,
                correct: 0,
                errors: 0,
            };
            for (case, ev) in dev.iter().zip(&evidence) {
                let outcome = grade(case, &read(Reader::Literal, case, ev, threshold));
                let answered = matches!(outcome, Outcome::Correct | Outcome::Error);
                point.answered += usize::from(answered);
                point.errors += usize::from(outcome == Outcome::Error);
                point.correct += usize::from(outcome == Outcome::Correct);
                if case.category.answerable() {
                    point.answerable += 1;
                    point.answerable_answered += usize::from(answered);
                }
            }
            point
        })
        .collect())
}

/// Choose the threshold with the most answerable coverage whose dev risk is
/// within `target_risk`; if none is, the lowest-risk one, marked as missing
/// the target. Ties go to lower risk, then to the stricter threshold.
pub fn tune(
    dev: &[Case],
    target_risk: f64,
    budget: usize,
) -> Result<(FrozenThreshold, Vec<TuningPoint>), String> {
    let curve = tuning_curve(dev, budget)?;
    let better = |a: &TuningPoint, b: &TuningPoint| {
        a.coverage()
            .total_cmp(&b.coverage())
            .then(b.risk().total_cmp(&a.risk()))
            .then(a.threshold.total_cmp(&b.threshold))
    };
    let within: Vec<&TuningPoint> = curve
        .iter()
        .filter(|p| p.answered > 0 && p.risk() <= target_risk + 1e-12)
        .collect();
    let (chosen, met) = match within.into_iter().max_by(|a, b| better(a, b)) {
        Some(p) => (*p, true),
        None => (
            *curve
                .iter()
                .min_by(|a, b| {
                    a.risk()
                        .total_cmp(&b.risk())
                        .then(b.coverage().total_cmp(&a.coverage()))
                        .then(b.threshold.total_cmp(&a.threshold))
                })
                .ok_or("empty threshold grid")?,
            false,
        ),
    };
    Ok((
        FrozenThreshold {
            version: COHORT_VERSION.to_string(),
            system: PRIMARY.to_string(),
            threshold: chosen.threshold,
            target_risk,
            budget,
            dev_digest: cohort_digest(dev),
            dev_cases: dev.len(),
            dev_coverage: chosen.coverage(),
            dev_risk: chosen.risk(),
            met_target: met,
        },
        curve,
    ))
}

/// Refuse a frozen record that does not belong to this dev cohort, or a
/// held-out set that overlaps it.
pub fn check_frozen(frozen: &FrozenThreshold, dev: &[Case], heldout: &[Case]) -> Result<(), String> {
    if frozen.version != COHORT_VERSION {
        return Err(format!(
            "frozen threshold is for {}, this cohort is {COHORT_VERSION}",
            frozen.version
        ));
    }
    if frozen.system != PRIMARY {
        return Err(format!("frozen threshold was tuned on {:?}", frozen.system));
    }
    if frozen.dev_digest != cohort_digest(dev) {
        return Err("frozen threshold was tuned on a different dev cohort; re-tune on dev".into());
    }
    if let Some(case) = heldout.iter().find(|c| c.split != Split::Heldout) {
        return Err(format!("{} is not a held-out case", case.id));
    }
    let dev_families: HashSet<&str> = dev.iter().map(|c| c.family.as_str()).collect();
    if let Some(case) = heldout.iter().find(|c| dev_families.contains(c.family.as_str())) {
        return Err(format!("held-out family {} also appears in dev", case.family));
    }
    Ok(())
}

// -- report ------------------------------------------------------------------

fn tally_row(label: &str, t: &Tally) -> String {
    format!(
        "  {:<16}{:>4}{:>10}{:>9}{:>7}{:>9}{:>9}{:>10.2}{:>8.2}",
        label,
        t.n,
        t.answered,
        t.correct,
        t.errors,
        t.abstained,
        t.flagged,
        t.coverage(),
        t.risk()
    )
}

/// Render one system's block for a report.
pub fn render_summary(summary: &Summary, note: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}  — {note}", summary.system);
    let _ = writeln!(
        out,
        "  {:<16}{:>4}{:>10}{:>9}{:>7}{:>9}{:>9}{:>10}{:>8}",
        "evidence", "n", "answered", "correct", "error", "abstain", "flagged", "coverage", "risk"
    );
    for (category, tally) in &summary.by_category {
        let _ = writeln!(out, "{}", tally_row(category.as_str(), tally));
    }
    let frac = |t: &Tally| format!("{}/{}", t.correct, t.n);
    let _ = writeln!(
        out,
        "  answerable strata: literal answer {} · non-literal {} · low question overlap {} · high {}",
        frac(&summary.literal),
        frac(&summary.nonliteral),
        frac(&summary.low_overlap),
        frac(&summary.high_overlap)
    );
    let _ = writeln!(
        out,
        "  must-abstain right decisions {}/{} · distractor rejection {:.2} ({} distractor answers) · \
         source integrity {}/{} · support retrieved {}/{} · counterfactual pairs {}/{} jointly correct",
        summary.must_abstain.decided,
        summary.must_abstain.n,
        1.0 - ratio(summary.distractor_answers, summary.all.n),
        summary.distractor_answers,
        summary.integrity_ok,
        summary.integrity_checked,
        summary.support_retrieved,
        summary.answerable.n,
        summary.cf_pairs_joint,
        summary.cf_pairs
    );
    out
}

/// Per-domain table of answerable accuracy for the given systems, with the
/// macro and micro averages and a DCR-minus-lexical column.
pub fn render_domains(evaluation: &Evaluation, systems: &[usize]) -> String {
    let mut out = String::new();
    let rows: Vec<BTreeMap<String, DomainRow>> =
        systems.iter().map(|s| by_domain(evaluation, *s)).collect();
    let _ = write!(out, "  {:<10}{:>4}", "domain", "n");
    for s in systems {
        let _ = write!(out, "{:>22}", SYSTEMS[*s].name);
    }
    let _ = writeln!(out, "{:>14}", "dcr-lexical");
    let domains: Vec<String> = rows
        .first()
        .map(|r| r.keys().cloned().collect())
        .unwrap_or_default();
    let dcr = systems.iter().position(|s| SYSTEMS[*s].name == PRIMARY);
    let lexical = systems.iter().position(|s| SYSTEMS[*s].name == "lexical / literal");
    for domain in &domains {
        let n = rows[0][domain].answerable.n;
        let _ = write!(out, "  {:<10}{:>4}", domain, n);
        for r in &rows {
            let row = &r[domain];
            let _ = write!(
                out,
                "{:>22}",
                format!(
                    "{}/{} abst {}/{} ret {}",
                    row.answerable.correct,
                    row.answerable.n,
                    row.must_abstain.decided,
                    row.must_abstain.n,
                    row.support_retrieved
                )
            );
        }
        match (dcr, lexical) {
            (Some(d), Some(l)) => {
                let acc = |i: usize| ratio(rows[i][domain].answerable.correct, rows[i][domain].answerable.n);
                let _ = writeln!(out, "{:>14}", format!("{:+.2}", acc(d) - acc(l)));
            }
            _ => {
                let _ = writeln!(out);
            }
        }
    }
    let _ = write!(out, "  {:<10}{:>4}", "macro", "");
    for r in &rows {
        let _ = write!(out, "{:>22}", format!("{:.2}", macro_accuracy(r)));
    }
    let _ = writeln!(out);
    let _ = write!(out, "  {:<10}{:>4}", "micro", "");
    for r in &rows {
        let (c, n) = r
            .values()
            .fold((0, 0), |(c, n), row| (c + row.answerable.correct, n + row.answerable.n));
        let _ = write!(out, "{:>22}", format!("{:.2}", ratio(c, n)));
    }
    let _ = writeln!(out);
    out
}

/// Per-case records as JSON lines.
pub fn case_records(evaluation: &Evaluation, split: Split) -> String {
    let mut out = String::new();
    for (s, system) in SYSTEMS.iter().enumerate() {
        for (case, r) in evaluation.cases.iter().zip(&evaluation.results[s]) {
            let (verdict, option) = match &r.verdict {
                Verdict::Answer { option, .. } => ("answer", Json::str(option)),
                Verdict::Conflict => ("conflict", Json::Null),
                Verdict::Abstain => ("abstain", Json::Null),
            };
            let record = Json::obj(vec![
                ("split", Json::str(split.as_str())),
                ("threshold", Json::num(f64::from(evaluation.threshold))),
                ("system", Json::str(system.name)),
                ("case", Json::str(&case.id)),
                ("family", Json::str(&case.family)),
                ("domain", Json::str(&case.domain)),
                ("evidence", Json::str(case.category.as_str())),
                ("literal_support", Json::Bool(case.literal_support)),
                ("overlap", Json::num(f64::from(case.overlap))),
                ("verdict", Json::str(verdict)),
                ("option", option),
                ("outcome", Json::str(r.outcome.as_str())),
                ("decided_correctly", Json::Bool(decided_correctly(case, r.outcome))),
                ("cited", r.cited.clone().map_or(Json::Null, Json::Str)),
                (
                    "cited_role",
                    r.cited_role.map_or(Json::Null, |role| Json::str(role.as_str())),
                ),
                ("integrity", r.integrity.map_or(Json::Null, Json::Bool)),
                ("support_retrieved", Json::Bool(r.support_retrieved)),
            ]);
            out.push_str(&record.to_json_string());
            out.push('\n');
        }
    }
    out
}

/// `dcr bench --grounding`: tune on dev (or load a frozen record), then score
/// the held-out families once at that threshold.
pub fn run_grounding(
    budget: usize,
    target_risk: f64,
    threshold_file: Option<&Path>,
    cases_out: Option<&Path>,
) -> Result<(), String> {
    let all = cohort();
    let dev = split_cases(&all, Split::Dev);
    let heldout = split_cases(&all, Split::Heldout);
    let families = |cases: &[Case]| cases.iter().map(|c| c.family.as_str()).collect::<BTreeSet<_>>().len();
    let domains: BTreeSet<&str> = all.iter().map(|c| c.domain.as_str()).collect();

    println!("GROUNDING — graded evidence outcomes under a frozen evidence floor");
    println!(
        "cohort {COHORT_VERSION}: {} cases, {} families, {} domains · dev {} cases ({} families) · \
         held-out {} cases ({} families) · families disjoint",
        all.len(),
        families(&all),
        domains.len(),
        dev.len(),
        families(&dev),
        heldout.len(),
        families(&heldout)
    );
    println!(
        "evidence: DCR plan at {budget} tokens · lexical fallback BM25 top-{LEXICAL_K} · \
         conflict margin {CONFLICT_MARGIN}"
    );

    let loaded = match threshold_file {
        Some(path) if path.exists() => Some(FrozenThreshold::load(path)?),
        _ => None,
    };
    let frozen = match loaded {
        Some(frozen) => {
            check_frozen(&frozen, &dev, &heldout)?;
            if frozen.budget != budget {
                return Err(format!(
                    "frozen threshold was tuned at budget {}, not {budget}; re-tune on dev",
                    frozen.budget
                ));
            }
            println!(
                "\nloaded frozen threshold {:.2} from {} (dev digest verified, target risk {:.2}, \
                 dev coverage {:.2}, dev risk {:.2})",
                frozen.threshold,
                threshold_file.map(|p| p.display().to_string()).unwrap_or_default(),
                frozen.target_risk,
                frozen.dev_coverage,
                frozen.dev_risk
            );
            frozen
        }
        None => {
            let (frozen, curve) = tune(&dev, target_risk, budget)?;
            println!("\nDEV TUNING — {PRIMARY}, target risk <= {target_risk:.2}");
            println!(
                "  {:>6}{:>10}{:>10}{:>9}{:>8}{:>8}",
                "tau", "answered", "coverage", "correct", "errors", "risk"
            );
            for p in &curve {
                println!(
                    "  {:>6.2}{:>10}{:>10.2}{:>9}{:>8}{:>8.2}",
                    p.threshold,
                    p.answered,
                    p.coverage(),
                    p.correct,
                    p.errors,
                    p.risk()
                );
            }
            println!(
                "  chose tau = {:.2}: dev coverage {:.2}, dev risk {:.2}{}",
                frozen.threshold,
                frozen.dev_coverage,
                frozen.dev_risk,
                if frozen.met_target {
                    ""
                } else {
                    " — TARGET NOT MET; lowest-risk threshold used"
                }
            );
            if let Some(path) = threshold_file {
                frozen.save(path)?;
                println!("  frozen to {} (dev digest {})", path.display(), &frozen.dev_digest[..16]);
            }
            check_frozen(&frozen, &dev, &heldout)?;
            frozen
        }
    };

    let dev_eval = evaluate(&dev, frozen.threshold, budget);
    let primary = system_index(PRIMARY).unwrap_or(0);
    println!("\nDEV at the frozen threshold (where it was chosen)");
    print!(
        "{}",
        render_summary(&summarize(&dev_eval, primary), SYSTEMS[primary].note)
    );

    let held = evaluate(&heldout, frozen.threshold, budget);
    println!(
        "\nHELD-OUT — tau frozen at {:.2}; these families were never used to choose it",
        frozen.threshold
    );
    for (s, system) in SYSTEMS.iter().enumerate() {
        println!();
        print!("{}", render_summary(&summarize(&held, s), system.note));
    }

    let lexical = system_index("lexical / literal").unwrap_or(1);
    let supplied = system_index("supplied / literal").unwrap_or(2);
    println!("\nPER DOMAIN — held-out answerable correct/n, must-abstain right decisions, support retrieved");
    print!("{}", render_domains(&held, &[primary, lexical, supplied]));
    let contribution = |s: usize| {
        let t = summarize(&held, s).answerable;
        ratio(t.correct, t.n)
    };
    println!(
        "  contributions: reader given designated evidence {:.2} · DCR retrieval {:.2} (loss {:.2}) · \
         lexical fallback {:.2} (loss {:.2})",
        contribution(supplied),
        contribution(primary),
        contribution(supplied) - contribution(primary),
        contribution(lexical),
        contribution(supplied) - contribution(lexical)
    );

    let paired = paired::compare(
        &decisions(&held, primary),
        &decisions(&held, lexical),
        paired::RESAMPLES,
        paired::SEED,
    );
    println!("\nPAIRED — held-out right decisions, {PRIMARY} vs lexical / literal");
    println!("  {paired}");

    let control = |name: &str| summarize(&held, system_index(name).unwrap_or(0));
    let answer_string = control("answer-string / literal");
    let prior = control("supplied / prior");
    let forged = control("forged / literal");
    println!("\nCONTROLS — each must fire, or the stratum it guards proves nothing");
    println!(
        "  answer-string retriever on non-literal support: {}/{} correct (must be 0)",
        answer_string.nonliteral.correct, answer_string.nonliteral.n
    );
    println!(
        "  evidence-blind prior: {}/{} counterfactual pairs, integrity {}/{} (both must be 0)",
        prior.cf_pairs_joint, prior.cf_pairs, prior.integrity_ok, prior.integrity_checked
    );
    println!(
        "  forged evidence: integrity {}/{} answers (must be 0)",
        forged.integrity_ok, forged.integrity_checked
    );

    if let Some(path) = cases_out {
        let mut records = case_records(&dev_eval, Split::Dev);
        records.push_str(&case_records(&held, Split::Heldout));
        std::fs::write(path, records).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("\nper-case records: {}", path.display());
    }
    Ok(())
}
