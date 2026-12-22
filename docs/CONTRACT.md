# CONTRACT.md — the seams, and what crosses them

`omni` joins five systems that were written separately, by different people, for
different purposes. This document states what crosses between them, who owns each
shape, and which version this build speaks.

The rule the whole design rests on, quoted from the system it comes from:

> Context lives outside the model. Capability is trained into weights here;
> the corpus, memory and long documents are owned and served elsewhere. The two
> repos coordinate through a versioned, file-based contract — **never shared
> memory** — so either side can be developed and tested alone.

That is why this is a list of messages and not a list of libraries. Every seam
below could be reimplemented by the other side, on another language, on another
machine, and the contract would be the only thing that had to agree.

## The owners

| Seam | Owner | How omni reaches it |
|---|---|---|
| model inference | **peregrine** | HTTP, `POST /v1/chat/completions`, OpenAI dialect |
| context / working set | **subnext** (`dcr`) | library link and `context-read` subprocess |
| trained capability | **unifur** (`dblocks`) | native NCM subprocess for Nina |
| agent loop, ROE, graph | **openhack** | ported as `omni-graph` / `omni-loop` / `omni-profile-pentest` |
| harness editing | **Harness-R1** | the patch protocol and the rerun-delta reward, in `omni-hook` / `omni-eval` |

## The version gate

One implementation: `omni_core::check_version(kind, got, supported)`. It refuses
on inequality, and returns `Error::ContractVersion` naming **both** numbers.

A **missing** version is refused identically, and this is not a detail. A field
annotated `#[serde(default)]` parses as `0` when absent, so "the peer dropped a
field" and "the peer speaks a newer dialect" are the same input by the time the
code sees it. If those two paths ever diverge, one of them is silently
interpreting garbage.

The gate is only as good as the list of things it gates, so the list is
enumerable and the certificate checks it:

```rust
// crates/omni-verify/src/contract.rs
const GATED: &[Gated] = &[
    Gated { kind: "ContextQuery",    supported: CONTEXT_QUERY_VERSION,     sample: /* … */, accept: /* … */ },
    Gated { kind: "ContextHit",      supported: CONTEXT_HIT_VERSION,       sample: /* … */, accept: /* … */ },
    Gated { kind: "ContextPut",      supported: CONTEXT_PUT_VERSION,       sample: /* … */, accept: /* … */ },
    Gated { kind: "MemoryAppend",    supported: MEMORY_APPEND_VERSION,     sample: /* … */, accept: /* … */ },
    Gated { kind: "ChannelRequest",  supported: CHANNEL_ENVELOPE_VERSION,  sample: /* … */, accept: /* … */ },
    Gated { kind: "ChannelResponse", supported: CHANNEL_ENVELOPE_VERSION,  sample: /* … */, accept: /* … */ },
    Gated { kind: "HookPacket",      supported: HOOK_PACKET_VERSION,       sample: /* … */, accept: /* … */ },  // omni's own
    Gated { kind: "AdaptiveState",   supported: ADAPTIVE_STATE_VERSION,    sample: /* … */, accept: /* … */ },  // omni's own
];
```

Each row carries a **wire document** and the **gate that must accept it**, so a
row cannot name a message nothing parses. `contract/every_declared_message_is_a_gated_row`
holds the table against `omni_core::contract::VERSIONED_MESSAGES` — what
omni-core *declares* — so a message added without a row is a failing
certificate rather than a quietly shorter table.

If you add a versioned message, add it here. A certificate that does not
enumerate what it covers cannot certify that it covers everything.

## The context channel — deployed, do not redefine

The file channel uses `unifur-subnext-interop` version 1. Unifur generates the
workspace `contract.json` from its protocol implementation. The deployment
directory is `/srv/m-sda/unifur/interop/`. Local runs take a channel directory
explicitly. [Generated contract](../interop/contract.json)

| Message | Fields | Version |
|---|---|---|
| `ContextPut` | `version`, `id`, `kind`, `text`, `meta` | 1 |
| `ContextQuery` | `version`, `text`, `k`, `field` | 1 |
| `ContextHit` | `version`, `id`, `score`, `text`, `provenance` | 1 |
| `MemoryAppend` | `version`, `payload` | 1 |
| `ChannelRequest` | `version`, `id`, `query` | 1 |
| `ChannelResponse` | `version`, `id`, `hits` | 1 |
| `Provenance` | `source`, `path` | — |

`ContextPut` and `MemoryAppend` are declared by the contract document but not yet
sent by omni: its corpus is built by the indexer, not by a put, and the memory
log belongs to the peer. They are implemented so a message a peer *does* send is
recognised and version-checked rather than reinterpreted by accident.

`omni` adds two messages of its own:

| Message | Fields | Version |
|---|---|---|
| `HookPacket` | `version`, `profile`, `summary`, `episodes`, `signals` | 1 |
| `HookEpisode` | `task_id`, `score`, `status`, `turns`, `transcript` | — |
| `AdaptiveState` | `version`, `failures`, `completed` | 1 |

`AdaptiveState` is the adaptive harness's local state file,
`WORKSPACE/.omni/harness.json`, written by `omni harness` and the terminal
session. No peer reads or writes it. `scripts/verify-deployed-interop.sh` and
`scripts/verify-workspace-context.py` list both messages in
`OMNI_OWN_MESSAGES`, and `omni-verify peer-contract` never asks a peer for
either, so the comparison with Unifur's generated contract skips them.

### File-channel rules

- A request is `<id>.request.json`, an answer is `<id>.response.json`.
- The response `id` **must** equal the request `id`.
- Every write is atomic: full contents to a sibling temp, then `rename(2)`.
- Reads are bounded by a caller-chosen timeout. Expiry is a loud error naming the
  id, the directory and the seconds waited — never an infinite hang.
- Ids may contain only `[A-Za-z0-9-_]`, because an id becomes a file name.
  Certificate: `contract/ids_cannot_escape_the_channel`, with
  `contract/ids_match_the_deployed_alphabet` as its control in the other
  direction.

Run `omni context-respond CHANNEL DCR STORE [BUDGET]` to scan pending requests.
Omni checks the envelope, nested query version, and filename ID before asking
Subnext for its compact evidence. Queries that fail leave their response files
absent. A successful lookup with no evidence publishes an empty hit list.
Replies are published atomically and existing replies are preserved.

From the Omni checkout, run `scripts/verify-cross-repo.sh --workspace --self-test`
with the sibling Subnext and Unifur checkouts available. It regenerates the
contract, compares six shared message shapes with Omni's typed serialization,
and exercises the responder against a temporary Subnext store.
`scripts/verify-cross-repo.sh --strict` runs the live gate described under
[DCR identity](#dcr-identity). Use `--deployed --strict` to audit the
historical machine paths and vendored port.
Run the Unifur exporter from its checkout to regenerate the workspace file.

```bash
cargo run --locked --release --example interop_contract -- ../omni/interop
```

### Two things about `ContextHit` worth knowing before you use it

- `text` is the **rendered ladder line** (`[node_id L2] …`), not the raw
  document.
- `score` is the planner's **utility**, not a similarity.

Recording that here is the difference between a consumer that knows what it is
being handed and one that re-scores garbage.

### The `field` hint is reported, not filtered

`ContextQuery::field` is unifur's taxonomy (`pentest`, `coding`, …). The DCR
store does not own that taxonomy — its documents carry a filesystem `source` —
so the field is recorded in the poll report and not used to filter. An honest
over-retrieval is the better failure.

## The model seam — peregrine

Not a contract in the file sense: an HTTP API, versioned by its own conventions.

`omni` speaks the OpenAI dialect `peregrine-serve` already implements, and the
awkward parts of that dialect are specified as certificates rather than as
comments:

| Field | peregrine's behaviour | Consequence for omni |
|---|---|---|
| `temperature` | defaults to **0.0**, not OpenAI's 1.0 | send 0.0 explicitly |
| `top_k` | applied **before** `top_p` | match the precedence |
| `tool_choice` | only the exact string `"none"` disables | `"required"` is accepted and ignored |
| `model` | selects a route on `--nina-modules` | pass `--model nina/field/general` to pin the general expert or `--model nina/auto` to route by prompt |
| `n`, `stop`, `seed`, `logprobs`, penalties, `response_format`, `stream_options` | ignored | omni must not depend on them |
| `X-Peregrine-Priority` | `high` \| `normal`, two-tier queue | a real knob |
| 503 `overloaded_error` | the peer's own load signal | retryable, with backoff |
| 413 | prompt over `--max-prompt-tokens` | a hard budget error, never retried |

### The event stream

`Peregrine::stream` speaks SSE. The dialect was read out of `peregrine-serve`'s
source rather than from the OpenAI spec, and three of its properties are not what
a client built from the spec would expect:

| | OpenAI | peregrine |
|---|---|---|
| a tool call | fragmented across deltas | **one whole call per delta** (`main.rs:1468`) |
| `usage` on a stream | with `stream_options.include_usage` | **never** — `usage` exists only in the non-streaming body (`main.rs:1252`) |
| a failed generation | an error frame, then the stream ends | **no finish chunk and no `[DONE]`** — the pump task returns (`main.rs:1054`) |

The third is the one that matters. A finished generation and a failed one close
the socket the same way; only the `data: [DONE]` sentinel tells them apart, so
end-of-body is not end-of-turn and the client treats it as an error rather than
as an answer. Both halves are certified in the `peregrine` group — nineteen
certificates, one per failure mode.

`omni_model::Model` is *not* implemented for streaming and is not meant to be:
`chat` returns a completed turn, and a stream has no completed turn to return yet.
`Peregrine::stream` is a second, separately named entry point.

One caveat: `peregrine-serve` has no test asserting a stream's raw bytes — it
asserts against `axum`'s `Sse` type — so the framing (`data: <payload>\n\n` per
event, `:\n\n` per keep-alive) is a property of `axum` 0.7.9 as much as of
peregrine. The client implements the event-stream rules rather than only what
`axum` emits, and the certificates pin those rules.

Two of peregrine's own environment knobs change token values and therefore belong
in any reward fingerprint: `COLI_KV_DTYPE`, `COLI_ACT_F32`,
`COLI_GPU_DENSE`, `COLI_GPU_DENSE_LAYERS`, `COLI_DSA`, `COLI_ROUTE_MIN_SHARE`,
plus `COLI_RLM` and `COLI_MLA_ABSORB`. Everything else it documents as
performance-only, and performance-only knobs do not belong in an identity.

**omni links no peregrine crate.** Compatibility is at the protocol layer. A
path dependency on a workspace you do not build with would make the harness
unbuildable anywhere peregrine is not present, to buy a type alias.

## The native Nina route

`omni model nina --binary P --tokenizer P --generator P` reads one UTF-8
question from stdin. When given `--dcr P --context-store P`, it calls Subnext's
`context-read` over stdin and validates each returned `ContextHit` at version 1.
It passes the available evidence bytes in `DCR_EVIDENCE_BYTES` and packs whole
JSON evidence strings within the generator's recorded `prompt_len`. The full
question stays in the prompt. A missing or malformed store response is an
error. An empty working set preserves the native pilot template.

Omni sends the active prompt through stdin to `dblocks ncm generate --json`
and returns the answer, supplied byte count, evidence IDs, and measured NCM
level and trunk evaluations. Subnext owns durable memory. Nina performs its
trained latent vector updates and geometric scoring within each level.
The request is read-only and the route returns text. The direct route uses
native `.mpk` codec and generator files with their state sidecars.
Use `--backend wgpu --device discrete:0` with a WGPU-capable Unifur build
to run that same request on an accelerator.

The Unifur worker records the generator's codec digest and keeps the
checkpoint and optimizer sidecars with the run. Transfer the matching pair
from one run to Omni. Subnext's storage and retrieval budget is independent
of the accelerator budget for training the model.
[Worker dispatch and checkpoints](https://github.com/s-b-repo/unifur/blob/main/docs/Training-Guide.md#dispatch-a-worker)

`--decode-policy P` passes a native JSON policy to the generator. Use
`--compare-decode-policy P` to replay that policy and the greedy control
against the same checkpoint and evidence. The response adds the candidate
report and its text agreement with the control. The greedy answer remains
the primary response of the comparison. The policy can budget level calls,
drafts, particles and probes, and the runner includes the measured work.

For a compatible target and separately trained DFlash draft, Omni can call
the enabled inference server through its existing OpenAI-compatible client.
The server owns the acceptance algorithm and draft metrics.
[Reference pair](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash)

### Expert-module stores

`omni model nina --binary DBLOCKS --modules STORE` serves a Unifur
expert-module store instead of a single generator. The store's
`manifest.json` indexes the base and every expert file with its own sha256.
Omni reads it, builds the store identity below, and adds the Subnext working
set exactly as the native route does when `--dcr` and `--context-store` are
given. It then runs `dblocks nina chat --json --no-context --modules=STORE
--root=DIR --domain=… --max-new-tokens=N --prompt=…` and lets Unifur select
and compose the base and expert.

- `--domain` is `auto` (default) or a list of `box/key` names in lowercase
  letters, digits, `_` and `-`, such as `coding/rust` or
  `coding/js_ts,cybersecurity/web_security`. An explicit list wins over
  classification.
- `--domain-file` passes up to eight workspace file names (1 to 512 bytes, no
  control characters) as routing hints. Omni does not read these files.
- `--route-threshold P` (`0` to `1`) is forwarded to Unifur. Below it the base
  serves alone.
- `--max-new-tokens N` (1 to 1024, default 64) and the byte prompt must fit in
  the store's `student_config.context` window. The prompt width is the window
  minus `N + 1`.
- `--nina-root DIR` is Unifur's working directory. It defaults to
  `omni-nina-modules` in the system temporary directory.
- The single-checkpoint flags (`--generator`, `--tokenizer`,
  `--decode-policy`, `--compare-decode-policy`, `--backend`) are refused with
  `--modules`. The module flags are refused without it.

Unifur must answer with schema `nina-chat/1`, a text `answer` and a
`served_by` object. Omni compares `served_by.manifest_sha256` with the digest
it checked before serving. A different manifest is refused as a store that
changed between the pin check and serving. The response carries
`generation`, `context` (retrieval requested, hit count, used IDs, prefix
bytes), `served_by` and `store_identity`.

The store identity is a `BackendIdentity`, so a route can pin a store like any
other backend:

| Field | Value |
|---|---|
| `model_digest` | sha256 of `manifest.json`; any change to the store changes it |
| `config_digest` | canonical digest of the base `student_config` |
| `tokenizer_digest` | absent |
| `context_len` | `student_config.context` |
| `profile` | `runtime: unifur-modules`, `layout: minimal`, `domain`, `modules.base_digest`, and one `modules.expert.<contract_domain>` digest per stored expert |

`--registry R --route NAME` checks that pin before the question is read.
Each profile entry the pin names must match; a pin can therefore name only
the experts it relies on.
The served answer then gets the same `route` attribution and opt-in
abstention as the native route.

`omni-model-peregrine` reaches the same stores through
`peregrine-serve --nina-modules`. `nina_request` builds a request for a
`nina/auto` or `nina/BOX/KEY` model and adds the optional `domain` and
`domain_files` extension fields. `DomainHint` keeps the four workspace files
most recently touched, newest first. `Compatible::with_domain_hint` sends the
hint only to the Peregrine provider; an empty hint leaves the request
byte-identical. `Peregrine::send_with_body` returns the whole response body
and `nina_provenance` reads its `nina_modules` serving record. The client no
longer follows redirects. `omni tui --domain` uses this path.

The end-to-end test `crates/omni-model-peregrine/tests/nina_modules_e2e.rs`
builds a fixture store with `dblocks student fixture-store`, starts
`peregrine-serve` on loopback, and checks which expert served for explicit,
auto-detected, file-hinted and below-threshold requests. It runs only when
`OMNI_NINA_E2E_DBLOCKS` and `OMNI_NINA_E2E_PEREGRINE` name built binaries.
Without them it reports on stderr that it did not run, and passes.

### DCR identity

Build the `dcr` binary from the Subnext checkout beside Omni. Run
`scripts/verify-cross-repo.sh --strict` with Subnext, Unifur and Peregrine as
sibling checkouts and their cited Git revisions available. The script runs the
live Nina route on CPU and validates Unifur's emitted file-channel manifest.
For an existing file-channel deployment, pass `--deployed-contract PATH`
to check its manifest against the same parser.

Use `omni context-respond CHANNEL DCR STORE [BUDGET]` to answer pending
file-channel requests from a scoped Subnext store. The command validates the
request versions and filenames, caps each response at the requested hit
count, and publishes each response once. Repeated invocations can pick up
new requests without rewriting existing responses.

Omni links the sibling Subnext checkout for its DCR working set. The file
responder reads the specified Subnext store through the compact CLI.
Peregrine's `COLI_CTX=1` plane is per-request and stateless. Omni's working
set is per-session and uses its own store.

## The harness-edit seam — Harness-R1

omni adopts the idea and the discipline, not the benchmark bindings.

The loop:

```text
frozen target rollout
  -> batch failure packet            (omni_core::HookPacket)
  -> harness engineer                (a Model impl; not yet trained)
  <think>...</think><patch>...</patch>
  -> parse, validate, sandbox the hooks
  -> rerun the same target on the same task identities
  -> reward = patched metric - baseline metric
```

Four properties carried across from Harness-R1, all of which are the point:

1. **Rewards come from reruns, not a judge.** A patch that validates but does
   nothing scores zero, because the score is a difference of measured reruns.
2. **Task identity is pinned by content.** `omni_core::content_id`, never a
   position. Matching integer indices is not proof of a paired comparison.
3. **An invalid patch is a no-patch, and an environment failure is a missing
   evaluation.** Different outcomes, reported differently, never conflated and
   never retried until green.
4. **The failure packet carries deterministic signals, not model-authored labels.**
   If a debugger model graded the failures, the reward would be measuring the
   grader.

The one place omni improves on the source: Harness-R1 pins WebShop's `goal_seed`
and manifest hashes but has no equivalent list of knobs that change token values.
omni folds the resolved knob set into the identity hash, because a "matched
baseline" that differs in one field while sharing an identity is worse than an
unmatched one — it looks paired.

### Scripted rollouts

`omni rollout --out rollout.json` evaluates the built-in patch against the
demo. `--tasks-file PATH` accepts a local JSON fixture with `version: 1` and a
`tasks` array. Each task has `input` text and an ordered `steps` array. Each
step specifies a `tool`, a finite `credit`, and optional `fallback` and
`requires` action names. A task has six turns to complete. The gate evaluates
every attempted action, including a fallback. Exact duplicates are refused.
Task IDs include the input, ordered steps, runner version, and turn budget.
Records written before playbook identity pinning remain readable with their
original IDs.

Pass `--patch-file PATH` or `--patch-stdin` for a declarative JSON patch.
The optional `--packet-out PATH` saves the versioned baseline failure packet.
It counts `loop` and `aborted` episodes as `status:loop` and `status:aborted`.
`--graph-out PATH` saves the patched arm's decisions. Primary actions appear
even when queued and fallbacks appear when attempted. Blocked nodes carry the
gate's reason. Each output is written atomically. Keep output paths distinct
from each other and from your inputs.

A refused patch writes a record with `installed: false`, zero matched tasks,
and a refusal reason. It leaves the graph path untouched and exits with
status 1. Status 0 means the patch installed and the requested outputs were
written. Use the reward and matched count to assess its effect. Status 2
indicates invalid CLI arguments.

| Hook | Available matchers | Effects |
| --- | --- | --- |
| `on_init` | `always`, `signal_at_least` | `remember`, `annotate` |
| `make_pre_hint` | `always`, `signal_at_least` | `inject_hint` |
| `on_before_action` | `always`, `status_equals` and `transcript_contains` on the tool name | `deny` |
| `on_post_step` | `always`, `status_equals`, `transcript_contains`, `turns_at_least` on the current episode | `remember`, `annotate`, `abort` |

Post-step hooks see every turn. The status is `running` after progress with
more turns and steps remaining, `loop` on a stall or when the budget runs out,
and `done` on completion. An abort ends the episode as `aborted`. The scripted
agent runs the pre-hint hook and uses its fixed playbook for actions.

## Route qualification and attribution

Three questions stay separate. `omni-eval::route` owns all three.

1. Transport and provenance. The backend's identity must match the route
   pin before anything is served: model digest, config digest, tokenizer
   digest, context length and every pinned inference knob. A mismatch is a
   loud error, because an incompatible serving route otherwise looks like
   bad weights.
2. Capability. A route is `qualified` only when functional held-out
   evidence clears its declared floor. The evidence must cover the pinned
   checkpoint, come from the provider that answers on the route, and use
   the floor's metric. Training markers, completion losses, smoke runs and
   dev-selection scores never qualify a route. Every other route is
   `research-demo`.
3. Attribution. Every routed answer records the route, its effective
   designation and the reasons for it. It also records the model digest,
   the inference profile, the answering provider (`raw_model`,
   `exact_solver`, `assisted_reference` or `fallback`), any fallback taken,
   the backend confidence and the abstention state.

The registry is a JSON file with `version: 1`. A missing version or any other
value is refused. Digests are `sha256:<hex>`. Bare 64-character hex is also
accepted, which matches the review digests that other pipelines record.

```json
{"version": 1, "routes": [{
  "name": "nina", "provider": "raw_model", "designation": "research-demo",
  "pin": {"model_digest": "sha256:…", "config_digest": "sha256:…", "tokenizer_digest": "sha256:…",
          "context_len": 256, "profile": {"decode": "greedy-t0", "backend": "default"}},
  "floor": {"metric": "exact-through-eos", "min_accuracy": 0.5, "min_cases": 500},
  "evidence": {"kind": "functional_heldout", "metric": "exact-through-eos", "dataset_digest": "sha256:…",
               "model_digest": "sha256:…", "provider": "raw_model",
               "outcomes": {"correct": 41, "wrong": 1286, "abstained": 0, "error": 0, "unsupported": 0}},
  "abstain": {"threshold": 0.62, "tuned_on": "sha256:<dev set>", "target_risk": 0.1}
}]}
```

`omni model nina … --registry R --route NAME` checks the pin, then serves and
adds a `route` block to the response. Without both flags, the output stays
byte-for-byte unchanged. An answer below the route's opt-in abstain threshold
moves to `withheld_generation`, and `generation` becomes `null`. If the backend
reports no score, the abstention state is `unavailable`. A missing score is
never invented.

`omni route eval` writes a `Scorecard` with `version: 1`. Every sampled ID has
exactly one outcome: `correct`, `wrong`, `abstained`, `error` or `unsupported`.
Every ID also names its provider. Provider, domain and macro tallies are
recomputed from the rows on every read. A file whose summary disagrees with its
rows is refused. No field merges providers. Abstain thresholds are tuned on a
dev scorecard (`omni route tune`). Each threshold records its dev digest and is
refused on that set. `omni route fallback-plan` chooses a lexical fallback per
domain on dev.

`omni-loop::lifecycle` stores `running`, `complete`, `failed` or `interrupted`
with a heartbeat and the last durable step. A reader derives `stale` from its
own policy and never writes it. A `running` record whose owner process is gone
is shown as `interrupted`. Use `omni lifecycle PATH` to read the derived state.
`omni route eval --lifecycle PATH` keeps the heartbeat.

`omni readiness` keeps four signals separate: syntax (`cargo check`),
behaviour (`cargo test` over the workspace's own tests), review and human
approval. Both cargo runs execute in the bubblewrap snapshot. Code is ready only
when all four pass. A compile or link failure means behaviour was not
measured. It does not count as a failing test.

`omni tui --audit-refusals` adds refused, unapprovable and declined actions to
`.omni/actions.jsonl` with the gate kind and reason. Without the flag, existing
audit files keep their shape.

## What is not true yet

Stated plainly because rule 10 requires it. Items **crossed off** have had
their absence named and the absence removed; they stay listed with what is
true now, because moving them silently out of the list would make a reader
of a cached copy think they were never claimed.

- ~~**No Peregrine server has been exercised.**~~ On 2026-12-19 the
  blocking client completed requests against a local
  `peregrine-serve --nina-modules` server using the Unifur decoder. The
  updated server accepts the default smoke request without a model.
  Older Nina servers may return HTTP 422 unless the caller specifies
  `--model nina/auto`. Use `--prompt` to send a custom message with
  `--complete`. A successful call establishes transport compatibility.
  Score the reply separately and record the token limit and finish reason.
  The independent shim check remains in `scripts/verify-live-mesh.sh`.
- ~~**The event stream is read, not consumed.**~~ **Closed.**
  `omni model peregrine --stream` wires `Peregrine::stream` end-to-end:
  manual iteration, delta-at-a-time stdout, server-error and
  finish-reason chunks reported, `collect()` called after exhaustion for
  the matched usage. A streaming request to the current shim returns
  `HTTP 400 stream_unsupported`, which the client classifies into
  `Error::Format` and `retryable: false` — the correct "server declined"
  report, not a bug. A real stream-capable backend hits the same code
  path through the other branch.
- ~~**No live integration test runs in CI.**~~ **Closed.**
  `scripts/verify-live-mesh.sh` is that live gate: one command, non-zero
  on failure, four grep-reducible markers, tears down its own subprocess
  and tempdir. Not yet added to AGENTS.md's standing gate list — a
  review conversation, not a bookkeeping one.
- **Route records are now certified by `omni verify`.** `RouteRegistry`,
  `Scorecard` and `RunLifecycle` have six exact round-trip, missing/wrong-version,
  and tampered-summary certificates in `omni-verify`'s `records` group. Omni
  serves the native `nina` route and expert-module stores (`--modules`). The
  `nina-assisted`, `nina-chat` and other suite routes are served elsewhere and
  do not yet read this registry.
- **The module-store end-to-end test is opt-in.** `nina_modules_e2e` needs
  `dblocks` and `peregrine-serve` binaries built from the sibling checkouts.
  `cargo test --workspace` without them reports on stderr that the test did
  not run and counts it as passed. Expert selection quality is Unifur's
  claim; Omni checks only which store and expert served.
- **There is no trained harness engineer model.** `HookPacket` exists and is
  tested; `AdaptiveHarness` produces deterministic fixed-vocabulary declarative
  patches from typed episode statuses without copying untrusted text. A learned
  patch generator model does not exist yet.
- ~~**Rollout rewards only come from scripted evaluations.**~~ **Partially closed.**
  `omni-loop::rollout` still hosts the scripted playbook demo, and
  `omni-loop::live_rollout` now drives any `omni_model::Model` through multi-turn
  tool-call episodes (`Gate` checks, error feedback, repetition ceilings,
  content-derived task identities, and `AdaptiveHarness` paired rerun-delta
  rewards). Live verification against a capable external server still requires
  a running tool-capable model endpoint.
- ~~**`omni-model-unifur` will not work.**~~ **Partially closed.**
  Code side: with `--features dblocks`, `Dblocks` implements
  `omni_model::Model` by shelling out to a built `dblocks lm generate`
  binary; 10 unit tests pass (render_prompt, fence parser, argv
  pinning, deterministic-at-zero tracking, missing-binary and
  missing-checkpoint refusals). CLI side: `omni model unifur` mirrors
  `omni model peregrine`'s show-request → probe → `--complete` shape.
  Still not true: unifur ships no agent-capable checkpoint of its own.
  The toy at `nina-data/tiny-model/lm-12f979ad92611014.mpk` works for
  smoke-testing the transport but produces noise — exactly what an
  8-step training run produces. The `nina chat` backend variant
  (routing in the loop) waits on a local registry.
- **The subnext responder is uncommitted** in
  `/home/cortix/Downloads/subnext` (`?? src/interop.rs`). omni links
  `dcr` at a revision; if that file is not yet in the canonical tree,
  the channel has no server and every `ContextQuery` times out.
- ~~**The graph and the loop shape records, nothing records yet.**~~
  **Closed.**
  Loop half: `omni-loop::RolloutRecord` serializes a `PatchVerdict`
  with the baseline `Batch`, `Reward`, `patched` `Batch` and episode
  summaries under `version: 1`; written atomically; read refuses any
  `version` that is not this build's (including missing).
  Graph half: `omni-graph::GraphSnapshot` mirrors the same discipline
  for the typed node graph — version-gated read, mirror counts for
  `node_count`/`edge_count`/`last_round` that are checked against the
  embedded graph body (so a silent `BTreeMap` truncation on replay is
  caught at read time, not hours later as a drift). `omni rollout
  --graph-out <path>` writes the patched arm's decisions. The demo with
  its built-in patch has two assets, six primary actions, and two
  attempted fallbacks, with a `Requires` edge per action.
  What is *still* not true: the graph writer parses transcripts
  post-hoc rather than observing hook calls directly. A richer writer
  is the obvious follow-up.
- ~~**No reward has been computed.**~~ **Closed.**
  `omni rollout` computes a reward on every invocation and writes it
  into the record (`matched`, `delta`, `skipped_for_env`,
  `unpaired_baseline`, `unpaired_patched`). The demo delta is a stable
  `+1.0` because the built-in patch closes the trap on both demo tasks
  (`reward: matched=2 delta=1.0000` on every run).

## Research-backed improvements

Subnext now ships research-backed modules for context assembly, eviction, unified scheduling, durability, and authorization. See `/home/cortix/Downloads/inc/subnext/docs/research-improvements.md`.
