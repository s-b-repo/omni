# omni

Agent harness whose runtime is itself editable.

## Evaluate a harness patch

Run from the Omni checkout with Subnext checked out beside it.

```sh
cargo run --locked -p omni -- rollout \
  --out rollout.json --packet-out failures.json --graph-out graph.json
```

The demo pairs two tasks and recovers one point per task. The rollout record
contains the paired scores and patch verdict. The failure packet contains
baseline transcripts and signals. The graph records gate refusals, completed
actions, and queued actions.

Save a task fixture as `tasks.json` and a patch as `patch.json` to try your
own scripted comparison.

```json
{
  "version": 1,
  "tasks": [{
    "input": "Reconcile the daily ledger",
    "steps": [
      {"tool": "read_state", "credit": 1},
      {"tool": "purge_cache", "credit": 1, "fallback": "keep_cache"},
      {"tool": "reconcile", "credit": 1, "requires": "keep_cache"}
    ]
  }]
}
```

```json
{
  "version": 1,
  "name": "keep-reconciliation-state",
  "rules": [{
    "at": "on_before_action",
    "when": {"kind": "status_equals", "status": "purge_cache"},
    "effect": {"kind": "deny", "reason": "Keep the state needed for reconciliation"}
  }]
}
```

```sh
cargo run --locked -p omni -- rollout \
  --tasks-file tasks.json --patch-file patch.json --out rollout.json
```

A task gets up to six turns. Each step earns its credit when either its main
action or its fallback runs. A fallback is tried after the gate refuses the
main action. `requires` names an action that must have completed earlier in
the same task. Actions are simulated. The comparison measures the scripted
playbook.

Use `omni rollout --help` for all options. A refused patch still writes the
record and exits with status 1. [Rollout contract](docs/CONTRACT.md#the-harness-edit-seam--harness-r1)

## Nina inference with external context

`omni model nina` reads one question on stdin, obtains a bounded working set
from Subnext when configured, and uses Unifur's native NCM runtime for the
answer. The native generator retains its geometric and latent refinement.
The response includes the evidence IDs, prefix size, and actual level and
trunk call counts. [Contract](docs/CONTRACT.md#the-native-nina-route)

Use `--compare-decode-policy` to run a decode policy and its greedy control
with the same Subnext evidence. The result includes both reports and their
text agreement.

Unifur runs the codec and generator training workers and tracks their
compute, corpus, and checkpoint budgets. Omni uses the matching trained
artifacts for inference. [Nina worker guide](https://github.com/s-b-repo/unifur/blob/main/docs/Training-Guide.md#native-nina-workers)

## Nina expert-module stores

`omni model nina --binary DBLOCKS --modules STORE` serves a Unifur
expert-module store: the base model plus the expert that the domain selects.
Omni reads the store's `manifest.json`, adds the same optional Subnext working
set as the native route, and calls `dblocks nina chat --modules --json`.

```sh
echo "Why does this borrow fail?" | omni model nina \
  --binary path/to/dblocks --modules path/to/store --domain coding/rust
```

- `--domain auto` (the default) lets Unifur classify the question. An explicit
  `BOX/KEY[,BOX/KEY…]` list (lowercase, for example `coding/rust`) wins over
  classification.
- `--domain-file PATH` (up to eight) names workspace files as routing hints.
  `--route-threshold P` in `[0, 1]` sets the confidence below which the base
  serves alone. `--max-new-tokens N` (1 to 1024, default 64) must leave room
  in the store's context window. `--nina-root DIR` sets Unifur's working
  directory (default: a temporary `omni-nina-modules` directory).
- The response names the store and expert that served (`served_by`) and the
  store identity that was checked. An answer whose served manifest digest
  differs from the checked one is refused.
- `--registry R --route NAME` checks the store against the route pin before
  serving: the manifest digest, the config digest and any base or expert
  digests the pin names.
  [Module-store contract](docs/CONTRACT.md#expert-module-stores)

`--generator`, `--tokenizer`, `--decode-policy`, `--compare-decode-policy` and
`--backend` do not apply with `--modules`. This path needs Unifur's
`dblocks nina chat --modules` and a module store built by Unifur.

## Terminal agent

`omni tui --provider NAME --model MODEL [--workspace PATH]` runs a
line-oriented coding session with bounded tool rounds. `omni providers` lists
the presets (`peregrine`, `ollama`, hosted OpenAI-compatible services and
`custom`) and the environment variable each one reads its key from. A custom
provider needs `--url`. Remote endpoints must use HTTPS. Omni never falls back
to another provider.

The session can list and read workspace files, check spelling, audit code and
inspect project manifests. Edits, file creation, decoding and sandboxed Rust
checks run only after you type `approve CALL_ID` in a real terminal. Piped
sessions decline every approval. No shell tool is installed. Rust checks need
Linux bubblewrap, `prlimit`, `timeout` and a cached toolchain, and have no
unsandboxed fallback. Session feedback, the audit log, the stop marker and
exported candidates live under `WORKSPACE/.omni/`. Create `.omni/STOP` from
another terminal to stop further dispatch.

With `--provider peregrine` and a `nina/…` model (a Peregrine server started
with `--nina-modules`), every request carries `--domain` and the workspace
files the agent last touched as routing hints. Other providers never receive
these fields. Run `omni tui --help` for the slash commands and limits.

## Offline review and harness candidates

These commands do not contact a model provider.

- `omni audit [--workspace PATH] [--path RELATIVE_PATH] [--json]` reviews
  bounded source text for panicking extraction, ignored errors, silent
  exceptions, destructive commands and encoded content. The checks are lexical
  heuristics. It exits 1 on findings, skipped inputs or zero scanned files.
- `omni harness [--workspace PATH] [--packet PATH] [--patch-out PATH]` imports
  failure statuses from a `HookPacket`, updates the adaptive state in
  `.omni/harness.json`, and can export a validated declarative patch. An
  exported candidate is unmeasured. Score it with `omni rollout` before
  crediting an improvement.

## Route qualification

`omni route` (`list`, `check`, `pin`, `eval`, `reconcile`, `tune`,
`fallback-plan`) keeps a versioned route registry, checks backend pins and
writes per-case scorecards. `omni lifecycle PATH` reads a run's derived state.
`omni readiness` reports syntax, behaviour, review and approval as four
separate signals from a sandboxed `cargo check` and `cargo test`. `omni help`
does not list these three commands yet. Each has its own `--help`.
[Contract](docs/CONTRACT.md#route-qualification-and-attribution)

## Related repositories

- subnext (context runtime): https://github.com/s-b-repo/subnext
- unifur (diffusion training): https://github.com/s-b-repo/unifur
- peregrine (MoE inference): https://github.com/s-b-repo/peregrine

## Research-backed improvements

See [Subnext's research-backed improvements](https://github.com/s-b-repo/subnext/blob/main/docs/research-improvements.md).
