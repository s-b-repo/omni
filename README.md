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

## Related repositories

- subnext (context runtime): https://github.com/s-b-repo/subnext
- unifur (diffusion training): https://github.com/s-b-repo/unifur
- peregrine (MoE inference): https://github.com/s-b-repo/peregrine

## Research-backed improvements

See [Subnext's research-backed improvements](https://github.com/s-b-repo/subnext/blob/main/docs/research-improvements.md).
