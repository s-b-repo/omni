#!/usr/bin/env bash
# verify-cross-repo.sh — Omni's cross-repository gate.
#
# Usage:
#   verify-cross-repo.sh [--strict] [--self-test] [--quiet] [--ledger-only]
#                        [--deployed-contract PATH]
#       The live interface gate (scripts/verify_cross_repo.py). It uses the
#       sibling Subnext, Unifur and Peregrine checkouts, resolves the pinned
#       ledger citations, checks Unifur's emitted manifest against Omni's wire
#       types and runs the real Subnext and Nina CLI route.
#   verify-cross-repo.sh --workspace [--self-test] [--quiet]
#       The checked-in workspace contract (scripts/verify-workspace-context.py):
#       interop/contract.json against Unifur's exporter, `omni contract --json`
#       against it, and the real responder's rejection and replay behaviour on a
#       Subnext store. It always fails on a finding; --strict is accepted.
#   verify-cross-repo.sh --legacy-interop|--deployed [--strict] [--self-test] [--quiet]
#       The deployed-path and vendored-port audit
#       (scripts/verify-deployed-interop.sh).
set -euo pipefail
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode=live
args=()
for arg in "$@"; do
    case "$arg" in
        --legacy-interop|--deployed) next=deployed ;;
        --workspace) next=workspace ;;
        *) args+=("$arg"); continue ;;
    esac
    if [[ "$mode" != live && "$mode" != "$next" ]]; then
        echo "verify-cross-repo: choose one of --workspace and --deployed" >&2
        exit 2
    fi
    mode="$next"
done
case "$mode" in
    deployed)
        exec "$scripts/verify-deployed-interop.sh" ${args[@]+"${args[@]}"}
        ;;
    workspace)
        workspace=(--root "$scripts/..")
        for arg in ${args[@]+"${args[@]}"}; do
            [[ "$arg" == --strict ]] || workspace+=("$arg")
        done
        exec python3 "$scripts/verify-workspace-context.py" "${workspace[@]}"
        ;;
esac
exec python3 "$scripts/verify_cross_repo.py" ${args[@]+"${args[@]}"}
