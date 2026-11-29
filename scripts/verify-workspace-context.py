#!/usr/bin/env python3
"""Verify the checked-in workspace responder against a Unifur-generated contract."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib


def run(args, success=True):
    report = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if (report.returncode == 0) != success:
        raise RuntimeError(f"{args[0]} {args[1]} exited {report.returncode}\n{report.stdout}{report.stderr}")
    return report


OMNI_OWN_MESSAGES = {"HookPacket", "AdaptiveState"}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def check_shapes(schema, local):
    ensure(schema["version"] == 1, "Contract document must use version 1")
    ensure(schema["protocol"] == local["protocol"], "Unifur and Omni disagree on the protocol")
    for field in ("request_suffix", "response_suffix"):
        ensure(schema["channel"][field] == local[field], f"Unifur and Omni disagree on {field}")
    specs = {item["name"]: item for item in schema["messages"]}
    # Omni's own messages (see OMNI_OWN_MESSAGES in verify-deployed-interop.sh): HookPacket, and
    # AdaptiveState, the adaptive harness's local state file; unifur never exchanges either.
    expected = {item["name"]: item for item in local["messages"] if item["name"] not in OMNI_OWN_MESSAGES}
    ensure(len(specs) == len(schema["messages"]) and specs.keys() == expected.keys(),
           "Unifur and Omni disagree on the shared message list")
    for name, item in specs.items():
        ensure(item["version"] == expected[name]["version"] == 1, f"{name} version drift")
        ensure(sorted(item["fields"]) == sorted(expected[name]["fields"]), f"{name} field drift")
    return specs


def verify(omni, dcr, exporter, contract, self_test):
    run([omni, "verify", "--group", "contract"])
    with tempfile.TemporaryDirectory(prefix="omni-context-workspace-") as directory:
        root = Path(directory)
        channel = root / "channel"
        run([exporter, channel])
        generated = (channel / "contract.json").read_bytes()
        ensure(contract.read_bytes() == generated, "The workspace contract differs from the Unifur exporter")
        schema = json.loads(generated)
        local = json.loads(run([omni, "contract", "--json"]).stdout)
        specs = check_shapes(schema, local)
        if self_test:
            broken = json.loads(generated)
            broken["messages"][0]["fields"].append("unexpected")
            try:
                check_shapes(broken, local)
            except ValueError as error:
                ensure("field drift" in str(error), f"Wrong failure for planted field drift: {error}")
            else:
                raise ValueError("The gate accepted a planted schema change")
        source = root / "evidence.txt"
        source.write_text("The archive parcel code is ZX-17.", encoding="utf-8")
        store = root / "memory.json"
        run([dcr, "ingest", "--store", store, source])
        before = store.read_bytes()

        def write_request(filename_id, request_id, text, version=1, nested=1):
            path = channel / (filename_id + schema["channel"]["request_suffix"])
            body = {
                "id": request_id, "version": version,
                "query": {"version": nested, "text": text, "k": 1, "field": ""},
            }
            ensure(set(body) == {"version", *specs["ChannelRequest"]["fields"]}, "Request fixture field drift")
            ensure(set(body["query"]) == {"version", *specs["ContextQuery"]["fields"]}, "Query fixture field drift")
            path.write_text(json.dumps(body), encoding="utf-8")
            return path

        def response(request_id):
            return channel / (request_id + schema["channel"]["response_suffix"])

        trace = [omni, "context-respond", channel, dcr, store, "24"]
        write_request("answer", "answer", "What is the archive parcel code?")
        wrong = write_request("wrong-version", "wrong-version", "Parcel code?", nested=2)
        mismatch = write_request("wrong-id", "other-id", "Parcel code?")
        write_request("absent", "absent", "Describe lunar geology")
        report = run(trace, success=False)
        ensure("ContextQuery" in report.stderr and "filename id" in report.stderr,
               "The responder did not report the invalid version and mismatched ID")
        ensure(not response("wrong-version").exists() and not response("wrong-id").exists(),
               "The responder answered an invalid request")
        original = response("answer").read_bytes()
        answer = json.loads(original)
        ensure(set(answer) == {"version", *specs["ChannelResponse"]["fields"]}, "Reply envelope field drift")
        ensure(answer["version"] == 1 and answer["id"] == "answer" and len(answer["hits"]) == 1,
               "Unexpected response version, ID, or hit count")
        hit = answer["hits"][0]
        ensure(set(hit) == {"version", *specs["ContextHit"]["fields"]}, "Subnext hit field drift")
        ensure(hit["version"] == 1 and "ZX-17" in hit["text"] and hit["provenance"]["path"],
               "Subnext returned no verified evidence for the known answer")
        ensure(json.loads(response("absent").read_bytes())["hits"] == [], "Unrelated query returned evidence")
        wrong.unlink()
        mismatch.unlink()
        replay = run(trace)
        ensure("Published 0" in replay.stdout and response("answer").read_bytes() == original,
               "A repeated scan changed an existing response")
        ensure(store.read_bytes() == before, "The responder changed the input store")


def build(root, checkout, profile, selector, name):
    repository = root if checkout == "omni" else root.parent / checkout
    target = Path(os.environ.get(f"VCX_WORKSPACE_{checkout.upper()}_TARGET", repository / "target")).resolve()
    command = ["cargo", "build", "--locked", "--manifest-path", repository / "Cargo.toml",
               "--target-dir", target, selector, name]
    if profile == "release":
        command.append("--release")
    subprocess.run(command, cwd=repository, check=True)
    return target / profile / ("examples" if selector == "--example" else "") / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / "crates/omni-ctx/Cargo.toml"
    try:
        declared = tomllib.loads(manifest.read_text())["dependencies"]["dcr"]["path"]
        ensure((manifest.parent / declared).resolve() == root.parent / "subnext",
               "Omni's DCR dependency does not point to the workspace Subnext checkout")
        contract = root / "interop/contract.json"
        ensure(contract.is_file(), f"Missing workspace contract {contract}")
        omni = build(root, "omni", "debug", "--bin", "omni")
        dcr = build(root, "subnext", "release", "--bin", "dcr")
        exporter = build(root, "unifur", "release", "--example", "interop_contract")
        verify(omni, dcr, exporter, contract, args.self_test)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"verify-cross-repo: {error}", file=sys.stderr)
        return 1
    if not args.quiet:
        print("CROSS-REPO OK (workspace contract, Subnext evidence, rejection and replay)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
