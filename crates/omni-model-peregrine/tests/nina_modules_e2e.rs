//! End to end: a Nina expert-module store served by `peregrine-serve
//! --nina-modules`, called through this crate's client.
//!
//! The test builds a tiny fixture store with Unifur (`dblocks student
//! fixture-store`: fresh seeded weights, no multi-GB checkpoint), starts
//! `peregrine-serve` on 127.0.0.1 with it, and sends requests for an explicit
//! expert, an auto-detected one (from a code fence and from a workspace-file
//! hint), an explicit `domain` field, and a prompt below the routing
//! threshold. It asserts which expert served and that the provenance names
//! the store's manifest digest and the expert's digest.
//!
//! It needs two binaries built from the sibling repositories:
//!
//! ```text
//! OMNI_NINA_E2E_DBLOCKS=/path/to/dblocks \
//! OMNI_NINA_E2E_PEREGRINE=/path/to/peregrine-serve \
//!   cargo test -p omni-model-peregrine --test nina_modules_e2e -- --nocapture
//! ```
//!
//! Without them it prints that it did not run and passes, so `cargo test
//! --workspace` stays usable on a machine without the other repositories.
//! A run that did not happen is reported as such on stderr, never as a
//! result.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use omni_core::{Error, sha256_digest};
use omni_model::{ChatRequest, Message};
use omni_model_peregrine::{Config, HintState, Peregrine, nina_provenance, nina_request};
use serde_json::Value;

/// Kills the server when the test ends, however it ends.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(error) = self.0.kill() {
            omni_core::note_advisory("stopping the e2e peregrine-serve", &Error::from(error));
        }
        if let Err(error) = self.0.wait() {
            omni_core::note_advisory("reaping the e2e peregrine-serve", &Error::from(error));
        }
    }
}

fn binary(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from).filter(|path| path.is_file())
}

fn free_port() -> Result<u16, Error> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn run(program: &Path, args: &[&str]) -> Result<String, Error> {
    let output = Command::new(program).args(args).output()?;
    if !output.status.success() {
        return Err(Error::Format(format!(
            "{} {args:?} exited {}: {}",
            program.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// One request; returns the assistant text and the `nina_modules` record.
fn ask(client: &Peregrine, config: &Config, model: &str, prompt: &str, hint: &HintState) -> Result<(String, Value), Error> {
    let messages = [Message::user(prompt)];
    let request = ChatRequest { model: Some(model), max_tokens: 4, ..ChatRequest::new(&messages) };
    let wire = nina_request(config, &request, hint)?;
    let (reply, body) = client.send_with_body(&wire)?;
    let text = match reply.message {
        Message::Assistant { content, .. } => content.unwrap_or_default(),
        _ => String::new(),
    };
    let provenance = nina_provenance(&body)
        .cloned()
        .ok_or_else(|| Error::Format(format!("the reply carries no nina_modules record: {body}")))?;
    Ok((text, provenance))
}

fn served_domains(provenance: &Value) -> Vec<String> {
    provenance["experts"]
        .as_array()
        .map(|experts| experts.iter().filter_map(|e| e["contract_domain"].as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

#[test]
fn a_module_store_serves_the_selected_expert_through_peregrine() -> Result<(), Error> {
    let (Some(dblocks), Some(peregrine)) = (binary("OMNI_NINA_E2E_DBLOCKS"), binary("OMNI_NINA_E2E_PEREGRINE")) else {
        eprintln!(
            "nina_modules_e2e: NOT RUN. Set OMNI_NINA_E2E_DBLOCKS and OMNI_NINA_E2E_PEREGRINE to the built \
             dblocks and peregrine-serve binaries to run it."
        );
        return Ok(());
    };
    let dir = std::env::temp_dir().join(format!("omni-nina-modules-e2e-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    let store = dir.join("store");
    let store_arg = store.to_string_lossy().into_owned();
    run(&dblocks, &[
        "student", "fixture-store", "--out", &store_arg,
        "--domains", "coding/rust,coding/python,cybersecurity/web_security",
        "--context", "384", "--seed", "5",
    ])?;
    let manifest_bytes = std::fs::read(store.join("manifest.json"))?;
    let manifest_sha = sha256_digest(&manifest_bytes).trim_start_matches("sha256:").to_string();
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let digest_of = |domain: &str| -> Option<String> {
        manifest["domains"].as_array()?.iter().find(|d| d["contract_domain"] == domain)?["module_digest"].as_str().map(str::to_string)
    };

    let port = free_port()?.to_string();
    let root = dir.join("root").to_string_lossy().into_owned();
    let child = Command::new(&peregrine)
        .args(["--nina-modules", &store_arg, "--nina-decoder"])
        .arg(&dblocks)
        .args(["--nina-root", &root, "--host", "127.0.0.1", "--port", &port, "--max-tokens", "8", "--max-batch", "2"])
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()?;
    let server = Server(child);
    let config = Config { base_url: format!("http://127.0.0.1:{port}"), timeout_secs: 120, ..Config::default() };
    let client = Peregrine::new(config.clone())?;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match client.health(&format!("{}/health", config.base_url)) {
            Ok(body) if body.contains("nina-modules") => break,
            Ok(_) | Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(250)),
            Ok(body) => return Err(Error::Format(format!("unexpected /health body: {body}"))),
            Err(error) => return Err(error),
        }
    }

    // 1. Explicit model id: that expert, with the store's digests.
    let (_, explicit) = ask(&client, &config, "nina/coding/rust", "Tell me a joke.", &HintState::default())?;
    assert_eq!(served_domains(&explicit), ["coding/rust"]);
    assert_eq!(explicit["selection"]["mode"], "explicit");
    assert_eq!(explicit["manifest_sha256"], manifest_sha.as_str());
    assert_eq!(explicit["base_digest"], manifest["base_digest"]);
    assert_eq!(explicit["experts"][0]["module_digest"].as_str().map(str::to_string), digest_of("coding/rust"));
    assert_eq!(explicit["base_only"], false);

    // 2. Auto from a code fence.
    let (_, fenced) = ask(&client, &config, "nina/auto", "```python\nprint('hi')\n```\nmake it shout", &HintState::default())?;
    assert_eq!(served_domains(&fenced), ["coding/python"]);
    assert_eq!(fenced["selection"]["mode"], "auto");
    let confidence = fenced["selection"]["classification"]["confidence"].as_f64().unwrap_or(0.0);
    assert!(confidence >= 0.55, "{fenced}");

    // 3. Auto from the workspace file an agent is editing.
    let hint = HintState { domain: None, files: vec!["src/lib.rs".into()] };
    let (_, hinted) = ask(&client, &config, "nina/auto", "Why does this fail?", &hint)?;
    assert_eq!(served_domains(&hinted), ["coding/rust"], "{hinted}");

    // 4. The `domain` extension field on nina/auto.
    let field = HintState { domain: Some("cybersecurity/web_security".into()), files: Vec::new() };
    let (_, by_field) = ask(&client, &config, "nina/auto", "Look at this login form.", &field)?;
    assert_eq!(served_domains(&by_field), ["cybersecurity/web_security"]);
    assert_eq!(by_field["experts"][0]["module_digest"].as_str().map(str::to_string), digest_of("cybersecurity/web_security"));

    // 5. Below the threshold: the base alone, and the reason says so.
    let (_, vague) = ask(&client, &config, "nina/auto", "Tell me something nice.", &HintState::default())?;
    assert_eq!(vague["base_only"], true, "{vague}");
    assert!(served_domains(&vague).is_empty());
    assert_eq!(vague["selection"]["mode"], "base_only");
    assert_eq!(vague["manifest_sha256"], manifest_sha.as_str());

    // 6. An expert the store does not hold is refused, not substituted.
    assert!(ask(&client, &config, "nina/coding/go", "x", &HintState::default()).is_err());

    // Every served turn is in the decoder's chained log.
    let log = std::fs::read_to_string(dir.join("root/logs/chat.jsonl"))?;
    assert_eq!(log.lines().count(), 5);
    drop(server);
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
