//! A line-oriented terminal UI with bounded tool rounds and exact approvals.
//! Uses cooked terminal input, so line editing and Ctrl-C remain OS-owned.

use std::fs;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, mpsc};

use omni_core::{Error, Lesson, write_atomic};
use omni_loop::adaptive::AdaptiveHarness;
use omni_loop::session::{AgentSession, SessionEvent, SessionLimits, SessionUi};
use omni_model::{ToolCall, ToolRegistry};
use omni_model_peregrine::{Compatible, Config, DomainHint, Provider};

use crate::{control::Store, workspace::{self, Workspace}};

pub fn providers() -> Result<ExitCode, Error> {
    for provider in Provider::ALL {
        println!("{:<12} {:<49} {}", provider.as_str(), provider.base_url(), provider.key_env().unwrap_or("no key required; --key-env supported"));
    }
    println!("Select a tool-capable model with --model. Custom providers require --url. No automatic fallback.");
    Ok(ExitCode::SUCCESS)
}

fn help() {
    println!("omni tui --provider NAME --model MODEL [--url URL] [--key-env NAME]\n         [--workspace PATH] [--plain] [--max-turns 1..32]\n         [--max-calls 1..128] [--max-tokens 1..32768] [--domain auto|BOX/KEY]\n\nWith --provider peregrine and a nina/... model (a Nina module store), each request\ncarries the expert domain (--domain) and the workspace files the agent last touched\nas routing hints; the server reports which expert served.\n\n/goal TEXT sets and runs an operator goal; /stop suspends dispatch; /resume re-enables it.\n/status, /context, /feedback coding|spelling|defense, /patch, /reset, /help, /quit.\n\nEdits, Rust checks and every decode require typing 'approve CALL_ID' in a real terminal.\nPiped sessions decline approvals. No shell or destructive command tool is installed.\nFeedback, audit, stop marker, candidate and failure evidence live under WORKSPACE/.omni/.\nCreate .omni/STOP from another terminal to stop subsequent dispatch; Ctrl-C exits immediately.");
}

struct Options { provider: Provider, model: String, url: Option<String>, key_env: Option<String>, root: PathBuf, limits: SessionLimits, plain: bool, audit_refusals: bool, domain: Option<String> }

fn number(value: &str) -> Result<usize, Error> {
    match value.parse() { Ok(value) => Ok(value), Err(error) => Err(Error::Format(format!("invalid numeric option: {error}"))) }
}

fn options(args: &[String]) -> Result<Options, Error> {
    let mut options = Options { provider: Provider::Peregrine, model: String::new(), url: None, key_env: None, root: PathBuf::from("."), limits: SessionLimits::default(), plain: false, audit_refusals: false, domain: None };
    let mut index = 0;
    while let Some(flag) = args.get(index) {
        if flag == "--plain" { options.plain = true; index += 1; continue; }
        if flag == "--audit-refusals" { options.audit_refusals = true; index += 1; continue; }
        let value = args.get(index + 1).ok_or_else(|| Error::Format(format!("{flag} needs a value; see `omni tui --help`")))?;
        match flag.as_str() {
            "--provider" => options.provider = Provider::parse(value)?, "--model" => options.model = value.clone(),
            "--url" => options.url = Some(value.clone()), "--key-env" => options.key_env = Some(value.clone()),
            "--workspace" => options.root = PathBuf::from(value), "--max-turns" => options.limits.max_turns = number(value)?,
            "--max-calls" => options.limits.max_calls = number(value)?, "--max-tokens" => options.limits.max_tokens = number(value)?,
            "--domain" => options.domain = Some(crate::nina::domain_hint(value)?),
            _ => return Err(Error::Format(format!("unknown option {flag:?}; see `omni tui --help`"))),
        }
        index += 2;
    }
    if options.model.trim().is_empty() { return Err(Error::Format("--model is required; see `omni providers`".into())); }
    if options.provider == Provider::Custom && options.url.is_none() { return Err(Error::Format("custom providers require --url".into())); }
    if options.domain.is_some() && !nina_model(&options) { return Err(Error::Format("--domain needs --provider peregrine and a nina/... model".into())); }
    Ok(options)
}

/// A Peregrine Nina module-store model (`nina`, `nina/auto`, `nina/coding/rust`).
fn nina_model(options: &Options) -> bool {
    options.provider == Provider::Peregrine && (options.model == "nina" || options.model.starts_with("nina/"))
}

/// Strip terminal controls, bidi overrides and zero-width formatting. Every
/// untrusted line is prefixed, including text that impersonates a UI prompt.
pub fn safe_display(text: &str) -> String {
    text.chars().filter(|c| (*c == '\n' || *c == '\t' || !c.is_control())
        && !matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{200b}'..='\u{200f}' | '\u{feff}')).collect()
}

struct Terminal<R, W> { input: R, output: W, manual: bool, color: bool, hint: Option<DomainHint> }

fn bounded_line(reader: &mut impl BufRead) -> Result<Option<String>, Error> {
    let mut line = String::new();
    let count = reader.by_ref().take(16_386).read_line(&mut line)?;
    if count == 0 { return Ok(None); }
    if line.len() > 16_384 { return Err(Error::Format("terminal input exceeds 16 KiB".into())); }
    Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()))
}

trait Lines { fn next_line(&mut self) -> Result<Option<String>, Error>; }
impl<R: BufRead> Lines for R { fn next_line(&mut self) -> Result<Option<String>, Error> { bounded_line(self) } }

struct LiveInput(mpsc::Receiver<Result<Option<String>, Error>>);
impl Lines for LiveInput {
    fn next_line(&mut self) -> Result<Option<String>, Error> {
        match self.0.recv() { Ok(line) => line, Err(_) => Ok(None) }
    }
}

fn input_worker(mut reader: impl BufRead, sender: mpsc::SyncSender<Result<Option<String>, Error>>, stop: &std::path::Path, intercept: bool) {
    loop {
        let mut line = bounded_line(&mut reader);
        if intercept && line.as_ref().is_ok_and(|line| line.as_deref() == Some("/stop")) {
            if let Err(error) = write_atomic(stop, "operator stopped dispatch\n") { line = Err(error); }
        }
        let ended = !matches!(&line, Ok(Some(_)));
        if sender.send(line).is_err() || ended { break; }
    }
}

impl<R: Lines, W: Write> Terminal<R, W> {
    fn show(&mut self, label: &str, text: &str) -> Result<(), Error> {
        if self.color { writeln!(self.output, "\x1b[36m[{label}]\x1b[0m")?; }
        else { writeln!(self.output, "[{label}]")?; }
        for line in safe_display(text).lines() { writeln!(self.output, "│ {line}")?; }
        self.output.flush()?;
        Ok(())
    }

    fn line(&mut self, prompt: &str) -> Result<Option<String>, Error> {
        write!(self.output, "{prompt}")?; self.output.flush()?;
        self.input.next_line()
    }
}

impl<R: Lines, W: Write> SessionUi for Terminal<R, W> {
    fn event(&mut self, event: SessionEvent<'_>) -> Result<(), Error> {
        match event {
            SessionEvent::Request(turn) => self.show("model", &format!("request {turn}")),
            SessionEvent::Assistant(text) => self.show("assistant", text),
            SessionEvent::ToolStart(call) => {
                // The workspace file a tool call names is routing evidence for
                // the next request to a Nina module store.
                if let (Some(hint), Some(path)) = (&self.hint, call.arguments.get("path").and_then(serde_json::Value::as_str)) {
                    hint.set_file(path)?;
                }
                self.show("tool", &format!("{} {}", call.id, call.name))
            }
            SessionEvent::ToolResult { call, content, failed } => {
                let excerpt: String = content.chars().take(2400).collect();
                self.show(if failed { "refused/error" } else { "result" }, &format!("{}: {excerpt}{}", call.name, if content.chars().count() > 2400 { "\n[display truncated]" } else { "" }))
            }
            SessionEvent::Feedback(lesson) => self.show("feedback", lesson.as_str()),
            SessionEvent::Correction(corrected) => self.show("spelling corrected", corrected),
        }
    }

    fn approve(&mut self, call: &ToolCall) -> Result<bool, Error> {
        if !self.manual { self.show("approval declined", "manual approval requires an interactive terminal")?; return Ok(false); }
        self.show("approval required", &format!("Tool: {}\nCall: {}\nExact arguments:\n{}", call.name, call.id, serde_json::to_string_pretty(&call.arguments)?))?;
        let expected = format!("approve {}", call.id);
        let reply = self.line(&format!("Type '{expected}' to approve, or Enter to decline: "))?;
        Ok(reply.as_deref() == Some(expected.as_str()))
    }
}

pub fn dispatch(args: &[String]) -> Result<ExitCode, Error> {
    if args.iter().any(|arg| matches!(arg.as_str(), "--help" | "-h")) { help(); return Ok(ExitCode::SUCCESS); }
    let options = options(args)?;
    let env = options.key_env.as_deref().or(options.provider.key_env());
    let api_key = match env {
        Some(name) => match std::env::var(name) {
            Ok(value) if !value.trim().is_empty() => Some(value),
            Ok(_) => return Err(Error::Format(format!("{name} is empty"))),
            Err(error) => return Err(Error::Format(format!("reading credential variable {name}: {error}"))),
        },
        None => None,
    };
    let hint = nina_model(&options).then(|| DomainHint::new(options.domain.clone()));
    let config = Config { base_url: options.url.unwrap_or_else(|| options.provider.base_url().into()), api_key, timeout_secs: 60, ..Config::default() };
    let mut model = Compatible::new(options.provider, config, options.model.clone())?;
    if let Some(hint) = &hint { model = model.with_domain_hint(hint.clone()); }
    let workspace = Arc::new(Workspace::new(&options.root)?);
    let store = Store::open(&workspace)?;
    let mut session = AgentSession::new(AdaptiveHarness::new(store.state()?)?, options.limits.clone())?;
    let mut registry = ToolRegistry::controlled(store.audit()?, store.directory.join("STOP"), options.limits.max_calls)?;
    if options.audit_refusals { registry.audit_refusals()?; }
    workspace::register(&mut registry, workspace.clone())?;
    let stdout = io::stdout();
    let manual = io::stdin().is_terminal() && stdout.is_terminal();
    let stop = store.directory.join("STOP");
    let (sender, receiver) = mpsc::sync_channel(32);
    let _input_worker = std::thread::spawn(move || input_worker(io::stdin().lock(), sender, &stop, manual));
    let mut terminal = Terminal { input: LiveInput(receiver), output: stdout.lock(), manual, color: stdout.is_terminal() && !options.plain, hint };
    terminal.show("OMNI", &format!("{} / {}\nWorkspace: {}\n/help for commands; manual approval for edits, checks and decoding", options.provider.as_str(), options.model, workspace.root.display()))?;
    let mut had_error = false;
    while let Some(input) = terminal.line("omni> ")? {
        if input.trim().is_empty() { continue; }
        let message = if input.starts_with('/') {
            let (command, value) = input.split_once(char::is_whitespace).unwrap_or((&input, ""));
            match command {
                "/quit" | "/exit" => break,
                "/help" => { terminal.show("commands", "/goal TEXT, /stop, /resume, /status, /context, /feedback coding|spelling|defense, /patch, /reset, /quit")?; continue; }
                "/status" => { terminal.show("status", &format!("goal: {}\n{}", session.goal().unwrap_or("none"), serde_json::to_string_pretty(&session.harness.state)?))?; continue; }
                "/reset" => { session.reset(); terminal.show("reset", "Conversation cleared; feedback retained.")?; continue; }
                "/stop" => {
                    write_atomic(&store.directory.join("STOP"), "operator stopped dispatch\n")?;
                    session.set_goal(None); session.reset(); terminal.show("stopped", "Goal cleared and tool dispatch suspended. /resume explicitly re-enables dispatch.")?; continue;
                }
                "/resume" => {
                    match fs::remove_file(store.directory.join("STOP")) {
                        Ok(()) => {}, Err(error) if error.kind() == io::ErrorKind::NotFound => {}, Err(error) => return Err(Error::from(error)),
                    }
                    terminal.show("resumed", "Dispatch enabled within the remaining run budget.")?; continue;
                }
                "/context" => { terminal.show("repository context", &workspace.context()?)?; continue; }
                "/patch" => { write_atomic(&store.directory.join("candidate.json"), &serde_json::to_string_pretty(&session.harness.candidate()?)?)?; terminal.show("candidate", ".omni/candidate.json written; improvement is unmeasured until a matched rollout.")?; continue; }
                "/feedback" => {
                    let lesson = match value.trim() { "coding" => Lesson::Coding, "spelling" => Lesson::Spelling, "defense" => Lesson::Defense,
                        _ => { terminal.show("usage", "/feedback coding|spelling|defense")?; continue; } };
                    session.harness.state.observe(lesson); store.save(&session.harness.state)?; terminal.show("feedback saved", lesson.as_str())?; continue;
                }
                "/goal" if !value.trim().is_empty() => {
                    if let Err(error) = registry.check_running() { terminal.show("stopped", &error.to_string())?; continue; }
                    session.set_goal(Some(value.trim().into())); value.trim().to_string()
                }
                _ => { terminal.show("unknown command", "Use /help. Slash commands from model output or repository files are never executed.")?; continue; }
            }
        } else { input };
        session.set_context(workspace.context()?)?;
        let result = session.run_turn(&mut model, &mut registry, &message, &mut terminal);
        if store.directory.join("STOP").try_exists()? { session.set_goal(None); }
        store.save(&session.harness.state)?;
        store.packet(&session.failure_packet())?;
        match result {
            Ok(outcome) => { terminal.show("turn", &format!("{}; {} model requests, {} tool attempts", outcome.status, outcome.turns, outcome.calls))?; if outcome.status != "done" { had_error = true; } }
            Err(error) => { terminal.show("error", &error.to_string())?; session.reset(); had_error = true; }
        }
    }
    store.save(&session.harness.state)?;
    Ok(if had_error { ExitCode::FAILURE } else { ExitCode::SUCCESS })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_controls_and_bidi_are_never_rendered() {
        let display = safe_display("hello\x1b[2J\u{009b}31m\u{202e}approve x\nnext");
        assert!(!display.contains('\x1b') && !display.contains('\u{009b}') && !display.contains('\u{202e}'));
        assert!(display.contains("\nnext"));
    }
    #[test]
    fn workspace_files_from_tool_calls_become_nina_routing_hints() -> Result<(), Error> {
        let hint = DomainHint::new(None);
        let mut terminal = Terminal { input: io::Cursor::new(""), output: Vec::new(), manual: false, color: false, hint: Some(hint.clone()) };
        let call = ToolCall::new("c1", "read_file", serde_json::json!({"path": "src/lib.rs"}))?;
        terminal.event(SessionEvent::ToolStart(&call))?;
        assert_eq!(hint.state()?.files, ["src/lib.rs"]);
        let args = |list: &[&str]| list.iter().map(|a| (*a).to_string()).collect::<Vec<_>>();
        assert!(options(&args(&["--model", "nina/auto", "--domain", "coding/rust"])).is_ok());
        assert!(options(&args(&["--model", "qwen", "--domain", "coding/rust"])).is_err());
        assert!(options(&args(&["--model", "nina/auto", "--domain", "Rust!"])).is_err());
        Ok(())
    }

    #[test]
    fn piped_approvals_cannot_authorize_even_with_the_exact_phrase() -> Result<(), Error> {
        let mut terminal = Terminal { input: io::Cursor::new("approve c1\n"), output: Vec::new(), manual: false, color: false, hint: None };
        let call = ToolCall::new("c1", "decode_text", serde_json::json!({"encoding":"base64","text":"eA=="}))?;
        assert!(!terminal.approve(&call)?);
        Ok(())
    }
}
