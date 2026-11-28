//! Linux-only execution boundary for approved Rust checks. Application code
//! never runs on the host. Failure to establish isolation has no fallback.

use std::fs::{self, File};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use omni_core::{Context, Error, content_id, note_advisory};
use serde_json::{Value, json};

use crate::workspace::{RustMode, Workspace};

struct Snapshot { directory: PathBuf, files: usize, bytes: usize, identity: String }

impl Snapshot {
    fn new(workspace: &Workspace) -> Result<Self, Error> {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let directory = workspace.control_dir()?.join(format!("check-source-{}-{}", std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&directory)?;
        let mut snapshot = Self { directory, files: 0, bytes: 0, identity: String::new() };
        let mut pending = vec![(PathBuf::new(), 0)];
        let mut identities = Vec::new();
        while let Some((relative, depth)) = pending.pop() {
            if depth > 16 || snapshot.files > 2048 || snapshot.bytes > 33_554_432 { return Err(Error::Format("source snapshot budget exceeded; choose a smaller workspace".into())); }
            for (index, entry) in fs::read_dir(workspace.root.join(&relative))?.enumerate() {
                if index >= 4096 { return Err(Error::Format("source snapshot directory budget exceeded".into())); }
                let entry = entry?;
                let path = relative.join(entry.file_name());
                let name = path.to_str().ok_or_else(|| Error::Format("source snapshot requires UTF-8 paths".into()))?;
                if workspace.lexical(name, false).is_err() || entry.file_type()?.is_symlink() { continue; }
                if entry.file_type()?.is_dir() {
                    if matches!(entry.file_name().to_str(), Some("target" | "node_modules" | "vendor" | "build" | "dist" | ".venv" | "__pycache__")) { continue; }
                    fs::create_dir(snapshot.directory.join(&path))?;
                    pending.push((path, depth + 1));
                } else if entry.file_type()?.is_file() {
                    let mut bytes = Vec::new();
                    File::open(entry.path())?.take(2_097_153).read_to_end(&mut bytes)?;
                    if bytes.len() > 2_097_152 { return Err(Error::Format(format!("snapshot file {name} exceeds 2 MiB"))); }
                    snapshot.bytes += bytes.len(); snapshot.files += 1;
                    if snapshot.files > 2048 || snapshot.bytes > 33_554_432 { return Err(Error::Format("source snapshot budget exceeded".into())); }
                    fs::write(snapshot.directory.join(&path), &bytes)?;
                    identities.push((name.to_string(), content_id(&bytes)));
                }
            }
        }
        identities.sort();
        snapshot.identity = content_id(&serde_json::to_vec(&identities)?);
        Ok(snapshot)
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.directory) { note_advisory("removing the read-only check snapshot", &Error::from(error)); }
    }
}

fn capture(mut reader: impl Read) -> Result<String, Error> {
    let mut buffer = [0u8; 4096];
    let mut kept = Vec::new();
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 { break; }
        let keep = read.min(65_536usize.saturating_sub(kept.len()));
        kept.extend_from_slice(&buffer[..keep]);
    }
    Ok(String::from_utf8_lossy(&kept).into_owned())
}

fn toolchain() -> Result<PathBuf, Error> {
    let result = Command::new("rustc").args(["--print", "sysroot"]).env("RUSTUP_AUTO_INSTALL", "0").output().ctx(|| "locating the installed Rust toolchain without installing one".into())?;
    if !result.status.success() { return Err(Error::Format(format!("Rust toolchain unavailable: {}", String::from_utf8_lossy(&result.stderr)))); }
    let path = fs::canonicalize(String::from_utf8_lossy(&result.stdout).trim())?;
    if !path.join("bin/cargo").is_file() || !path.join("bin/rustc").is_file() { return Err(Error::Format("installed toolchain lacks cargo or rustc".into())); }
    Ok(path)
}

/// The console's `check_rust` tool. `/etc/alternatives` is bound read-only
/// (`--ro-bind-try`, so hosts without it are unaffected): on hosts whose `cc`
/// linker resolves through the alternatives system, the sandbox otherwise
/// fails every test build with "linker `cc` not found" and the tool reports a
/// link failure as a failed check.
pub(crate) fn rust_check(workspace: &Workspace, mode: RustMode, manifest: &str) -> Result<Value, Error> {
    run_check(workspace, mode, manifest, true)
}

/// The same sandbox as [`rust_check`]; `omni readiness` calls it by this name.
pub(crate) fn rust_check_linked(workspace: &Workspace, mode: RustMode, manifest: &str) -> Result<Value, Error> {
    rust_check(workspace, mode, manifest)
}

fn run_check(workspace: &Workspace, mode: RustMode, manifest: &str, link_alternatives: bool) -> Result<Value, Error> {
    workspace.lexical(manifest, false)?;
    let snapshot = Snapshot::new(workspace)?;
    if !snapshot.directory.join(manifest).is_file() { return Err(Error::Format("manifest is absent from the reviewed source snapshot".into())); }
    let build = workspace.control_dir()?.join("build");
    match build.symlink_metadata() {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => return Err(Error::Format("build scratch must be a real directory".into())),
        Ok(_) => {}, Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::create_dir(&build)?,
        Err(error) => return Err(error).ctx(|| "checking build scratch".into()),
    }
    let toolchain = toolchain()?;
    let cargo_home = match std::env::var_os("CARGO_HOME") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(std::env::var_os("HOME").ok_or_else(|| Error::Format("cannot locate the Cargo registry cache".into()))?).join(".cargo"),
    };
    let mut command = Command::new("prlimit");
    command.args(["--as=4294967296", "--cpu=55", "--nofile=256", "--", "timeout", "--signal=TERM", "--kill-after=2s", "60s", "bwrap",
        "--unshare-all", "--unshare-user", "--disable-userns", "--new-session", "--die-with-parent", "--cap-drop", "ALL", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--ro-bind-try", "/bin", "/bin", "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache"]);
    if link_alternatives { command.args(["--ro-bind-try", "/etc/alternatives", "/etc/alternatives"]); }
    command.args(["--dev", "/dev", "--proc", "/proc",
        "--size", "67108864", "--tmpfs", "/tmp", "--dir", "/tmp/home", "--tmpfs", "/cargo",
        "--ro-bind"]).arg(&toolchain).arg("/toolchain")
        .arg("--ro-bind").arg(&snapshot.directory).arg("/workspace")
        .arg("--bind").arg(&build).arg("/build");
    if cargo_home.join("registry").is_dir() { command.arg("--ro-bind").arg(cargo_home.join("registry")).arg("/cargo/registry"); }
    command.args(["--setenv", "PATH", "/toolchain/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp/home", "--setenv", "CARGO_HOME", "/cargo",
        "--setenv", "RUSTC", "/toolchain/bin/rustc", "--setenv", "TMPDIR", "/tmp", "--chdir", "/workspace", "--", "/toolchain/bin/cargo",
        match mode { RustMode::Check => "check", RustMode::Test => "test" }, "--offline", "--locked", "--message-format=json", "--manifest-path"])
        .arg(PathBuf::from("/workspace").join(manifest)).args(["--target-dir", "/build"])
        .env_clear().env("PATH", "/usr/bin:/bin").stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().ctx(|| "starting the approved isolated check; prlimit, timeout and bubblewrap are mandatory".into())?;
    let stdout = child.stdout.take().ok_or_else(|| Error::Format("check has no stdout pipe".into()))?;
    let stderr = child.stderr.take().ok_or_else(|| Error::Format("check has no stderr pipe".into()))?;
    let out = std::thread::spawn(move || capture(stdout));
    let err = std::thread::spawn(move || capture(stderr));
    let mut cancelled = false;
    let status = loop {
        if let Some(status) = child.try_wait()? { break status; }
        if workspace.root.join(".omni/STOP").symlink_metadata().is_ok() { child.kill()?; cancelled = true; break child.wait()?; }
        std::thread::sleep(Duration::from_millis(50));
    };
    let stdout = match out.join() { Ok(result) => result?, Err(_) => return Err(Error::Format("check output reader stopped".into())) };
    let stderr = match err.join() { Ok(result) => result?, Err(_) => return Err(Error::Format("check error reader stopped".into())) };
    Ok(json!({"passed":status.success(),"executed":matches!(status.code(), Some(0 | 101)),"exit_code":status.code(),"cancelled":cancelled,
        "timed_out":matches!(status.code(),Some(124 | 137)),"snapshot":snapshot.identity,"files":snapshot.files,"source_bytes":snapshot.bytes,
        "isolation":"bubblewrap: no network, source read-only, host home absent; only build scratch writable",
        "stdout":stdout,"stderr":stderr,"failure_note":"nonzero setup status is an environment failure, never an unsandboxed retry"}))
}
