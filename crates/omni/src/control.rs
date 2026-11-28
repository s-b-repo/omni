//! Operator-owned state, outside the model's workspace tool capability.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use omni_core::{AdaptiveState, Context, Error, HookPacket, note_advisory, write_atomic};
use serde::de::DeserializeOwned;

use crate::workspace::Workspace;

pub struct Store { pub directory: PathBuf, lock: PathBuf }

impl Store {
    pub fn open(workspace: &Workspace) -> Result<Self, Error> {
        let directory = workspace.control_dir()?;
        let lock = directory.join("session.lock");
        let mut file = File::create_new(&lock).ctx(|| format!("locking {}; another session or a stale session.lock must be resolved by the operator", directory.display()))?;
        let store = Self { directory, lock };
        file.write_all(std::process::id().to_string().as_bytes())?;
        Ok(store)
    }

    pub fn state(&self) -> Result<AdaptiveState, Error> {
        let path = self.directory.join("harness.json");
        match path.symlink_metadata() {
            Ok(_) => { let state: AdaptiveState = read_json(&path, 16_384)?; state.validate()?; Ok(state) }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(AdaptiveState::default()),
            Err(error) => Err(error).ctx(|| "checking harness feedback state".into()),
        }
    }

    pub fn save(&self, state: &AdaptiveState) -> Result<(), Error> {
        state.validate()?;
        write_atomic(&self.directory.join("harness.json"), &serde_json::to_string_pretty(state)?)
    }

    pub fn packet(&self, packet: &HookPacket) -> Result<(), Error> {
        packet.validate()?;
        write_atomic(&self.directory.join("failures.json"), &serde_json::to_string_pretty(packet)?)
    }

    pub fn audit(&self) -> Result<File, Error> {
        let path = self.directory.join("actions.jsonl");
        match path.symlink_metadata() {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => return Err(Error::Format("audit path must be a regular file".into())),
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).ctx(|| "checking the audit path".into()),
        }
        Ok(File::options().append(true).create(true).open(path)?)
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.lock) { note_advisory("releasing the session lock", &Error::from(error)); }
    }
}

pub fn read_json<T: DeserializeOwned>(path: &Path, limit: u64) -> Result<T, Error> {
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || metadata.file_type().is_symlink() { return Err(Error::Format("control input must be a regular file, not a symbolic link".into())); }
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit { return Err(Error::Format(format!("{} exceeds its input size budget", path.display()))); }
    Ok(serde_json::from_slice(&bytes)?)
}
