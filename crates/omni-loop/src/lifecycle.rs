//! Durable run lifecycle with a heartbeat.
//!
//! A status file that says `running` outlives the process that wrote it, and
//! a reader that trusts it shows a dead run as current. So the file records
//! only what the owner can know — `running` with a heartbeat, or one of the
//! terminal states `complete`, `failed`, `interrupted` — and the state a
//! reader *shows* is derived: a `running` record whose owner is gone is
//! `interrupted`, and one whose heartbeat is older than the reader's policy is
//! `stale`. `stale` is never written; it is a conclusion, not a claim.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use omni_core::{Context, Error, check_version, write_atomic};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// On-disk version of [`RunLifecycle`].
pub const RUN_LIFECYCLE_VERSION: u32 = 1;

/// A heartbeat further in the future than this is clock disagreement.
const FUTURE_TOLERANCE_SECS: u64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Running,
    Complete,
    Failed,
    Interrupted,
    /// Derived by a reader only.
    Stale,
}

impl RunState {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Complete => "complete",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
            Self::Stale => "stale",
        }
    }

    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Failed | Self::Interrupted)
    }
}

/// The durable record a run owner maintains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunLifecycle {
    pub version: u32,
    pub run_id: String,
    pub state: RunState,
    #[serde(default)]
    pub pid: Option<u32>,
    pub started_unix: u64,
    pub heartbeat_unix: u64,
    #[serde(default)]
    pub ended_unix: Option<u64>,
    pub steps_completed: u64,
    /// The last step whose output is durable (written atomically).
    #[serde(default)]
    pub last_durable_step: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
}

/// What a reader should display.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observed {
    pub run_id: String,
    pub recorded: RunState,
    pub state: RunState,
    pub heartbeat_age_secs: u64,
    pub steps_completed: u64,
    pub last_durable_step: Option<String>,
    pub reason: String,
}

/// Seconds since the Unix epoch.
///
/// # Errors
///
/// [`Error::Format`] when the clock is before 1970.
pub fn unix_now() -> Result<u64, Error> {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(elapsed) => Ok(elapsed.as_secs()),
        Err(error) => Err(Error::Format(format!("system clock is before the Unix epoch: {error}"))),
    }
}

/// Whether a process exists, where the platform can say. `None` means
/// unknown; callers fall back to the heartbeat policy. A recycled PID can
/// make a dead run look alive, which the heartbeat policy still catches.
#[must_use]
pub fn process_alive(pid: u32) -> Option<bool> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    match Path::new("/proc").join(pid.to_string()).symlink_metadata() {
        Ok(_) => Some(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(false),
        Err(_) => None,
    }
}

impl RunLifecycle {
    /// A new running record.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] for an empty or oversized run ID.
    pub fn start(run_id: &str, now: u64, pid: Option<u32>) -> Result<Self, Error> {
        let record = Self {
            version: RUN_LIFECYCLE_VERSION,
            run_id: run_id.to_string(),
            state: RunState::Running,
            pid,
            started_unix: now,
            heartbeat_unix: now,
            ended_unix: None,
            steps_completed: 0,
            last_durable_step: None,
            detail: None,
        };
        record.validate()?;
        Ok(record)
    }

    /// Record progress. A finished run cannot beat again.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] after a terminal state.
    pub fn beat(&mut self, now: u64, durable_step: Option<&str>) -> Result<(), Error> {
        if self.state != RunState::Running {
            return Err(Error::Format(format!("run {} is {}; a finished run does not beat", self.run_id, self.state.as_str())));
        }
        self.heartbeat_unix = now.max(self.heartbeat_unix);
        if let Some(step) = durable_step {
            self.steps_completed += 1;
            self.last_durable_step = Some(step.chars().take(256).collect());
        }
        Ok(())
    }

    /// Record a terminal state.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] for `running`/`stale` or a second terminal record.
    pub fn finish(&mut self, now: u64, state: RunState, detail: Option<String>) -> Result<(), Error> {
        if !state.is_terminal() {
            return Err(Error::Format(format!("{} is not a terminal state an owner can record", state.as_str())));
        }
        if self.state != RunState::Running {
            return Err(Error::Format(format!("run {} already ended as {}", self.run_id, self.state.as_str())));
        }
        self.state = state;
        self.heartbeat_unix = now.max(self.heartbeat_unix);
        self.ended_unix = Some(self.heartbeat_unix);
        self.detail = detail.map(|text| text.chars().take(1024).collect());
        Ok(())
    }

    /// Structural checks shared by writers and readers.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] naming the broken invariant.
    pub fn validate(&self) -> Result<(), Error> {
        check_version("RunLifecycle", self.version, RUN_LIFECYCLE_VERSION)?;
        if self.run_id.is_empty() || self.run_id.len() > 128 || self.run_id.chars().any(char::is_control) {
            return Err(Error::Format("run_id must be 1..=128 printable characters".into()));
        }
        if self.state == RunState::Stale {
            return Err(Error::Format("stale is derived by readers and is never recorded".into()));
        }
        if self.heartbeat_unix < self.started_unix {
            return Err(Error::Format("heartbeat precedes the run start".into()));
        }
        if self.state.is_terminal() != self.ended_unix.is_some() {
            return Err(Error::Format("a terminal state needs an end time, and only a terminal state may have one".into()));
        }
        Ok(())
    }

    /// The state to display, from the record, the reader's clock, a stale
    /// policy and (where known) whether the owner process still exists.
    #[must_use]
    pub fn observe(&self, now: u64, stale_after_secs: u64, owner_alive: Option<bool>) -> Observed {
        let age = now.saturating_sub(self.heartbeat_unix);
        let (state, reason) = if self.state.is_terminal() {
            (self.state, "terminal record written by the run owner".to_string())
        } else if owner_alive == Some(false) {
            (RunState::Interrupted, format!(
                "owner process {} is gone and never wrote a terminal record",
                self.pid.map_or_else(|| "?".to_string(), |pid| pid.to_string())
            ))
        } else if self.heartbeat_unix > now.saturating_add(FUTURE_TOLERANCE_SECS) {
            (RunState::Stale, "heartbeat is in the future; the clocks disagree, so currency cannot be verified".to_string())
        } else if age > stale_after_secs {
            (RunState::Stale, format!("no heartbeat for {age}s (policy: stale after {stale_after_secs}s)"))
        } else {
            (RunState::Running, format!("heartbeat {age}s ago"))
        };
        Observed {
            run_id: self.run_id.clone(),
            recorded: self.state,
            state,
            heartbeat_age_secs: age,
            steps_completed: self.steps_completed,
            last_durable_step: self.last_durable_step.clone(),
            reason,
        }
    }

    /// Write atomically.
    ///
    /// # Errors
    ///
    /// Validation or I/O.
    pub fn write(&self, path: &Path) -> Result<(), Error> {
        self.validate()?;
        write_atomic(path, &serde_json::to_string_pretty(self)?).ctx(|| format!("writing run lifecycle {}", path.display()))
    }

    /// Read, version-gate and validate.
    ///
    /// # Errors
    ///
    /// [`Error::ContractVersion`] for an unknown or missing version, else
    /// [`Error::Format`] or I/O.
    pub fn read(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).ctx(|| format!("reading run lifecycle {}", path.display()))?;
        if text.len() > 65_536 {
            return Err(Error::Format(format!("{} exceeds the lifecycle record budget", path.display())));
        }
        let raw: Value = serde_json::from_str(&text).ctx(|| format!("parsing run lifecycle {}", path.display()))?;
        let version = raw.get("version").and_then(Value::as_u64).unwrap_or(0);
        check_version("RunLifecycle", u32::try_from(version).unwrap_or(0), RUN_LIFECYCLE_VERSION)?;
        let record: Self = serde_json::from_value(raw).ctx(|| format!("reading run lifecycle {}", path.display()))?;
        record.validate()?;
        Ok(record)
    }
}

/// A lifecycle record bound to its file: every transition is written
/// atomically before the caller continues.
pub struct LifecycleFile {
    path: std::path::PathBuf,
    pub record: RunLifecycle,
}

impl LifecycleFile {
    /// Start a run and write the first record.
    ///
    /// # Errors
    ///
    /// Clock, validation or I/O.
    pub fn start(path: &Path, run_id: &str) -> Result<Self, Error> {
        let record = RunLifecycle::start(run_id, unix_now()?, Some(std::process::id()))?;
        record.write(path)?;
        Ok(Self { path: path.to_path_buf(), record })
    }

    /// Heartbeat, optionally naming a step that is now durable.
    ///
    /// # Errors
    ///
    /// Clock, state or I/O.
    pub fn beat(&mut self, durable_step: Option<&str>) -> Result<(), Error> {
        self.record.beat(unix_now()?, durable_step)?;
        self.record.write(&self.path)
    }

    /// Write the terminal state.
    ///
    /// # Errors
    ///
    /// Clock, state or I/O.
    pub fn finish(&mut self, state: RunState, detail: Option<String>) -> Result<(), Error> {
        self.record.finish(unix_now()?, state, detail)?;
        self.record.write(&self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dead_run_never_looks_current() -> Result<(), Error> {
        let mut run = RunLifecycle::start("eval-1", 1_000, Some(4242))?;
        run.beat(1_010, Some("case-1"))?;
        assert_eq!(run.observe(1_020, 120, Some(true)).state, RunState::Running);
        // Killed: no terminal record, owner gone.
        let killed = run.observe(1_020, 120, Some(false));
        assert_eq!(killed.state, RunState::Interrupted);
        assert!(killed.reason.contains("4242"));
        // Owner unknown, heartbeat old: stale by policy.
        let stale = run.observe(2_000, 120, None);
        assert_eq!((stale.recorded, stale.state), (RunState::Running, RunState::Stale));
        assert!(run.observe(1_000_000, 120, Some(true)).state == RunState::Stale, "a recycled PID cannot keep an old heartbeat current");
        assert_eq!(run.observe(1_000, 120, None).state, RunState::Running, "a reader clock slightly behind is tolerated");
        assert_eq!(run.observe(1_010 - 61 - 1, 120, None).state, RunState::Stale, "a heartbeat from the future is unverifiable");
        Ok(())
    }

    #[test]
    fn terminal_states_are_recorded_once_and_stale_never() -> Result<(), Error> {
        let mut run = RunLifecycle::start("eval-2", 10, None)?;
        assert!(run.finish(11, RunState::Stale, None).is_err());
        assert!(run.finish(11, RunState::Running, None).is_err());
        run.finish(12, RunState::Complete, Some("done".into()))?;
        assert!(run.beat(13, None).is_err());
        assert!(run.finish(13, RunState::Failed, None).is_err());
        let observed = run.observe(1_000_000, 1, Some(false));
        assert_eq!(observed.state, RunState::Complete, "a finished run is not reinterpreted as stale");
        Ok(())
    }

    #[test]
    fn the_file_is_version_gated_and_validated() -> Result<(), Error> {
        let directory = std::env::temp_dir().join(format!("omni-lifecycle-{}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("run.json");
        let mut file = LifecycleFile::start(&path, "eval-3")?;
        file.beat(Some("case-a"))?;
        file.finish(RunState::Failed, Some("backend exited 1".into()))?;
        let read = RunLifecycle::read(&path)?;
        assert_eq!(read, file.record);
        assert_eq!(read.steps_completed, 1);
        let mut raw: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        if let Some(object) = raw.as_object_mut() {
            object.remove("version");
        }
        std::fs::write(&path, raw.to_string())?;
        assert!(matches!(RunLifecycle::read(&path), Err(Error::ContractVersion { .. })));
        raw["version"] = 1.into();
        raw["state"] = "stale".into();
        std::fs::write(&path, raw.to_string())?;
        assert!(RunLifecycle::read(&path).is_err());
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }
}
