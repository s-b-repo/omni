//! Durable, bounded harness feedback. Only typed counts cross sessions;
//! model text, tool output and credentials cannot become stored instructions.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{Error, check_version};

pub const ADAPTIVE_STATE_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lesson { Coding, Spelling, Defense, ToolError, RepeatedAction, Truncated }

impl Lesson {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Coding => "coding", Self::Spelling => "spelling", Self::Defense => "defense",
            Self::ToolError => "tool_error", Self::RepeatedAction => "repeated_action", Self::Truncated => "truncated",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveState {
    #[serde(default)]
    pub version: u32,
    pub failures: BTreeMap<Lesson, u64>,
    pub completed: u64,
}

impl Default for AdaptiveState {
    fn default() -> Self {
        Self { version: ADAPTIVE_STATE_VERSION, failures: BTreeMap::new(), completed: 0 }
    }
}

impl AdaptiveState {
    pub fn validate(&self) -> Result<(), Error> {
        check_version("AdaptiveState", self.version, ADAPTIVE_STATE_VERSION)
    }

    pub fn observe(&mut self, lesson: Lesson) {
        let count = self.failures.entry(lesson).or_default();
        *count = count.saturating_add(1);
    }

    #[must_use]
    pub fn count(&self, lesson: Lesson) -> u64 { self.failures.get(&lesson).copied().unwrap_or(0) }
}
