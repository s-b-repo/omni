//! Code readiness as separate signals.
//!
//! "It parses" and "a reviewer labelled it ok" are not evidence that an
//! implementation does what its tests say. Readiness therefore needs four
//! independent signals — syntax, behaviour under independently authored tests
//! executed in the sandbox, review, and human approval — and **behaviour is
//! never inferred from the other three**. Execution facts (parsed, executed,
//! passed, timed out, environment error) stay separate fields so a timeout is
//! not reported as a wrong answer and an environment failure is not reported
//! as either.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One readiness signal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Signal {
    Pass,
    Fail { reason: String },
    /// The check did not run (environment failure, not requested). Never a pass.
    NotRun { reason: String },
}

impl Signal {
    #[must_use]
    pub fn passed(&self) -> bool {
        matches!(self, Self::Pass)
    }

    fn describe(&self, name: &str) -> Option<String> {
        match self {
            Self::Pass => None,
            Self::Fail { reason } => Some(format!("{name} failed: {reason}")),
            Self::NotRun { reason } => Some(format!("{name} did not run: {reason}")),
        }
    }
}

/// What one sandboxed execution established, field by field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionOutcome {
    /// Cargo ran to a verdict (exit 0 or 101) rather than failing to start.
    pub executed: bool,
    /// Cargo's own `build-finished` verdict. `Some(false)` is a compile or
    /// link failure: the tests never ran. `None` means the stream did not
    /// say (e.g. truncated output), and a failure cannot be attributed.
    pub built: Option<bool>,
    /// A test harness reported `test result: FAILED`.
    pub tests_failed: bool,
    pub passed: bool,
    pub timed_out: bool,
    pub cancelled: bool,
    pub exit_code: Option<i32>,
    /// The source snapshot that was executed.
    pub snapshot: Option<String>,
}

impl ExecutionOutcome {
    /// Read the sandbox's JSON report (`check_rust`).
    #[must_use]
    pub fn from_sandbox(report: &Value) -> Self {
        let stdout = report["stdout"].as_str().unwrap_or_default();
        let built = stdout.lines().rev().find_map(|line| {
            let message: Value = serde_json::from_str(line).ok()?;
            if message["reason"] == "build-finished" { message["success"].as_bool() } else { None }
        });
        Self {
            executed: report["executed"] == true,
            built,
            tests_failed: stdout.lines().any(|line| line.starts_with("test result: FAILED")),
            passed: report["passed"] == true,
            timed_out: report["timed_out"] == true,
            cancelled: report["cancelled"] == true,
            exit_code: report["exit_code"].as_i64().and_then(|code| i32::try_from(code).ok()),
            snapshot: report["snapshot"].as_str().map(str::to_string),
        }
    }

    /// As a syntax signal (`cargo check`).
    #[must_use]
    pub fn as_syntax(&self) -> Signal {
        match self.interrupted() {
            Some(signal) => signal,
            None if self.passed => Signal::Pass,
            None => Signal::Fail { reason: "the source does not compile".into() },
        }
    }

    /// As a behaviour signal (`cargo test` over independent tests). Only a
    /// build that finished and a harness that reported failure is a failed
    /// behaviour; a compile or link failure means behaviour was not measured.
    #[must_use]
    pub fn as_behavior(&self) -> Signal {
        match self.interrupted() {
            Some(signal) => signal,
            None if self.passed => Signal::Pass,
            None if self.built == Some(false) => Signal::NotRun {
                reason: "the implementation or its tests did not build (compile or link failure); behaviour was not measured".into(),
            },
            None if self.built == Some(true) && self.tests_failed => Signal::Fail {
                reason: "the independent tests failed against the implementation".into(),
            },
            None => Signal::NotRun {
                reason: "cargo failed without a build verdict and a failing test report; the failure cannot be attributed".into(),
            },
        }
    }

    fn interrupted(&self) -> Option<Signal> {
        if self.cancelled {
            Some(Signal::NotRun { reason: "cancelled by the operator stop marker".into() })
        } else if self.timed_out {
            Some(Signal::Fail { reason: "timed out in the sandbox".into() })
        } else if !self.executed {
            Some(Signal::NotRun { reason: format!("sandbox environment failure (exit {:?}); there is no unsandboxed retry", self.exit_code) })
        } else {
            None
        }
    }
}

/// The four readiness signals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeReadiness {
    pub syntax: Signal,
    pub behavior: Signal,
    pub review: Signal,
    pub approval: Signal,
}

/// The decision and every reason against it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessVerdict {
    pub ready: bool,
    pub reasons: Vec<String>,
}

impl CodeReadiness {
    /// Ready only when all four signals pass.
    #[must_use]
    pub fn verdict(&self) -> ReadinessVerdict {
        let mut reasons: Vec<String> = [
            self.syntax.describe("syntax"),
            self.behavior.describe("behaviour"),
            self.review.describe("review"),
            self.approval.describe("approval"),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !self.behavior.passed() && self.syntax.passed() && self.review.passed() {
            reasons.push("a parse success and a review label are not behavioural evidence".into());
        }
        ReadinessVerdict { ready: reasons.is_empty(), reasons }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn syntax_and_review_without_behaviour_are_not_ready() {
        let wrong_but_parses = CodeReadiness {
            syntax: Signal::Pass,
            behavior: ExecutionOutcome::from_sandbox(&json!({"executed": true, "passed": false, "exit_code": 101,
                "stdout": "{\"reason\":\"build-finished\",\"success\":true}\ntest result: FAILED. 0 passed; 1 failed"})).as_behavior(),
            review: Signal::Pass,
            approval: Signal::Pass,
        };
        let verdict = wrong_but_parses.verdict();
        assert!(!verdict.ready);
        assert!(verdict.reasons.iter().any(|reason| reason.contains("not behavioural evidence")));
        let control = CodeReadiness { behavior: Signal::Pass, ..wrong_but_parses };
        assert!(control.verdict().ready);
    }

    #[test]
    fn timeouts_and_environment_failures_stay_distinct() {
        let timeout = ExecutionOutcome::from_sandbox(&json!({"executed": false, "passed": false, "timed_out": true, "exit_code": 124}));
        assert!(matches!(timeout.as_behavior(), Signal::Fail { reason } if reason.contains("timed out")));
        let setup = ExecutionOutcome::from_sandbox(&json!({"executed": false, "passed": false, "exit_code": 1}));
        assert!(matches!(setup.as_behavior(), Signal::NotRun { .. }));
        let compile = ExecutionOutcome::from_sandbox(&json!({"executed": true, "passed": false, "exit_code": 101}));
        assert!(matches!(compile.as_syntax(), Signal::Fail { reason } if reason.contains("compile")));
        // A link failure is not a failing test: behaviour was never measured.
        let link = ExecutionOutcome::from_sandbox(&json!({"executed": true, "passed": false, "exit_code": 101,
            "stdout": "{\"reason\":\"build-finished\",\"success\":false}\n"}));
        assert_eq!(link.built, Some(false));
        assert!(matches!(link.as_behavior(), Signal::NotRun { reason } if reason.contains("link")));
        assert!(matches!(compile.as_behavior(), Signal::NotRun { reason } if reason.contains("cannot be attributed")));
    }
}
