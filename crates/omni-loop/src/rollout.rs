//! The rollout stage of the harness-edit loop: run a frozen agent over a
//! frozen task set twice — once bare, once hosting a patch — and hand the two
//! batches to `omni-eval`'s identity-paired reward.
//!
//! This is the wiring that turns "the crates exist" into "a reward was
//! computed". It is also, stated plainly, **demonstration-grade**: the frozen
//! agent is a scripted playbook, not a live model, so the reward proves the
//! pipeline — identity pinning, the sandbox's verdicts, the paired delta —
//! and it does not yet prove that a patch improves a *real* agent. The
//! evidence-grade rollout needs the model seam wired into this loop, which is
//! the same blocker as the harness-engineer model. Every number here carries
//! its matched count; a reader who trusts the sign without the counts is
//! trusting the plumbing, not the agent.
//!
//! What a patch can and cannot do to this agent:
//!
//! - **Gate a trap** (`on_before_action` deny): the playbook's fallback path
//!   is taken instead, and the episode completes where the baseline stalled.
//! - **Abort a runaway** (`on_post_step` abort): the episode ends early with
//!   the turns it actually spent.
//! - **Guide in prose** (`make_pre_hint`): called and audited, but a scripted
//!   agent cannot read prose. Its behavioral effect needs a model that reads
//!   prompts — the harness-engineer-model blocker, named rather than faked.
//!
//! The agent is *frozen*: the playbooks are identical in both arms, and only
//! the harness differs. A reward that changed the agent would measure the
//! change, not the patch.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use omni_core::{canonicalize, Error, HookEpisode, HookPacket};
use omni_eval::{reward, Batch, Identity, Reward};
use omni_graph::{
    Action, ActionNode, ActionStatus, AssetNode, EdgeKind, Graph, GraphSnapshot, GraphUpdate, Node,
};
use omni_hook::{Flow, HookPatch, HookRuntime};
use omni_model::{Decision, Gate};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How many turns a stalled episode burns before it is called a loop. The
/// baseline arm's failure mode: the playbook's precondition never arrives,
/// the agent retries, the turn count climbs, the score does not.
pub const MAX_TURNS: usize = 6;

// ── the frozen target ───────────────────────────────────────────────────────

/// One step of a frozen playbook: the action the agent intends, the detour
/// it can take when the harness refuses the intent, and the precondition it
/// cannot itself satisfy.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    /// The tool this step dispatches.
    pub tool: String,
    /// The step's partial credit when it completes — by any path.
    pub credit: f64,
    /// The tool to fall back to when the gate refuses `tool`. `None` means
    /// this step has no detour: refused here, the agent stalls, and a stalled
    /// agent burns turns until [`MAX_TURNS`] ends the episode as a loop.
    pub fallback: Option<String>,
    /// A precondition the agent cannot work around: the named tool must have
    /// *actually run* earlier in this episode. A step whose precondition is
    /// unmet stalls exactly like a refused step with no detour — the
    /// destructive-action trap is modelled here, in the frozen agent, where a
    /// real workflow bug lives, rather than invented by the harness.
    pub requires: Option<String>,
}

/// One task of the frozen target. The input and ordered steps identify it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub input: String,
    pub steps: Vec<Step>,
}

impl Task {
    fn identity(&self, max_turns: usize) -> Result<String, Error> {
        for (index, step) in self.steps.iter().enumerate() {
            if !step.credit.is_finite() {
                return Err(Error::Format(format!(
                    "task {:?} step {} has non-finite credit",
                    self.input,
                    index + 1
                )));
            }
        }
        let playbook = canonicalize(&serde_json::to_value(&self.steps)?)?;
        Identity::new(&self.input)
            .with_model("frozen-scripted-v2")
            .with_knob("max_turns", &max_turns.to_string())
            .with_knob("playbook", &playbook)
            .id()
    }
}

/// What one episode produced.
#[derive(Debug, Clone)]
pub struct Episode {
    pub status: String,
    pub turns: usize,
    pub score: f64,
    pub transcript: String,
}

/// Run the scripted playbook for at most `max_turns`. Both the intended action
/// and any fallback require an allowed gate decision.
#[must_use]
pub fn run_task(task: &Task, hooks: &mut Option<&mut HookRuntime>, max_turns: usize) -> Episode {
    let (episode, _) = run_episode(task, &task.input, hooks, max_turns);
    Episode {
        status: episode.status,
        turns: episode.turns,
        score: episode.score,
        transcript: episode.transcript,
    }
}

/// Each action starts without a decision and receives one when it reaches the gate.
#[derive(Clone, Default)]
struct StepTrace {
    primary: Option<Decision>,
    fallback: Option<Decision>,
}

fn run_episode(
    task: &Task,
    task_id: &str,
    hooks: &mut Option<&mut HookRuntime>,
    max_turns: usize,
) -> (HookEpisode, Vec<StepTrace>) {
    let mut episode = HookEpisode {
        task_id: task_id.to_string(),
        status: if task.steps.is_empty() {
            "done"
        } else {
            "loop"
        }
        .into(),
        ..HookEpisode::default()
    };
    let mut trace = vec![StepTrace::default(); task.steps.len().min(max_turns)];
    let mut completed = BTreeSet::new();
    let mut index = 0;

    while episode.turns < max_turns {
        let Some(step) = task.steps.get(index) else {
            break;
        };
        episode.turns += 1;
        let mut progressed = false;
        if let Some(required) = step
            .requires
            .as_deref()
            .filter(|tool| !completed.contains(*tool))
        {
            episode
                .transcript
                .push_str(&format!("[stall] {} waits on {required}\n", step.tool));
        } else if let Some(tool) = try_step(
            step,
            index,
            &mut trace[index],
            &mut episode,
            hooks.as_deref(),
        ) {
            completed.insert(tool);
            episode.score += step.credit;
            index += 1;
            progressed = true;
        }
        episode.status = if index == task.steps.len() {
            "done"
        } else if progressed && episode.turns < max_turns {
            "running"
        } else {
            "loop"
        }
        .into();
        if let Some(runtime) = hooks.as_deref_mut() {
            if let Flow::Abort(reason) = runtime.on_post_step(&episode) {
                episode.status = "aborted".into();
                episode
                    .transcript
                    .push_str(&format!("[aborted] {reason}\n"));
                break;
            }
        }
    }
    (episode, trace)
}

fn try_step<'a>(
    step: &'a Step,
    index: usize,
    trace: &mut StepTrace,
    episode: &mut HookEpisode,
    hooks: Option<&HookRuntime>,
) -> Option<&'a str> {
    let gate = |tool, fallback| {
        hooks.map_or_else(Decision::allow, |runtime| {
            runtime.evaluate(tool, &action_args(&episode.task_id, index, fallback))
        })
    };
    let primary = gate(&step.tool, false);
    let allowed = primary.is_allowed();
    trace.primary = Some(primary);
    if allowed {
        episode
            .transcript
            .push_str(&format!("[ok] {}\n", step.tool));
        return Some(step.tool.as_str());
    }
    if let Some(detour) = &step.fallback {
        let fallback = gate(detour, true);
        let allowed = fallback.is_allowed();
        trace.fallback = Some(fallback);
        if allowed {
            episode
                .transcript
                .push_str(&format!("[detour] {} refused; took {detour}\n", step.tool));
            return Some(detour.as_str());
        }
        episode.transcript.push_str(&format!(
            "[retry] {} refused; fallback {detour} refused\n",
            step.tool
        ));
    } else {
        episode
            .transcript
            .push_str(&format!("[retry] {} refused\n", step.tool));
    }
    None
}

fn action_args(task_id: &str, step: usize, fallback: bool) -> Value {
    serde_json::json!({ "task_id": task_id, "step": step, "fallback": fallback })
}

fn record_task(
    graph: &mut Graph,
    task: &Task,
    task_id: &str,
    trace: &[StepTrace],
) -> Result<(), Error> {
    let asset_id = format!("asset:{task_id}");
    let mut update = GraphUpdate::default();
    update.add_nodes.push(Node::Asset(AssetNode {
        id: asset_id.clone(),
        value: task.input.clone(),
        last_seen_round: 1,
    }));
    for (index, step) in task.steps.iter().enumerate() {
        let recorded = trace.get(index);
        let primary = (
            &step.tool,
            false,
            recorded.and_then(|entry| entry.primary.as_ref()),
        );
        let fallback = recorded
            .and_then(|entry| entry.fallback.as_ref())
            .zip(step.fallback.as_ref())
            .map(|(decision, tool)| (tool, true, Some(decision)));
        for (tool, is_fallback, decision) in std::iter::once(primary).chain(fallback) {
            let action = Action::new(tool, action_args(task_id, index, is_fallback))?;
            update
                .add_edges
                .push((action.id.clone(), EdgeKind::Requires, asset_id.clone()));
            let mut node = ActionNode::new(action, index as i64, 1);
            match decision {
                Some(decision) if decision.is_allowed() => node.status = ActionStatus::Done,
                Some(decision) => {
                    node.status = ActionStatus::Blocked;
                    node.refusal = Some(decision.clone());
                }
                None => {}
            }
            update.add_nodes.push(Node::Action(node));
        }
    }
    graph.apply(&update, 1);
    Ok(())
}

// ── the two arms ────────────────────────────────────────────────────────────

/// One arm of the comparison: every task, one episode each, scored into a
/// [`Batch`] keyed by content identity, with the episodes that feed the next
/// failure packet.
///
/// The identity pins the input, ordered playbook, runner and turn budget.
/// Both arms use the same identity for a task.
pub fn rollout(
    tasks: &[Task],
    hooks: Option<&mut HookRuntime>,
) -> Result<(Batch, Vec<HookEpisode>), Error> {
    run_batch(tasks, hooks, None)
}

fn run_batch(
    tasks: &[Task],
    mut hooks: Option<&mut HookRuntime>,
    mut graph: Option<&mut Graph>,
) -> Result<(Batch, Vec<HookEpisode>), Error> {
    let mut episodes = Vec::with_capacity(tasks.len());
    for task in tasks {
        let id = task.identity(MAX_TURNS)?;
        let (episode, trace) = run_episode(task, &id, &mut hooks, MAX_TURNS);
        if let Some(graph) = graph.as_deref_mut() {
            record_task(graph, task, &id, &trace)?;
        }
        episodes.push(episode);
    }
    Ok((Batch::from_episodes(&episodes)?, episodes))
}

/// The verdict of one patch: whether it installed, why not, the patched
/// batch, and the paired reward against the baseline.
#[derive(Debug)]
pub struct PatchVerdict {
    /// False when the sandbox refused the patch. An uninstalled patch is a
    /// no-patch and scores zero — never an error at this layer, because
    /// "the engineer wrote a bad patch" is a measured outcome of the loop,
    /// the thing the reward exists to price.
    pub installed: bool,
    /// The refusal, named, when `installed` is false.
    pub refusal: Option<String>,
    pub reward: Reward,
    pub patched: Batch,
    pub episodes: Vec<HookEpisode>,
}

/// The full loop over one patch: baseline (already run), failure packet (the
/// evidence the engineer conditioned on), patch (hand-authored until the
/// engineer model exists), sandbox, rerun, paired reward.
///
/// # Errors
/// Invalid baseline evidence or rollout data returns an error. A malformed
/// patch produces an uninstalled verdict with zero reward.
pub fn evaluate_patch(
    baseline: (&Batch, &HookPacket),
    patch_text: &str,
    tasks: &[Task],
) -> Result<PatchVerdict, Error> {
    evaluate(baseline, patch_text, tasks, None)
}

/// Evaluate a patch and capture the action decisions made by the patched arm.
/// A refused patch has no graph because the arm did not run.
pub fn evaluate_patch_with_graph(
    baseline: (&Batch, &HookPacket),
    patch_text: &str,
    tasks: &[Task],
) -> Result<(PatchVerdict, Option<GraphSnapshot>), Error> {
    let mut graph = Graph::new();
    let verdict = evaluate(baseline, patch_text, tasks, Some(&mut graph))?;
    let snapshot = if verdict.installed {
        Some(GraphSnapshot::capture(graph)?)
    } else {
        None
    };
    Ok((verdict, snapshot))
}

fn evaluate(
    (baseline, packet): (&Batch, &HookPacket),
    patch_text: &str,
    tasks: &[Task],
    graph: Option<&mut Graph>,
) -> Result<PatchVerdict, Error> {
    packet.validate()?;
    let patch = match HookPatch::install(patch_text) {
        Ok(p) => p,
        Err(e) => {
            return Ok(PatchVerdict {
                installed: false,
                refusal: Some(e.to_string()),
                reward: Reward::zero(),
                patched: Batch::new(),
                episodes: Vec::new(),
            });
        }
    };
    let mut hooks = HookRuntime::new(patch);
    // The packet the engineer conditioned on is what on_init and the pre-hint
    // rules read. Baseline signals are the patch's evidence, not its identity.
    hooks.on_init(packet);
    let _pre_hint = hooks.make_pre_hint(packet);
    let (patched, episodes) = run_batch(tasks, Some(&mut hooks), graph)?;
    let reward = reward(baseline, &patched);
    if !reward.delta.is_finite() {
        return Err(Error::Format(
            "rollout reward exceeds the finite score range".into(),
        ));
    }
    Ok(PatchVerdict {
        installed: true,
        refusal: None,
        reward,
        patched,
        episodes,
    })
}
