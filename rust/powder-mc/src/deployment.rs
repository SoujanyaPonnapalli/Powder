//! Joint Monte Carlo of a whole deployment: every RSM on shared fault
//! timelines, with gate RSMs (TiDB schema metadata, system tables) whose
//! outages stop every user RSM once they outlast a lease.
//!
//! A run simulates each RSM with the ordinary engine, one after another, on
//! the same run seed with [`SharedStreams`]: a machine carrying replicas of
//! several RSMs fails and recovers at the same instants in all of them, and
//! a region or AZ outage hits every RSM at once.  Each RSM's marginal law is
//! unchanged (the engine with independent seeds), so the mean over user RSMs
//! of their own availability is exactly what per-RSM scoring estimates; what
//! the joint run adds is the overlap with the gates.
//!
//! A user RSM is down at time t when it cannot commit itself, or some gate
//! has been unable to commit for longer than its lease at t (a gate episode
//! `[s, e)` with `e - s > lease` blocks `[s + lease, e)`; episodes are the
//! gate's maximal cannot-commit intervals).  Deployment availability of a
//! run is the mean over user RSMs of their up fraction over the horizon.
//! This is a final estimator only, not used by the optimizer.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::config::{Job, ResolvedJob};
use crate::sim::distributions::Seconds;
use crate::sim::simulator::{mix_seed, stream_key, SharedStreams, Simulator};

/// One RSM of the deployment: an ordinary job and where its nodes live.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentRsm {
    /// Cluster, protocol, strategy and network of this RSM (its `run` block
    /// is ignored: the deployment's settings apply).
    pub job: Job,
    /// Node ID -> physical machine name.  Nodes on the same machine name in
    /// different RSMs share that machine's fault stream.
    pub machines: HashMap<String, String>,
    /// Gates only: its name, and the lease its outages must outlast before
    /// they block the user RSMs (strictly exceeded, in seconds).
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub lease_seconds: Option<Seconds>,
}

/// A `mode: "deployment"` job.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentJob {
    pub mode: String,
    #[serde(default)]
    pub job_id: Option<String>,
    pub horizon_seconds: Seconds,
    pub num_runs: usize,
    /// Run `i` uses seed `base_seed + i` for every RSM.
    pub base_seed: u64,
    pub users: Vec<DeploymentRsm>,
    #[serde(default)]
    pub gates: Vec<DeploymentRsm>,
    /// Also return every run's users' mean unavailability (opt-in; for comparing one observed run with the model).
    #[serde(default)]
    pub record_runs: bool,
}

/// Mean and sample standard deviation of a per-run quantity.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
pub struct Moments {
    pub mean: f64,
    pub std: f64,
}

/// Per-gate outcome.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GateRecord {
    pub name: String,
    pub lease_seconds: Seconds,
    /// Fraction of the horizon the gate cannot commit.
    pub unavailability: Moments,
    /// Fraction of the horizon past the lease (what blocks users).
    pub tail: Moments,
}

/// Result of a deployment job.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeploymentRecord {
    pub num_runs: usize,
    pub num_users: usize,
    /// Per run: mean over user RSMs of availability with the gates.
    pub availability: Moments,
    /// Per run: mean over user RSMs of their own availability (no gates).
    pub user_availability: Moments,
    /// Per run: fraction of the horizon some gate is past its lease.
    pub gate_tail: Moments,
    /// Per run: mean over users of the time both the user and the gate tail
    /// are down, as a fraction of the horizon (the overlap the union removes).
    pub overlap: Moments,
    /// Per run: fraction of the horizon every user RSM can commit at once
    /// (and no gate is past its lease) -- "all RSMs must be up".
    pub all_up: Moments,
    /// The same without the gates: every user RSM up at once.
    pub all_users_up: Moments,
    pub gates: Vec<GateRecord>,
    /// Per user RSM, over runs: own availability and availability with gates.
    pub per_user_availability: Vec<f64>,
    pub per_user_joint_availability: Vec<f64>,
    /// With `record_runs`: per run, 1 - the users' mean own availability, in run order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub user_unavailability_runs: Vec<f64>,
}

#[derive(Default, Clone, Copy)]
struct Acc {
    n: f64,
    sum: f64,
    sum_sq: f64,
}

impl Acc {
    fn add(&mut self, x: f64) {
        self.n += 1.0;
        self.sum += x;
        self.sum_sq += x * x;
    }
    fn moments(&self) -> Moments {
        if self.n == 0.0 {
            return Moments::default();
        }
        let mean = self.sum / self.n;
        let var = if self.n > 1.0 {
            ((self.sum_sq - self.n * mean * mean) / (self.n - 1.0)).max(0.0)
        } else {
            0.0
        };
        Moments {
            mean,
            std: var.sqrt(),
        }
    }
}

fn measure(xs: &[(Seconds, Seconds)]) -> Seconds {
    xs.iter().map(|(s, e)| e - s).sum()
}

/// Union of sorted, disjoint interval lists.
fn union(a: &[(Seconds, Seconds)], b: &[(Seconds, Seconds)]) -> Vec<(Seconds, Seconds)> {
    let mut all: Vec<(Seconds, Seconds)> = a.iter().chain(b).copied().collect();
    all.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(Seconds, Seconds)> = Vec::with_capacity(all.len());
    for (s, e) in all {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Measure of the intersection of two sorted, disjoint interval lists.
fn overlap(a: &[(Seconds, Seconds)], b: &[(Seconds, Seconds)]) -> Seconds {
    let (mut i, mut j, mut total) = (0, 0, 0.0);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            total += hi - lo;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

/// Post-lease part of a gate's outage episodes.
fn tail(xs: &[(Seconds, Seconds)], lease: Seconds) -> Vec<(Seconds, Seconds)> {
    xs.iter()
        .filter(|(s, e)| e - s > lease)
        .map(|(s, e)| (s + lease, *e))
        .collect()
}

struct Member {
    resolved: ResolvedJob,
    template: crate::sim::cluster::ClusterState,
    sim: Simulator,
    local_key: u64,
}

fn member(rsm: &DeploymentRsm, index: usize, role: &str) -> Result<Member, String> {
    let resolved = rsm.job.resolve().map_err(|e| format!("{role} {index}: {}", e.0))?;
    if resolved.stratified.is_some() {
        return Err(format!("{role} {index}: stratified jobs cannot join a deployment"));
    }
    let template = resolved.build_cluster();
    for node in rsm.machines.keys() {
        if template.sym_of(node).is_none() {
            return Err(format!("{role} {index}: machine map names unknown node {node:?}"));
        }
    }
    let mut sim = Simulator::new(
        template.clone(),
        resolved.build_strategy(),
        resolved.build_protocol(),
        resolved.network_config.clone(),
        None,
        false,
    );
    sim.shared = Some(SharedStreams::new(&template, &rsm.machines));
    sim.metrics.record_intervals(true);
    Ok(Member {
        resolved,
        template,
        sim,
        local_key: stream_key(&format!("{role}:{index}")),
    })
}

/// One run of one RSM: its cannot-commit intervals.
fn simulate(m: &mut Member, run_seed: u64, horizon: Seconds) -> Vec<(Seconds, Seconds)> {
    m.sim.reset(
        &m.template,
        m.resolved.build_strategy(),
        m.resolved.build_protocol(),
        Some(mix_seed(run_seed, m.local_key)),
    );
    m.sim.shared.as_mut().expect("set in member()").run_seed = run_seed;
    m.sim.run_through(horizon);
    m.sim.metrics.intervals().expect("enabled in member()").to_vec()
}

/// Run a deployment job.
pub fn run_deployment(job: &DeploymentJob) -> Result<DeploymentRecord, String> {
    if job.mode != "deployment" {
        return Err("mode must be \"deployment\"".into());
    }
    let horizon = job.horizon_seconds;
    if !(horizon.is_finite() && horizon > 0.0) {
        return Err("horizon_seconds must be finite and positive".into());
    }
    if job.users.is_empty() {
        return Err("a deployment needs at least one user RSM".into());
    }
    let mut leases = Vec::new();
    for (i, g) in job.gates.iter().enumerate() {
        match g.lease_seconds {
            Some(l) if l.is_finite() && l >= 0.0 => leases.push(l),
            _ => return Err(format!("gate {i}: lease_seconds must be finite and >= 0")),
        }
    }
    let mut users = job
        .users
        .iter()
        .enumerate()
        .map(|(i, r)| member(r, i, "user"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut gates = job
        .gates
        .iter()
        .enumerate()
        .map(|(i, r)| member(r, i, "gate"))
        .collect::<Result<Vec<_>, _>>()?;

    let nu = users.len() as f64;
    let (mut joint, mut own, mut gate_tail, mut over) =
        (Acc::default(), Acc::default(), Acc::default(), Acc::default());
    let (mut all_up, mut all_users_up) = (Acc::default(), Acc::default());
    let mut g_unav = vec![Acc::default(); gates.len()];
    let mut g_tail = vec![Acc::default(); gates.len()];
    let mut per_own = vec![0.0; users.len()];
    let mut per_joint = vec![0.0; users.len()];
    let mut runs_out = Vec::with_capacity(if job.record_runs { job.num_runs } else { 0 });
    for r in 0..job.num_runs {
        let seed = job.base_seed.wrapping_add(r as u64);
        let mut blocked: Vec<(Seconds, Seconds)> = Vec::new();
        for (k, g) in gates.iter_mut().enumerate() {
            let iv = simulate(g, seed, horizon);
            let t = tail(&iv, leases[k]);
            g_unav[k].add(measure(&iv) / horizon);
            g_tail[k].add(measure(&t) / horizon);
            blocked = union(&blocked, &t);
        }
        let blocked_s = measure(&blocked);
        gate_tail.add(blocked_s / horizon);
        let (mut a_own, mut a_joint, mut a_over) = (0.0, 0.0, 0.0);
        let mut any_user: Vec<(Seconds, Seconds)> = Vec::new();
        for (u, m) in users.iter_mut().enumerate() {
            let iv = simulate(m, seed, horizon);
            let mine = measure(&iv);
            if !iv.is_empty() {
                any_user = union(&any_user, &iv);
            }
            let both = if blocked.is_empty() { 0.0 } else { overlap(&iv, &blocked) };
            let up_own = 1.0 - mine / horizon;
            let up_joint = 1.0 - (mine + blocked_s - both) / horizon;
            per_own[u] += up_own;
            per_joint[u] += up_joint;
            a_own += up_own;
            a_joint += up_joint;
            a_over += both / horizon;
        }
        own.add(a_own / nu);
        if job.record_runs {
            runs_out.push(1.0 - a_own / nu);
        }
        joint.add(a_joint / nu);
        over.add(a_over / nu);
        all_users_up.add(1.0 - measure(&any_user) / horizon);
        all_up.add(1.0 - measure(&union(&any_user, &blocked)) / horizon);
    }
    let n = job.num_runs.max(1) as f64;
    Ok(DeploymentRecord {
        num_runs: job.num_runs,
        num_users: users.len(),
        availability: joint.moments(),
        user_availability: own.moments(),
        gate_tail: gate_tail.moments(),
        overlap: over.moments(),
        all_up: all_up.moments(),
        all_users_up: all_users_up.moments(),
        gates: job
            .gates
            .iter()
            .enumerate()
            .map(|(k, g)| GateRecord {
                name: g.name.clone().unwrap_or_else(|| format!("gate{k}")),
                lease_seconds: leases[k],
                unavailability: g_unav[k].moments(),
                tail: g_tail[k].moments(),
            })
            .collect(),
        per_user_availability: per_own.iter().map(|x| x / n).collect(),
        per_user_joint_availability: per_joint.iter().map(|x| x / n).collect(),
        user_unavailability_runs: runs_out,
    })
}

/// Parse and run a deployment job given as JSON.
pub fn run_deployment_value(value: serde_json::Value) -> Result<DeploymentRecord, String> {
    let job: DeploymentJob = serde_json::from_value(value).map_err(|e| e.to_string())?;
    run_deployment(&job)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_algebra() {
        let a = [(0.0, 10.0), (20.0, 30.0)];
        let b = [(5.0, 25.0)];
        assert_eq!(union(&a, &b), vec![(0.0, 30.0)]);
        assert_eq!(overlap(&a, &b), 10.0);
        assert_eq!(tail(&[(0.0, 40.0), (100.0, 200.0)], 45.0), vec![(145.0, 200.0)]);
        assert_eq!(tail(&[(0.0, 45.0)], 45.0), vec![]); // strictly exceeded
        assert_eq!(measure(&union(&[], &[(1.0, 2.0)])), 1.0);
    }
}
