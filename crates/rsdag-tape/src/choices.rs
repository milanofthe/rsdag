//! Specialization over region choices, the one policy of everything that
//! specializes against them: [`Adaptive`](crate::Adaptive) for a program
//! evaluated point by point, the function bodies ([`crate::variant`]) for
//! their instances.
//!
//! A model branches by operating region (`Select`), and evaluating it
//! computes both arms. A trace of the choices taken shortens it
//! ([`Tape::specialize`](crate::Tape::specialize),
//! [`Tape::specialize_main`](crate::Tape::specialize_main)), guarded: where
//! a guard fails, the evaluation runs again on the full form and the result
//! is the same, bit for bit. What changes is only what pays, and a
//! `Specializer` decides it: when to trace and to build, that a select
//! seen flipping is unpinned for good, when to compile, which form serves,
//! and that choices flipping too often turn specialization off. Its owner
//! evaluates, traces, builds and keeps the forms, by the version it hands
//! out.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::constants::PERCENT;

/// When specializing against the choices pays. The defaults are what a
/// circuit simulator's Newton loop measured best with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChoicePolicy {
    /// Specialize over region choices at all.
    pub enabled: bool,
    /// Below this many `Select`s the shortening cannot pay for its guards.
    pub min_selects: usize,
    /// A specialization must remove this percentage of the instructions.
    pub min_shrink_pct: usize,
    /// Evaluations that must run flip-free before a specialization is
    /// rebuilt (rebuilding is O(tape); a cold Newton cascade hops regions).
    pub flip_cooldown: u64,
    /// Choices thrash, and specialization goes off, once at least
    /// `thrash_flips` specializations were dropped and their flips came at
    /// one per fewer than `thrash_evals` evaluations.
    pub thrash_flips: u64,
    pub thrash_evals: u64,
    /// Guard-holding evaluations before a specialization is compiled.
    pub compile_after: u64,
    /// Compiles a specialization may spend across region flips.
    pub compile_budget: u32,
    /// Next to compiled code of the full form, the interpreted
    /// specialization serves only when this many times shorter (an
    /// interpreted op costs about this many compiled ones).
    pub interp_cost: usize,
}

impl Default for ChoicePolicy {
    fn default() -> Self {
        ChoicePolicy::DEFAULT
    }
}

impl ChoicePolicy {
    pub(crate) fn interpreted_serves(&self, ops: usize, full: usize, compiled: bool) -> bool {
        !compiled || ops * self.interp_cost <= full
    }
}

pub(crate) enum Outcome {
    Full {
        evals: u64,
        may_trace: bool,
    },
    Held {
        ver: u64,
        evals: u64,
        compiled: bool,
    },
    Failed {
        ver: u64,
        evals: u64,
        flips: u64,
    },
}

pub(crate) enum Action<S> {
    None,
    Trace(TraceGuard<S>),
    Compile(CompileGuard<S>, S),
}

pub(crate) struct TraceGuard<S> {
    driver: Option<Arc<ChoiceDriver<S>>>,
}

impl<S> TraceGuard<S> {
    fn new(driver: Arc<ChoiceDriver<S>>) -> Self {
        TraceGuard {
            driver: Some(driver),
        }
    }

    pub(crate) fn learn<'t>(
        mut self,
        policy: &ChoicePolicy,
        traces: impl IntoIterator<Item = &'t [u8]>,
        full: usize,
        build: impl FnOnce(&[u8], &[bool]) -> (S, usize),
    ) -> Option<(u64, S)>
    where
        S: Clone,
    {
        let driver = self.driver.take().expect("trace guard already consumed");
        driver.learn(policy, traces, full, build)
    }
}

impl<S> Drop for TraceGuard<S> {
    fn drop(&mut self) {
        if let Some(driver) = self.driver.take() {
            driver.cancel_trace();
        }
    }
}

pub(crate) struct CompileGuard<S> {
    driver: Option<Arc<ChoiceDriver<S>>>,
    ver: u64,
}

impl<S> CompileGuard<S> {
    fn new(driver: Arc<ChoiceDriver<S>>, ver: u64) -> Self {
        CompileGuard {
            driver: Some(driver),
            ver,
        }
    }

    pub(crate) fn landed(mut self) -> bool
    where
        S: Clone,
    {
        let driver = self.driver.take().expect("compile guard already consumed");
        driver.landed(self.ver)
    }
}

impl<S> Drop for CompileGuard<S> {
    fn drop(&mut self) {
        if let Some(driver) = self.driver.take() {
            driver.cancel_compile();
        }
    }
}

pub(crate) struct ChoiceDriver<S> {
    n_selects: usize,
    off: AtomicBool,
    has_current: AtomicBool,
    current: RwLock<Option<(u64, S)>>,
    learned: Mutex<Specializer>,
}

impl<S> ChoiceDriver<S> {
    fn cancel_trace(&self) {
        self.learned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trace_on_its_way = false;
    }

    fn cancel_compile(&self) {
        self.learned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .compiling = false;
    }
}

impl<S: Clone> ChoiceDriver<S> {
    pub(crate) fn new(selects: usize) -> Self {
        ChoiceDriver {
            n_selects: selects,
            off: AtomicBool::new(false),
            has_current: AtomicBool::new(false),
            current: RwLock::new(None),
            learned: Mutex::new(Specializer::new(selects)),
        }
    }

    pub(crate) fn is_off(&self) -> bool {
        self.off.load(Ordering::Acquire)
    }

    pub(crate) fn eligible(&self, policy: &ChoicePolicy) -> bool {
        policy.enabled && self.n_selects >= policy.min_selects && !self.is_off()
    }

    pub(crate) fn current(&self) -> Option<(u64, S)> {
        if !self.has_current.load(Ordering::Acquire) {
            return None;
        }
        self.current
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn try_stats(&self) -> Option<(u64, u64, bool)> {
        let st = self.learned.try_lock().ok()?;
        Some((st.built, st.flips, st.off))
    }

    pub(crate) fn ran(&self, n: u64) {
        if let Ok(mut st) = self.learned.try_lock() {
            st.ran(n);
        }
    }

    pub(crate) fn cool(&self, policy: &ChoicePolicy) {
        self.learned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cool(policy);
    }

    fn landed(&self, ver: u64) -> bool {
        self.learned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .landed(ver)
    }

    fn learn<'t>(
        &self,
        policy: &ChoicePolicy,
        traces: impl IntoIterator<Item = &'t [u8]>,
        full: usize,
        build: impl FnOnce(&[u8], &[bool]) -> (S, usize),
    ) -> Option<(u64, S)> {
        let mut st = self.learned.lock().unwrap_or_else(|e| e.into_inner());
        let built = st.learn(policy, traces, full, build);
        let mut cur = self.current.write().unwrap_or_else(|e| e.into_inner());
        if let Some((ver, spec)) = built {
            *cur = Some((ver, spec.clone()));
            self.has_current.store(true, Ordering::Release);
            if st.off {
                self.off.store(true, Ordering::Release);
            }
            return Some((ver, spec));
        }
        if st.current().is_none() {
            *cur = None;
            self.has_current.store(false, Ordering::Release);
        }
        if st.off {
            self.off.store(true, Ordering::Release);
        }
        None
    }

    pub(crate) fn observe(
        self: &Arc<Self>,
        policy: &ChoicePolicy,
        outcome: Outcome,
        blocking: bool,
        can_compile: bool,
        status: impl FnOnce(&S) -> (bool, bool),
    ) -> Action<S> {
        let mut st = if blocking {
            self.learned.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            let Ok(st) = self.learned.try_lock() else {
                return Action::None;
            };
            st
        };
        match outcome {
            Outcome::Failed { ver, evals, flips } => {
                if evals > 0 {
                    st.ran(evals);
                }
                let trace = st.failed(policy, ver, flips);
                if st.current().is_none() {
                    *self.current.write().unwrap_or_else(|e| e.into_inner()) = None;
                    self.has_current.store(false, Ordering::Release);
                }
                if st.off {
                    self.off.store(true, Ordering::Release);
                }
                if trace {
                    Action::Trace(TraceGuard::new(self.clone()))
                } else {
                    Action::None
                }
            }
            Outcome::Held {
                ver,
                evals,
                compiled,
            } => {
                st.ran(evals);
                st.held(ver, evals);
                if compiled || !can_compile {
                    return Action::None;
                }
                self.compile_due_locked(&mut st, policy, status)
                    .map_or(Action::None, |(g, s)| Action::Compile(g, s))
            }
            Outcome::Full { evals, may_trace } => {
                st.ran(evals);
                if may_trace && st.due(policy) {
                    return Action::Trace(TraceGuard::new(self.clone()));
                }
                if !can_compile {
                    return Action::None;
                }
                self.compile_due_locked(&mut st, policy, status)
                    .map_or(Action::None, |(g, s)| Action::Compile(g, s))
            }
        }
    }

    pub(crate) fn compile_due(
        self: &Arc<Self>,
        policy: &ChoicePolicy,
        status: impl FnOnce(&S) -> (bool, bool),
    ) -> Option<(CompileGuard<S>, S)> {
        let mut st = self.learned.lock().unwrap_or_else(|e| e.into_inner());
        self.compile_due_locked(&mut st, policy, status)
    }

    fn compile_due_locked(
        self: &Arc<Self>,
        st: &mut Specializer,
        policy: &ChoicePolicy,
        status: impl FnOnce(&S) -> (bool, bool),
    ) -> Option<(CompileGuard<S>, S)> {
        st.current()?;
        let (at, spec) = self.current()?;
        let (compiled, serves) = status(&spec);
        let have = compiled.then_some(at);
        let ver = st.compile_due(policy, have, serves)?;
        Some((CompileGuard::new(self.clone(), ver), spec))
    }
}

#[derive(Default)]
struct Specializer {
    n_selects: usize,
    held_trace: Vec<u8>,
    unpinned: Vec<bool>,
    evals: u64,
    flips: u64,
    region_changes: u64,
    cooldown_until: u64,
    off: bool,
    version: u64,
    has_current: bool,
    built: u64,
    held_since_built: u64,
    compiles: u32,
    compiling: bool,
    trace_on_its_way: bool,
}

impl Specializer {
    fn new(selects: usize) -> Specializer {
        Specializer {
            n_selects: selects,
            unpinned: vec![false; selects],
            ..Specializer::default()
        }
    }

    fn current(&self) -> Option<u64> {
        (self.has_current && !self.off).then_some(self.version)
    }

    fn ran(&mut self, n: u64) {
        self.evals += n;
    }

    fn held(&mut self, version: u64, n: u64) {
        if self.current() == Some(version) {
            self.held_since_built += n;
        }
    }

    fn failed(&mut self, policy: &ChoicePolicy, version: u64, n: u64) -> bool {
        if self.current() != Some(version) {
            return false;
        }
        self.has_current = false;
        self.version += 1;
        self.held_since_built = 0;
        self.cool(policy);
        self.flips += n;
        self.region_changes += 1;
        rsprobe::add!("specializations dropped", 1);
        if self.region_changes >= policy.thrash_flips
            && self.evals < self.flips * policy.thrash_evals
        {
            self.turn_off("choices thrash");
            return false;
        }
        self.claim_trace()
    }

    fn due(&mut self, policy: &ChoicePolicy) -> bool {
        policy.enabled
            && self.n_selects >= policy.min_selects
            && self.current().is_none()
            && self.ready()
            && self.claim_trace()
    }

    fn cool(&mut self, policy: &ChoicePolicy) {
        self.cooldown_until = self.evals + policy.flip_cooldown;
    }

    fn ready(&self) -> bool {
        !self.off && self.evals >= self.cooldown_until
    }

    fn claim_trace(&mut self) -> bool {
        !std::mem::replace(&mut self.trace_on_its_way, true)
    }

    fn learn<'t, S>(
        &mut self,
        policy: &ChoicePolicy,
        traces: impl IntoIterator<Item = &'t [u8]>,
        full: usize,
        build: impl FnOnce(&[u8], &[bool]) -> (S, usize),
    ) -> Option<(u64, S)> {
        self.trace_on_its_way = false;
        for t in traces {
            self.observe(t);
        }
        if self.current().is_some() || !self.ready() {
            return None;
        }
        let pin: Vec<bool> = self.unpinned.iter().map(|&u| !u).collect();
        let (spec, ops) = build(&self.held_trace, &pin);
        if ops * PERCENT > full * (PERCENT - policy.min_shrink_pct.min(PERCENT)) {
            self.turn_off(&format!("shrink too small, {ops} of {full} ops"));
            return None;
        }
        rsprobe::add!("specializations built", 1);
        rsprobe::debug!("specialized over run-time choices, {ops} of {full} ops");
        self.built += 1;
        self.version += 1;
        self.has_current = true;
        self.held_since_built = 0;
        Some((self.version, spec))
    }

    fn observe(&mut self, trace: &[u8]) {
        if self.held_trace.len() == trace.len() {
            for (u, (a, b)) in self
                .unpinned
                .iter_mut()
                .zip(self.held_trace.iter().zip(trace))
            {
                *u |= a != b;
            }
        }
        self.held_trace.clear();
        self.held_trace.extend_from_slice(trace);
    }

    fn compile_due(
        &mut self,
        policy: &ChoicePolicy,
        have: Option<u64>,
        serves: bool,
    ) -> Option<u64> {
        let v = self.current()?;
        if have == Some(v)
            || self.compiling
            || (serves && self.held_since_built < policy.compile_after)
            || self.compiles >= policy.compile_budget
        {
            return None;
        }
        self.compiling = true;
        self.compiles += 1;
        Some(v)
    }

    fn landed(&mut self, version: u64) -> bool {
        self.compiling = false;
        self.current() == Some(version)
    }

    fn turn_off(&mut self, why: &str) {
        self.off = true;
        self.has_current = false;
        rsprobe::add!("specializations off", 1);
        rsprobe::debug!(
            "specialization over run-time choices off ({why}), {} flips in {} evaluations",
            self.flips,
            self.evals
        );
    }
}
