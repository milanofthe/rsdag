//! A hot program on the fastest backend that serves it, switched per call.
//!
//! Three backends evaluate one tape, and every one is bit-exact against the
//! others, so switching mid-solve is sound:
//!
//! 1. **Native code**, when a [`Compiler`] is given (`rsdag-jit` has one):
//!    after a few evaluations the tape is compiled in the background; once
//!    it lands it wins. A large tape, one whose interpreted pass is long,
//!    is compiled at once, and its passes wait for the compile rather than
//!    interpret alongside it.
//! 2. **Choice specialization** (interpreter): models branch by operating
//!    region (`Select`) and the full tape evaluates both arms. After a
//!    traced evaluation the tape is shortened against the current choices
//!    ([`Tape::specialize`]) and runs guarded, under the policy of
//!    [`crate::choices`]: a region flip retraces and respecializes, a
//!    select seen flipping is unpinned for good, a tape whose choices
//!    thrash opts out, and a specialization that holds is compiled too.
//! 3. **The interpreter**, always correct, always available.
//!
//! The prolog/main split runs in episodes: [`Adaptive::eval_prolog`] once
//! per parameter binding, [`Adaptive::eval_main`] per iteration over the
//! same buffer. The interpreter and the native code share the state layout
//! ([`Program::state_len`]), so an episode moves from one to the other at any
//! time; only a specialized episode is tied to its specialization, and
//! falls back to the full tape when a region flips.
//!
//! Each pass adds one to `evals interpreted`, `evals native` or `evals
//! specialized` at the caller's rsprobe node, by the form that ran it (a
//! specialized pass whose guards fail counts on the full form too).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use std::time::Duration;

use rsprobe::Instant;

use crate::choices::{Action, ChoiceDriver, ChoicePolicy, CompileGuard, Outcome, TraceGuard};
use crate::{Program, SpecializedTape, Tape};

/// Native code for [`Adaptive`], from outside the core: `rsdag-jit`
/// implements it; without one the interpreter and its specialization serve.
pub trait Compiler: Send + Sync {
    /// `tape` as native code, keeping the slots `live` in the work array
    /// after a run (the prolog guards of a specialization are read there);
    /// `None` when it cannot be compiled.
    fn compile(&self, tape: &Tape, live: &[u32]) -> Option<Box<dyn Program>>;
    /// Run `job` in the background.
    fn submit(&self, job: Box<dyn FnOnce() + Send>) {
        rspool::background::submit(job);
    }
}

type Native = Arc<dyn Program>;

/// When to compile and when to specialize. The defaults are what a circuit
/// simulator's Newton loop measured best with.
#[derive(Clone, Debug)]
pub struct Policy {
    /// Compile natively at all.
    pub jit: bool,
    /// Evaluations before the background compile is kicked off: a couple of
    /// interpreted passes filter out one-shot tapes.
    pub kick_after: u32,
    /// Whether a pass waits for the native code rather than interpret
    /// where that is expected to finish it sooner: while the compile is in
    /// flight, a pass waits when the compile's expected remainder is
    /// shorter than an interpreted pass (the slowest so far, before any
    /// the tape's ops times [`INTERPRETED_NS_PER_OP`](crate::constants::INTERPRETED_NS_PER_OP)),
    /// at most as long as that pass, before it interprets; and a tape whose
    /// one interpreted pass is expected to cost more than its whole compile
    /// ([`COMPILE_NS_PER_OP`](crate::constants::COMPILE_NS_PER_OP) per op of
    /// it and its bodies) has the compile kicked at its first pass. A pass
    /// so loses at most what it would have spent interpreting.
    pub wait: bool,
    /// How the program specializes over its region choices (its bodies'
    /// are [`VariantPolicy::choices`](crate::variant::VariantPolicy::choices)).
    pub choices: ChoicePolicy,
    /// How the program's bodies specialize per parameter binding. Where
    /// the program is compiled, the compiled form builds the variants (on
    /// the compiler's background queue) and the interpreted one runs its
    /// bodies whole meanwhile; without, the interpreter specializes.
    pub variants: crate::variant::VariantPolicy,
}

impl Default for Policy {
    fn default() -> Self {
        Policy::DEFAULT
    }
}

struct Jit {
    compiled: Pending<Option<Native>>,
    kicked: AtomicBool,
    evals: AtomicU32,
    slowest_interpreted_pass_ns: AtomicU64,
    pass_prior: Duration,
    compile_expected: Duration,
    kicked_at: OnceLock<Instant>,
}

struct SpecEntry {
    tape: SpecializedTape,
    native: OnceLock<Native>,
}

fn with_work(
    needed: usize,
    state_len: usize,
    copy_in: bool,
    copy_out: bool,
    work: &mut [f64],
    f: impl FnOnce(&mut [f64]),
) {
    if work.len() >= needed {
        f(work);
        return;
    }
    rsdag_graph::scratch::with_len(needed, 0.0, |w| {
        if copy_in {
            w[..state_len].copy_from_slice(&work[..state_len]);
        }
        f(w);
        if copy_out {
            work[..state_len].copy_from_slice(&w[..state_len]);
        }
    });
}

fn eval_spec_native_into(
    native: &dyn Program,
    sp: &SpecializedTape,
    main: bool,
    inputs: &[f64],
    work: &mut [f64],
    out: &mut [f64],
) -> bool {
    let state_len = native.state_len();
    let mut ok = false;
    with_work(native.work_len(), state_len, main, false, work, |w| {
        rsdag_graph::scratch::with_len(native.out_len(), 0.0, |buf| {
            if main {
                native.eval_main_into(inputs, w, buf);
            } else {
                native.eval_into(inputs, w, buf);
            }
            ok = sp.holds(&buf[sp.n_real()..]);
            if ok {
                out.copy_from_slice(&buf[..sp.n_real()]);
            }
        });
    });
    ok
}

/// What an [`Adaptive`] has done so far (see [`Adaptive::stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// The full tape's native code has landed.
    pub native: bool,
    /// Specializations built, and region flips seen.
    pub specializations: u64,
    pub flips: u64,
    /// A specialization runs as native code now.
    pub spec_native: bool,
    /// Specialization is off for this tape (thrash, or too little shrink).
    pub spec_off: bool,
}

/// Which specialization, if any, prepared an episode's buffer (see
/// [`Adaptive::eval_prolog`]), and the forms it saw (see
/// [`Adaptive::eval_main`]). The full tape and its native code share their
/// layout, so they are one kind of episode.
#[derive(Clone)]
pub struct Episode {
    kind: Kind,
    forms_epoch: u64,
}

#[derive(Clone)]
enum Kind {
    Full,
    SpecInterp(Arc<SpecEntry>, u64),
    SpecNative(Native, Arc<SpecEntry>, u64),
}

/// A tape and its accelerated forms, arbitrated per call.
pub struct Adaptive {
    tape: Arc<Tape>,
    policy: Policy,
    compiler: Option<Arc<dyn Compiler>>,
    spec: Option<Arc<ChoiceDriver<Arc<SpecEntry>>>>,
    jit: Arc<Jit>,
}

impl Adaptive {
    /// `compiler` supplies the native code; without it the interpreter and
    /// its specialization serve.
    pub fn new(mut tape: Tape, policy: Policy, compiler: Option<Arc<dyn Compiler>>) -> Adaptive {
        let submit = compiler.clone().map(|c| -> crate::Submit {
            Arc::new(move |job: Box<dyn FnOnce() + Send>| c.submit(job))
        });
        let compiled = policy.jit && compiler.is_some();
        tape.with_backend(&crate::BodyBackend {
            submit,
            variants: Some(crate::variant::VariantPolicy {
                interpreted: policy.variants.interpreted && !compiled,
                ..policy.variants
            }),
            ..crate::BodyBackend::default()
        });
        let driver = ChoiceDriver::new(tape.n_selects());
        let spec = driver.eligible(&policy.choices).then(|| Arc::new(driver));
        let (pass_prior, compile_expected) = expected(&tape);
        Adaptive {
            tape: Arc::new(tape),
            policy,
            compiler,
            spec,
            jit: Arc::new(Jit {
                compiled: Pending::new(),
                kicked: AtomicBool::new(false),
                evals: AtomicU32::new(0),
                slowest_interpreted_pass_ns: AtomicU64::new(0),
                pass_prior,
                compile_expected,
                kicked_at: OnceLock::new(),
            }),
        }
    }

    pub fn tape(&self) -> &Tape {
        &self.tape
    }

    /// Work buffer length required by the active full form (at least
    /// `self.tape().work_len()`).
    pub fn work_len(&self) -> usize {
        self.native()
            .map_or(0, Program::work_len)
            .max(self.tape.work_len())
    }

    /// Number of outputs written by evaluation.
    pub fn out_len(&self) -> usize {
        self.tape.out_len()
    }

    /// What the program has done so far (diagnostics; the specialization
    /// counters are read only when no evaluation holds them).
    pub fn stats(&self) -> Stats {
        let mut s = Stats {
            native: self.native().is_some(),
            ..Stats::default()
        };
        if let Some(driver) = &self.spec {
            if let Some((built, flips, off)) = driver.try_stats() {
                s.specializations = built;
                s.flips = flips;
                s.spec_off = off;
            }
            s.spec_native = driver
                .current()
                .is_some_and(|(_, entry)| entry.native.get().is_some());
        }
        s
    }

    /// The native code of the full tape, once compiled.
    pub fn native(&self) -> Option<&dyn Program> {
        self.jit.compiled.get().and_then(Option::as_deref)
    }

    fn forms_epoch(&self) -> u64 {
        let native = self.jit.compiled.get().is_some();
        self.tape.forms_epoch().wrapping_add(u64::from(native))
    }

    /// The whole program on the best rung into caller-owned slices with no
    /// allocation after warm-up: native specialization, native full tape,
    /// interpreted specialization, interpreter.
    pub fn eval_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        assert!(work.len() >= self.tape.work_len(), "work buffer too short");
        assert_eq!(out.len(), self.out_len(), "output buffer of the wrong size");
        self.maybe_kick();
        self.await_native();
        let clock = self.clock();
        self.eval_rung_into(inputs, work, out);
        self.clocked(clock);
    }

    /// The whole program on the best rung: native specialization, native
    /// full tape, interpreted specialization, interpreter.
    pub fn eval(&self, inputs: &[f64], work: &mut Vec<f64>, out: &mut Vec<f64>) {
        crate::tape::grow_work_and_size_out(self.work_len(), work, Some((self.out_len(), out)));
        self.eval_into(inputs, work, out);
    }

    fn observe_spec(
        &self,
        driver: &Arc<ChoiceDriver<Arc<SpecEntry>>>,
        outcome: Outcome,
        blocking: bool,
        can_compile: bool,
    ) -> Option<TraceGuard<Arc<SpecEntry>>> {
        match driver.observe(&self.policy.choices, outcome, blocking, can_compile, |e| {
            (e.native.get().is_some(), self.interpreted_serves(&e.tape))
        }) {
            Action::Trace(guard) => Some(guard),
            Action::Compile(guard, entry) => {
                self.submit_compile(guard, entry);
                None
            }
            Action::None => None,
        }
    }

    // https://github.com/milanofthe/rsdag/issues/242
    fn eval_rung_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        let Some(driver) = self.spec.as_ref().filter(|d| !d.is_off()) else {
            self.eval_full_into(inputs, work, out);
            return;
        };
        let can_compile = self.policy.jit && self.compiler.is_some();
        let Some((ver, entry)) = driver.current() else {
            let outcome = Outcome::Full {
                evals: 1,
                may_trace: true,
            };
            if let Some(guard) = self.observe_spec(driver, outcome, false, can_compile) {
                self.retrace(guard, inputs, work, out);
            } else {
                self.eval_full_into(inputs, work, out);
            }
            return;
        };
        let (held, compiled) = if let Some(native) = entry.native.get() {
            rsprobe::add!("evals specialized", 1);
            (
                eval_spec_native_into(&**native, &entry.tape, false, inputs, work, out),
                true,
            )
        } else if self.interpreted_serves(&entry.tape) {
            rsprobe::add!("evals specialized", 1);
            let mut ok = false;
            with_work(entry.tape.tape().work_len(), 0, false, false, work, |w| {
                ok = entry.tape.eval_into(inputs, w, out);
            });
            (ok, false)
        } else {
            let outcome = Outcome::Full {
                evals: 1,
                may_trace: false,
            };
            self.observe_spec(driver, outcome, false, can_compile);
            self.eval_full_into(inputs, work, out);
            return;
        };
        if held {
            let outcome = Outcome::Held {
                ver,
                evals: 1,
                compiled,
            };
            self.observe_spec(driver, outcome, false, can_compile);
        } else {
            self.on_flip(driver, ver, 1, inputs, work, out);
        }
    }

    fn eval_full_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        match self.native() {
            Some(native) => {
                rsprobe::add!("evals native", 1);
                with_work(
                    native.work_len(),
                    native.state_len(),
                    false,
                    true,
                    work,
                    |w| native.eval_into(inputs, w, out),
                );
            }
            None => {
                rsprobe::add!("evals interpreted", 1);
                self.tape.eval_into(inputs, work, out);
            }
        }
    }

    fn interpreted_serves(&self, sp: &SpecializedTape) -> bool {
        let (ops, full) = (sp.n_ops(), self.tape.n_ops());
        self.policy
            .choices
            .interpreted_serves(ops, full, self.native().is_some())
    }

    /// Phase 1 of an episode into a caller-owned `work` slice with no
    /// allocation after warm-up.
    pub fn eval_prolog_into(&self, inputs: &[f64], work: &mut [f64]) -> Episode {
        assert!(work.len() >= self.tape.work_len(), "work buffer too short");
        self.maybe_kick();
        self.await_native();
        let clock = self.clock();
        let ep = self.prolog_rung_into(inputs, work);
        self.clocked(clock);
        ep
    }

    /// Phase 1 of an episode: prepare `work` for the main passes and name
    /// the backend that prepared it, which [`eval_main`](Self::eval_main)
    /// stays compatible with.
    pub fn eval_prolog(&self, inputs: &[f64], work: &mut Vec<f64>) -> Episode {
        crate::tape::grow_work_and_size_out(self.work_len(), work, None);
        self.eval_prolog_into(inputs, work)
    }

    fn prolog_rung_into(&self, inputs: &[f64], work: &mut [f64]) -> Episode {
        let forms_epoch_before_prolog = self.forms_epoch();
        if let Some(driver) = self.spec.as_ref().filter(|d| !d.is_off()) {
            if let Some(kind) = self.spec_prolog_into(driver, inputs, work) {
                return Episode {
                    kind,
                    forms_epoch: forms_epoch_before_prolog,
                };
            }
        }
        self.full_prolog_into(inputs, work);
        Episode {
            kind: Kind::Full,
            forms_epoch: forms_epoch_before_prolog,
        }
    }

    fn spec_prolog_into(
        &self,
        driver: &Arc<ChoiceDriver<Arc<SpecEntry>>>,
        inputs: &[f64],
        work: &mut [f64],
    ) -> Option<Kind> {
        let (ver, entry) = match driver.current() {
            Some(cur) => {
                driver.ran(1);
                cur
            }
            None => {
                let outcome = Outcome::Full {
                    evals: 1,
                    may_trace: true,
                };
                let guard = self.observe_spec(driver, outcome, false, false)?;
                rsdag_graph::scratch::with_len(self.out_len(), 0.0, |o| {
                    self.retrace(guard, inputs, work, o);
                });
                driver.current()?
            }
        };
        let sp = &entry.tape;
        let sp_state = sp.tape().state_len();
        if work.len() < sp_state {
            return None;
        }
        if let Some(native) = entry.native.get() {
            let mut ok = false;
            with_work(native.work_len(), sp_state, false, true, work, |w| {
                native.eval_prolog_into(inputs, w);
                ok = sp.check_prolog_guards(inputs, w);
            });
            if ok {
                return Some(Kind::SpecNative(native.clone(), entry, ver));
            }
        } else if !self.interpreted_serves(sp) {
            return None;
        } else {
            let mut ok = false;
            with_work(sp.tape().work_len(), sp_state, false, true, work, |w| {
                ok = sp.eval_prolog_into(inputs, w);
            });
            if ok {
                return Some(Kind::SpecInterp(entry, ver));
            }
        }
        rsdag_graph::scratch::with_len(self.out_len(), 0.0, |o| {
            self.on_flip(driver, ver, 0, inputs, work, o);
        });
        Some(Kind::Full)
    }

    fn full_prolog_into(&self, inputs: &[f64], work: &mut [f64]) {
        match self.native() {
            Some(native) => {
                with_work(
                    native.work_len(),
                    native.state_len(),
                    false,
                    true,
                    work,
                    |w| native.eval_prolog_into(inputs, w),
                );
            }
            None => self.tape.eval_prolog_into(inputs, work),
        }
    }

    /// Phase 2 into caller-owned slices with no allocation after warm-up:
    /// a main pass over the buffer the episode's prolog prepared.
    pub fn eval_main_into(
        &self,
        ep: &mut Episode,
        inputs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) {
        assert!(work.len() >= self.tape.work_len(), "work buffer too short");
        assert_eq!(out.len(), self.out_len(), "output buffer of the wrong size");
        self.maybe_kick();
        self.await_native();
        let clock = self.clock();
        self.main_rung_into(ep, inputs, work, out);
        self.clocked(clock);
    }

    /// Phase 2: a main pass over the buffer the episode's prolog prepared.
    /// A region flip under a specialization moves the episode to the full
    /// tape (the retrace that handles the flip leaves the full tape's state
    /// in `work`), for its remainder. `inputs` hold the binding the prolog
    /// ran at, so the episode may run it again when a faster form lands:
    /// the native code, or a function body's variant (see
    /// [`Tape::forms_epoch`]).
    pub fn eval_main(
        &self,
        ep: &mut Episode,
        inputs: &[f64],
        work: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) {
        crate::tape::grow_work_and_size_out(self.work_len(), work, Some((self.out_len(), out)));
        self.eval_main_into(ep, inputs, work, out);
    }

    // https://github.com/milanofthe/rsdag/issues/242
    fn main_rung_into(&self, ep: &mut Episode, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        if self.forms_epoch() != ep.forms_epoch {
            *ep = self.eval_prolog_into(inputs, work);
        }
        match &ep.kind {
            Kind::SpecNative(native, entry, ver) => {
                rsprobe::add!("evals specialized", 1);
                if eval_spec_native_into(&**native, &entry.tape, true, inputs, work, out) {
                    return;
                }
                self.flip_retrace(*ver, inputs, work, out);
                ep.kind = Kind::Full;
            }
            Kind::SpecInterp(entry, ver) => {
                rsprobe::add!("evals specialized", 1);
                let mut ok = false;
                with_work(
                    entry.tape.tape().work_len(),
                    entry.tape.tape().state_len(),
                    true,
                    false,
                    work,
                    |w| ok = entry.tape.eval_main_into(inputs, w, out),
                );
                if ok {
                    if let Some(driver) = &self.spec {
                        let outcome = Outcome::Held {
                            ver: *ver,
                            evals: 1,
                            compiled: false,
                        };
                        let can_compile = self.policy.jit && self.compiler.is_some();
                        self.observe_spec(driver, outcome, false, can_compile);
                    }
                    return;
                }
                self.flip_retrace(*ver, inputs, work, out);
                ep.kind = Kind::Full;
            }
            Kind::Full => match self.native() {
                Some(native) => {
                    rsprobe::add!("evals native", 1);
                    with_work(
                        native.work_len(),
                        native.state_len(),
                        true,
                        false,
                        work,
                        |w| native.eval_main_into(inputs, w, out),
                    );
                }
                None => {
                    rsprobe::add!("evals interpreted", 1);
                    self.tape.eval_main_into(inputs, work, out);
                }
            },
        }
    }

    fn retrace(
        &self,
        guard: TraceGuard<Arc<SpecEntry>>,
        inputs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) {
        rsdag_graph::scratch::with(|fresh: &mut Vec<u8>| {
            fresh.clear();
            rsprobe::add!("evals interpreted", 1);
            self.tape.eval_with_into(inputs, work, out, fresh);
            let tape = &self.tape;
            guard.learn(&self.policy.choices, [&fresh[..]], tape.n_ops(), |t, p| {
                let sp = tape.specialize(t, p);
                let ops = sp.n_ops();
                (
                    Arc::new(SpecEntry {
                        tape: sp,
                        native: OnceLock::new(),
                    }),
                    ops,
                )
            });
        });
    }

    fn flip_retrace(&self, ver: u64, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        match &self.spec {
            Some(driver) => self.on_flip(driver, ver, 0, inputs, work, out),
            None => {
                rsprobe::add!("evals interpreted", 1);
                self.tape.eval_into(inputs, work, out)
            }
        }
    }

    fn on_flip(
        &self,
        driver: &Arc<ChoiceDriver<Arc<SpecEntry>>>,
        ver: u64,
        evals: u64,
        inputs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) {
        let outcome = Outcome::Failed {
            ver,
            evals,
            flips: 1,
        };
        if let Some(guard) = self.observe_spec(driver, outcome, true, false) {
            self.retrace(guard, inputs, work, out);
        } else {
            self.eval_full_into(inputs, work, out);
        }
    }

    // https://github.com/milanofthe/rspool/pull/39
    fn submit_compile(&self, guard: CompileGuard<Arc<SpecEntry>>, entry: Arc<SpecEntry>) {
        let Some(compiler) = self.compiler.clone().filter(|_| self.policy.jit) else {
            return;
        };
        let c = compiler.clone();
        compiler.submit(Box::new(move || {
            let materialized_guard_slots: Vec<u32> =
                entry.tape.prolog_guards().iter().map(|&(s, _)| s).collect();
            let compiled = c.compile(entry.tape.tape(), &materialized_guard_slots);
            if let (true, Some(compiled)) = (guard.landed(), compiled) {
                rsprobe::debug!("specialized tape compiled, native backend active");
                let _ = entry.native.set(Arc::from(compiled));
            }
        }));
    }

    fn pass(&self) -> Duration {
        match self.jit.slowest_interpreted_pass_ns.load(Ordering::Relaxed) {
            0 => self.jit.pass_prior,
            ns => Duration::from_nanos(ns),
        }
    }

    fn clock(&self) -> Option<Instant> {
        let timed = self.policy.jit
            && self.policy.wait
            && self.compiler.is_some()
            && self.jit.compiled.get().is_none();
        timed.then(Instant::now)
    }

    fn clocked(&self, clock: Option<Instant>) {
        if let Some(t) = clock {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.jit
                .slowest_interpreted_pass_ns
                .fetch_max(ns, Ordering::Relaxed);
        }
    }

    fn await_native(&self) {
        let Some(kicked) = self.jit.kicked_at.get() else {
            return;
        };
        let pass = self.pass();
        let remaining = self.jit.compile_expected.saturating_sub(kicked.elapsed());
        if !self.policy.wait
            || self.jit.compiled.get().is_some()
            || remaining >= pass
            || (rspool::is_lent() && rspool::threads() <= 1)
        {
            return;
        }
        let _s = rsprobe::scope!(DEBUG, "await native");
        let _ = self.jit.compiled.wait(pass);
    }

    fn maybe_kick(&self) {
        let Some(compiler) = self.compiler.clone() else {
            return;
        };
        let evals = self.jit.evals.fetch_add(1, Ordering::Relaxed) + 1;
        let costly = self.policy.wait && self.pass() >= self.jit.compile_expected;
        if !self.policy.jit
            || (evals < self.policy.kick_after && !costly)
            || self.jit.kicked.swap(true, Ordering::Relaxed)
        {
            return;
        }
        let _ = self.jit.kicked_at.set(Instant::now());
        let tape = self.tape.clone();
        let guard = SettleJit(Some(self.jit.clone()));
        let c = compiler.clone();
        compiler.submit(Box::new(move || {
            let compiled = c.compile(&tape, &[]);
            match compiled {
                Some(_) => rsprobe::debug!("hot tape compiled, native backend active"),
                None => rsprobe::warn!("tape compile failed, staying interpreted"),
            }
            guard.settle(compiled.map(Arc::from));
        }));
    }
}

/// A program's evaluations at one binding: its inputs, its work buffer and
/// the episode its prolog prepared, owned together. Binding runs the
/// parameter-pure prolog once; an evaluation runs the main phase at the
/// inputs as they are, the ones that vary set through
/// [`inputs_mut`](Self::inputs_mut). It belongs to one program, which it
/// does not hold, so a holder may keep the program next to it; clone it per
/// thread that evaluates the program.
#[derive(Clone)]
pub struct Session {
    episode: Episode,
    inputs: Vec<f64>,
    work: Vec<f64>,
}

impl Session {
    /// `program` bound at `inputs`, its prolog run there.
    pub fn new(program: &Adaptive, inputs: Vec<f64>) -> Session {
        let mut work = Vec::new();
        let episode = program.eval_prolog(&inputs, &mut work);
        Session {
            episode,
            inputs,
            work,
        }
    }

    /// The inputs the next evaluation runs at.
    pub fn inputs(&self) -> &[f64] {
        &self.inputs
    }

    /// The inputs, to set the ones that vary between evaluations (a pure
    /// one keeps the value it was bound at).
    pub fn inputs_mut(&mut self) -> &mut [f64] {
        &mut self.inputs
    }

    /// `program` at the inputs into caller-owned `out` with no allocation
    /// after warm-up.
    pub fn eval_into(&mut self, program: &Adaptive, out: &mut [f64]) {
        program.eval_main_into(&mut self.episode, &self.inputs, &mut self.work, out);
    }

    /// Re-run the parameter-pure prolog in place at the current inputs with
    /// no allocation after warm-up (for example after updating pure
    /// parameters through [`inputs_mut`](Self::inputs_mut)).
    pub fn eval_prolog_into(&mut self, program: &Adaptive) {
        self.episode = program.eval_prolog_into(&self.inputs, &mut self.work);
    }

    /// Run the main phase into caller-owned `out` with no allocation after
    /// warm-up.
    pub fn eval_main_into(&mut self, program: &Adaptive, out: &mut [f64]) {
        self.eval_into(program, out);
    }

    /// `program` at the inputs into `out`.
    pub fn eval(&mut self, program: &Adaptive, out: &mut Vec<f64>) {
        out.resize(program.out_len(), 0.0);
        self.eval_into(program, out);
    }

    /// `program` at `n` points into caller-owned `out`, output-major: output
    /// `o` of point `k` at `out[o * n + k]`, with no allocation after
    /// warm-up. `set(k, inputs)` sets point `k`'s inputs; `row` is the
    /// caller's scratch of length `program.out_len()`.
    pub fn eval_points_into(
        &mut self,
        program: &Adaptive,
        n: usize,
        mut set: impl FnMut(usize, &mut [f64]),
        row: &mut [f64],
        out: &mut [f64],
    ) {
        let width = program.out_len();
        assert_eq!(row.len(), width, "row scratch of the wrong size");
        assert_eq!(out.len(), width * n, "output buffer of the wrong size");
        for k in 0..n {
            set(k, &mut self.inputs);
            self.eval_into(program, row);
            for (o, &v) in row.iter().enumerate() {
                out[o * n + k] = v;
            }
        }
    }

    /// `program` at `n` points into `out`, output-major: output `o` of point
    /// `k` at `out[o * n + k]`. `set(k, inputs)` sets point `k`'s inputs;
    /// `row` is the caller's scratch.
    pub fn eval_points(
        &mut self,
        program: &Adaptive,
        n: usize,
        set: impl FnMut(usize, &mut [f64]),
        row: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) {
        let width = program.out_len();
        row.resize(width, 0.0);
        out.resize(width * n, 0.0);
        self.eval_points_into(program, n, set, row, out);
    }
}

fn expected(tape: &Tape) -> (Duration, Duration) {
    let pass = tape.effective_main_ops();
    let bodies: usize = tape
        .bundles()
        .iter()
        .filter_map(|b| b.body().map(crate::tape::TapeBody::body))
        .map(Tape::n_ops)
        .sum();
    let ns = |n: usize, per: f64| Duration::from_nanos((n as f64 * per) as u64);
    (
        ns(pass, f64::from(crate::constants::INTERPRETED_NS_PER_OP)),
        ns(tape.n_ops() + bodies, crate::constants::COMPILE_NS_PER_OP),
    )
}

struct SettleJit(Option<Arc<Jit>>);

impl SettleJit {
    fn settle(mut self, value: Option<Native>) {
        if let Some(jit) = self.0.take() {
            let _ = jit.compiled.set(value);
        }
    }
}

impl Drop for SettleJit {
    fn drop(&mut self) {
        if let Some(jit) = self.0.take() {
            let _ = jit.compiled.set(None);
        }
    }
}

struct Pending<T> {
    value: OnceLock<T>,
    lock: Mutex<()>,
    set: std::sync::Condvar,
}

impl<T> Pending<T> {
    fn new() -> Self {
        Pending {
            value: OnceLock::new(),
            lock: Mutex::new(()),
            set: std::sync::Condvar::new(),
        }
    }

    fn set(&self, value: T) -> bool {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let first = self.value.set(value).is_ok();
        self.set.notify_all();
        first
    }

    fn get(&self) -> Option<&T> {
        self.value.get()
    }

    fn wait(&self, timeout: Duration) -> Option<&T> {
        let held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .set
            .wait_timeout_while(held, timeout, |_| self.value.get().is_none());
        self.value.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn sample_tape() -> Tape {
        let mut g: rsdag_graph::Graph<rsdag_graph::F64> = rsdag_graph::Graph::new();
        let x = g.sym("x");
        let rsdag_graph::Node::Symbol(xs) = *g.node(x) else {
            unreachable!()
        };
        let x2 = g.mul(x, x);
        let y = g.add(x2, x);
        Tape::compile(&g, &[y], &[xs], &crate::Cache::new())
    }

    struct PanickingCompiler {
        calls: AtomicUsize,
        delay: Duration,
    }

    impl Compiler for PanickingCompiler {
        fn compile(&self, _tape: &Tape, _live: &[u32]) -> Option<Box<dyn Program>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            panic!("simulated compiler panic");
        }
    }

    #[test]
    fn panicking_compiler_does_not_stall_await_native() {
        let tape = sample_tape();
        let compiler = Arc::new(PanickingCompiler {
            calls: AtomicUsize::new(0),
            delay: Duration::ZERO,
        });
        let policy = Policy {
            jit: true,
            kick_after: 1,
            wait: true,
            ..Policy::default()
        };
        let a = Adaptive::new(tape, policy, Some(compiler.clone()));
        let (mut w, mut o) = (Vec::new(), Vec::new());
        a.eval(&[3.0], &mut w, &mut o);
        assert_eq!(o, vec![12.0]);
        rspool::background::drain();

        assert_eq!(compiler.calls.load(Ordering::Relaxed), 1);
        assert!(a.jit.compiled.get().is_some());
        assert!(a.native().is_none());

        let stall_budget = Duration::from_secs(60);
        a.jit
            .slowest_interpreted_pass_ns
            .store(stall_budget.as_nanos() as u64, Ordering::Relaxed);
        let start = std::time::Instant::now();
        a.eval(&[4.0], &mut w, &mut o);
        assert_eq!(o, vec![20.0]);
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn panicking_compiler_wakes_waiter_in_await_native() {
        let tape = sample_tape();
        let compiler = Arc::new(PanickingCompiler {
            calls: AtomicUsize::new(0),
            delay: Duration::from_millis(20),
        });
        let policy = Policy {
            jit: true,
            kick_after: 1,
            wait: true,
            ..Policy::default()
        };
        let a = Adaptive::new(tape, policy, Some(compiler.clone()));
        let stall_budget = Duration::from_secs(60);
        a.jit
            .slowest_interpreted_pass_ns
            .store(stall_budget.as_nanos() as u64, Ordering::Relaxed);
        let (mut w, mut o) = (Vec::new(), Vec::new());
        let start = std::time::Instant::now();
        a.eval(&[3.0], &mut w, &mut o);
        assert_eq!(o, vec![12.0]);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(a.jit.compiled.get().is_some());
        assert!(a.native().is_none());
        assert_eq!(compiler.calls.load(Ordering::Relaxed), 1);
    }

    struct CountingCompiler {
        calls: AtomicUsize,
    }

    impl Compiler for CountingCompiler {
        fn compile(&self, tape: &Tape, _live: &[u32]) -> Option<Box<dyn Program>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(tape.specialize(&[], &[]).into_tape()))
        }
    }

    #[test]
    fn full_width_outer_section_does_not_stall_await_native() {
        let tape = sample_tape();
        let compiler = Arc::new(CountingCompiler {
            calls: AtomicUsize::new(0),
        });
        let policy = Policy {
            jit: true,
            kick_after: 1,
            wait: true,
            ..Policy::default()
        };
        let a = Adaptive::new(tape, policy, Some(compiler.clone()));
        let stall_budget = Duration::from_secs(60);
        a.jit
            .slowest_interpreted_pass_ns
            .store(stall_budget.as_nanos() as u64, Ordering::Relaxed);

        let pool: Arc<dyn rspool::Pool> =
            Arc::new(rspool::Workers::new(2).expect("the workers start"));
        let barrier = std::sync::Barrier::new(2);
        let start = std::time::Instant::now();
        rspool::install(pool.clone(), || {
            rspool::run_width(2, 2, &|i| {
                barrier.wait();
                assert!(rspool::is_lent() && rspool::threads() <= 1);
                let x = 3.0 + i as f64;
                let (mut w, mut o) = (Vec::new(), Vec::new());
                a.eval(&[x], &mut w, &mut o);
                assert_eq!(o, vec![x * x + x]);
                barrier.wait();
            });
        });
        assert!(start.elapsed() < Duration::from_secs(5));

        rspool::background::drain();
        assert_eq!(compiler.calls.load(Ordering::Relaxed), 1);
        assert!(a.native().is_some());
        let (mut w, mut o) = (Vec::new(), Vec::new());
        a.eval(&[5.0], &mut w, &mut o);
        assert_eq!(o, vec![30.0]);
    }
}
