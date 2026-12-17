//! The bodies a tape calls: an extern function's opaque bundle, a compiled
//! form of a function body, or a function body that is a tape itself, which a
//! backend compiles and which may run tapes of its own besides (its
//! per-binding variants).

use std::sync::{Arc, Mutex, OnceLock};

use super::Tape;
use rsdag_graph::extern_fn::ExternBundle;

/// Scatter parameter-pure values `pure` into the positions of `args` flagged
/// by `mask`, leaving every other position `NaN`.
pub fn spread_pure(mask: &[bool], pure: &[f64], args: &mut [f64]) {
    debug_assert_eq!(mask.iter().filter(|&&is_pure| is_pure).count(), pure.len());
    args.fill(f64::NAN);
    let slots = args
        .iter_mut()
        .zip(mask)
        .filter_map(|(a, &m)| m.then_some(a));
    for (a, &v) in slots.zip(pure) {
        *a = v;
    }
}

/// Instances of a bundle a batch runs, in group-major arrays: instance `g`
/// has its arguments at `g * n_args`, its state at `row(g) * stride` and
/// its outputs at `g * n_outputs`. The batch runs the instances `index`
/// lists, in its order, else the first `n`.
#[derive(Clone, Copy, Debug)]
pub struct Instances<'a> {
    pub n: usize,
    pub index: Option<&'a [u32]>,
    pub n_args: usize,
    /// Values from one state row to the next, at least the bundle's
    /// [`state_len`](RuntimeBundle::state_len).
    pub stride: usize,
    /// The state row of each instance (see [`Rows`]).
    pub rows: Rows<'a>,
}

/// Which state row an instance has: instances whose pure arguments are the
/// same, bit for bit, share one (the prolog computes it once, every main
/// phase reads it).
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    /// Instance `g` its own, row `base + g`.
    Own(usize),
    /// Instance `g` row `rows[g]`.
    At(&'a [f64]),
}

impl<'a> Instances<'a> {
    /// The first `n` instances, `n_args` arguments and `stride` state
    /// values apart.
    pub fn first(n: usize, n_args: usize, stride: usize) -> Self {
        Instances {
            n,
            index: None,
            n_args,
            stride,
            rows: Rows::Own(0),
        }
    }

    #[doc(hidden)]
    pub fn with_rows(self, rows: Rows<'a>) -> Self {
        Instances { rows, ..self }
    }

    /// The state row of instance `g`.
    #[inline]
    pub fn row(&self, g: usize) -> usize {
        match self.rows {
            Rows::Own(base) => base + g,
            Rows::At(r) => r[g] as usize,
        }
    }

    #[doc(hidden)]
    pub fn listed(self, index: &'a [u32]) -> Self {
        Instances {
            n: index.len(),
            index: Some(index),
            ..self
        }
    }

    /// How many instances run.
    pub fn len(&self) -> usize {
        self.index.map_or(self.n, <[u32]>::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `k`th instance that runs.
    pub fn at(&self, k: usize) -> usize {
        self.index.map_or(k, |ix| ix[k] as usize)
    }

    /// The instances that run, in order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len()).map(|k| self.at(k))
    }
}

fn default_rate() -> &'static rspool::Rate {
    static SHARED: rspool::Rate = rspool::Rate::new(crate::constants::INTERPRETED_NS_PER_OP);
    &SHARED
}

fn default_main_batch<B: RuntimeBundle + ?Sized>(
    b: &B,
    args: &[f64],
    states: &[f64],
    out: &mut [f64],
    at: &Instances,
) {
    let (na, sl, st, no) = (at.n_args, b.state_len(), at.stride, b.n_outputs());
    rsdag_graph::scratch::with_len(b.work_len(), 0.0, |w| {
        for g in at.iter() {
            let (a, r) = (&args[g * na..(g + 1) * na], at.row(g));
            let s = &states[r * st..r * st + sl];
            b.main_into(a, s, w, &mut out[g * no..(g + 1) * no]);
        }
    });
}

fn default_call_batch<B: ExternBundle + ?Sized>(
    b: &B,
    args: &[f64],
    n_groups: usize,
    n_args: usize,
    out: &mut [f64],
) {
    let n_out = b.n_outputs();
    rsdag_graph::scratch::with_len(b.work_len(), 0.0, |w| {
        for g in 0..n_groups {
            let a = &args[g * n_args..(g + 1) * n_args];
            b.call_into(a, w, &mut out[g * n_out..(g + 1) * n_out]);
        }
    });
}

/// The runtime interface of a compiled or interpreted body: batching,
/// prolog/main state, lane width, and pool cost rate, extending the minimal
/// [`ExternBundle`] contract.
pub trait RuntimeBundle: ExternBundle {
    /// What an op of this bundle costs: what a stage of its calls is worth on
    /// a pool (an [`rspool`] section). The default is one rate all bundles
    /// without their own share.
    fn rate(&self) -> &rspool::Rate {
        default_rate()
    }

    /// The instances a batch of this bundle runs side by side in one pass
    /// ([`main_batch`](Self::main_batch) and the other batches): a pass
    /// costs as much with lanes left empty, so this many instances are the
    /// smallest part of a batch worth running alone, the unit a stage's
    /// instances are claimed in ([`rspool::ranges`]). The default runs them
    /// one by one.
    fn batch_lanes(&self) -> usize {
        1
    }

    /// Values a call keeps for its instance between evaluations: what the
    /// bundle computes from its parameter-pure arguments
    /// ([`pure_args`](Self::pure_args)) once per parameter binding. A
    /// calling tape with a prolog split keeps this block per call site in
    /// its own work buffer: [`prolog_into`](Self::prolog_into) fills it in
    /// the caller's prolog, [`main_into`](Self::main_into) reads it per
    /// evaluation. `0` for a bundle without such a phase.
    fn state_len(&self) -> usize {
        0
    }

    /// Which arguments the state depends on, one flag per argument; empty
    /// when [`state_len`](Self::state_len) is `0`.
    fn pure_args(&self) -> &[bool] {
        &[]
    }

    /// The state of an instance from its pure arguments (`pure`, in
    /// argument order, only the flagged ones). `work` is scratch of
    /// [`work_len`](ExternBundle::work_len) values.
    fn prolog_into(&self, _pure: &[f64], _work: &mut [f64], _state: &mut [f64]) {}

    /// The outputs from all arguments and the instance's state as
    /// [`prolog_into`](Self::prolog_into) left it. The default ignores the
    /// state and evaluates everything.
    fn main_into(&self, args: &[f64], _state: &[f64], work: &mut [f64], out: &mut [f64]) {
        self.call_into(args, work, out);
    }

    /// [`prolog_into`](Self::prolog_into) for the instances `at`: their
    /// pure arguments in `pure` (`at.n_args` each), their states in
    /// `states`. The default loops; implementations may run instances side
    /// by side, the states bit for bit the loop's.
    fn prolog_batch(&self, pure: &[f64], states: &mut [f64], at: &Instances) {
        let (na, sl, st) = (at.n_args, self.state_len(), at.stride);
        rsdag_graph::scratch::with_len(self.work_len(), 0.0, |w| {
            for g in at.iter() {
                let (p, r) = (&pure[g * na..(g + 1) * na], at.row(g));
                self.prolog_into(p, w, &mut states[r * st..r * st + sl]);
            }
        });
    }

    /// [`main_into`](Self::main_into) for the instances `at`: their
    /// arguments in `args`, their states in `states`, their outputs into
    /// `out`. The default loops; implementations may run instances side by
    /// side, the outputs bit for bit the loop's.
    fn main_batch(&self, args: &[f64], states: &[f64], out: &mut [f64], at: &Instances) {
        default_main_batch(self, args, states, out, at);
    }

    /// Evaluate `n_groups` independent argument groups at once (instance
    /// batching): `args` is group-major (`n_groups * n_args`), `out` likewise
    /// (`n_groups * n_outputs`). The default loops over
    /// [`call_into`](ExternBundle::call_into); implementations may evaluate
    /// the groups as SIMD lanes -- results must stay bit-identical to the
    /// sequential loop.
    fn call_batch(&self, args: &[f64], n_groups: usize, n_args: usize, out: &mut [f64]) {
        default_call_batch(self, args, n_groups, n_args, out);
    }

    /// The arguments [`main_into`](Self::main_into) reads, ascending, when
    /// it reads only some: the others need not be passed per evaluation
    /// once the prolog ran. `None` for all.
    fn main_reads(&self) -> Option<Vec<u32>> {
        None
    }
}

/// A bundle whose body is a tape: a function body the tape compiler made.
pub trait TapeBody: RuntimeBundle {
    /// The tape it evaluates, which a native backend compiles and
    /// substitutes, so a function body is emitted once and called per
    /// instance instead of being unrolled into every call site.
    fn body(&self) -> &Tape;
    /// Where a backend keeps what it compiled of [`body`](Self::body).
    fn backend_cache(&self) -> &BackendCache;
    /// For a body that runs tapes of its own besides its
    /// [`body`](Self::body) (its per-binding variants, see
    /// [`crate::variant`]): the same body with each of them run as
    /// `backend` says. A program's owner and a backend that compiles tapes
    /// ask this before anything else of the body; `None` for a body without
    /// such tapes.
    fn with_backend(&self, _backend: &BodyBackend) -> Option<Arc<dyn TapeBody>> {
        None
    }
    /// A count that moves whenever background work lands that a prolog
    /// would now run on (a body's variant found, built or compiled, see
    /// [`crate::variant`]): states laid out before it moved stay correct,
    /// a prolog run again may lay out faster ones. `0` for a body without
    /// such work.
    fn forms_epoch(&self) -> u64 {
        0
    }
}

/// What a call of a tape calls.
#[derive(Clone)]
pub enum Bundle {
    /// The opaque body of an extern function.
    Extern(Arc<dyn ExternBundle>),
    /// A compiled form of a function body (for example, native code).
    Compiled(Arc<dyn RuntimeBundle>),
    /// A function body that is a tape.
    Body(Arc<dyn TapeBody>),
}

impl std::ops::Deref for Bundle {
    type Target = dyn RuntimeBundle;
    #[inline]
    fn deref(&self) -> &(dyn RuntimeBundle + 'static) {
        match self {
            Bundle::Extern(_) => self,
            Bundle::Compiled(b) => &**b,
            Bundle::Body(b) => &**b,
        }
    }
}

impl Bundle {
    #[inline]
    fn as_extern(&self) -> &dyn ExternBundle {
        match self {
            Bundle::Extern(b) => &**b,
            Bundle::Compiled(b) => &**b,
            Bundle::Body(b) => &**b,
        }
    }

    #[inline]
    fn as_runtime(&self) -> Option<&dyn RuntimeBundle> {
        match self {
            Bundle::Extern(_) => None,
            Bundle::Compiled(b) => Some(&**b),
            Bundle::Body(b) => Some(&**b),
        }
    }

    /// The body, where it is a tape.
    pub fn body(&self) -> Option<&dyn TapeBody> {
        match self {
            Bundle::Body(b) => Some(&**b),
            Bundle::Extern(_) | Bundle::Compiled(_) => None,
        }
    }

    /// Whether both are the same bundle.
    pub fn same(&self, other: &Bundle) -> bool {
        self.address() == other.address()
    }

    /// The address of the bundle, which identifies it.
    pub fn address(&self) -> usize {
        match self {
            Bundle::Extern(b) => Arc::as_ptr(b) as *const () as usize,
            Bundle::Compiled(b) => Arc::as_ptr(b) as *const () as usize,
            Bundle::Body(b) => Arc::as_ptr(b) as *const () as usize,
        }
    }
}

impl ExternBundle for Bundle {
    #[inline]
    fn n_outputs(&self) -> usize {
        self.as_extern().n_outputs()
    }

    #[inline]
    fn work_len(&self) -> usize {
        self.as_extern().work_len()
    }

    #[inline]
    fn ordered(&self) -> bool {
        self.as_extern().ordered()
    }

    #[inline]
    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]) {
        self.as_extern().call_into(args, work, out);
    }
}

impl RuntimeBundle for Bundle {
    #[inline]
    fn rate(&self) -> &rspool::Rate {
        match self.as_runtime() {
            Some(b) => b.rate(),
            None => default_rate(),
        }
    }

    #[inline]
    fn batch_lanes(&self) -> usize {
        self.as_runtime().map_or(1, RuntimeBundle::batch_lanes)
    }

    #[inline]
    fn state_len(&self) -> usize {
        self.as_runtime().map_or(0, RuntimeBundle::state_len)
    }

    #[inline]
    fn pure_args(&self) -> &[bool] {
        self.as_runtime().map_or(&[], RuntimeBundle::pure_args)
    }

    #[inline]
    fn prolog_into(&self, pure: &[f64], work: &mut [f64], state: &mut [f64]) {
        if let Some(b) = self.as_runtime() {
            b.prolog_into(pure, work, state);
        }
    }

    #[inline]
    fn main_into(&self, args: &[f64], state: &[f64], work: &mut [f64], out: &mut [f64]) {
        match self.as_runtime() {
            Some(b) => b.main_into(args, state, work, out),
            None => self.as_extern().call_into(args, work, out),
        }
    }

    #[inline]
    fn prolog_batch(&self, pure: &[f64], states: &mut [f64], at: &Instances) {
        if let Some(b) = self.as_runtime() {
            b.prolog_batch(pure, states, at);
        }
    }

    #[inline]
    fn main_batch(&self, args: &[f64], states: &[f64], out: &mut [f64], at: &Instances) {
        match self.as_runtime() {
            Some(b) => b.main_batch(args, states, out, at),
            None => default_main_batch(self, args, states, out, at),
        }
    }

    #[inline]
    fn call_batch(&self, args: &[f64], n_groups: usize, n_args: usize, out: &mut [f64]) {
        match self.as_runtime() {
            Some(b) => b.call_batch(args, n_groups, n_args, out),
            None => default_call_batch(self.as_extern(), args, n_groups, n_args, out),
        }
    }

    #[inline]
    fn main_reads(&self) -> Option<Vec<u32>> {
        self.as_runtime().and_then(RuntimeBundle::main_reads)
    }
}

/// The forms a backend compiled of a bundle, kept with the bundle so every
/// program that calls it shares them (a native body is emitted once, not
/// once per calling program). Keyed by the backend's options.
#[derive(Default)]
pub struct BackendCache {
    first: OnceLock<(u64, Arc<dyn RuntimeBundle>)>,
    rest: Mutex<Vec<(u64, Arc<dyn RuntimeBundle>)>>,
}

impl BackendCache {
    /// The form compiled under `key`, if any.
    pub fn get(&self, key: u64) -> Option<Arc<dyn RuntimeBundle>> {
        let (k, b) = self.first.get()?;
        if *k == key {
            return Some(b.clone());
        }
        let v = self.rest.lock().unwrap();
        v.iter().find(|(k, _)| *k == key).map(|(_, b)| b.clone())
    }

    // https://github.com/milanofthe/rsdag/issues/242
    /// The form compiled under `key`, compiled by `make` on its first use.
    pub fn get_or_try_insert<E>(
        &self,
        key: u64,
        make: impl FnOnce() -> Result<Arc<dyn RuntimeBundle>, E>,
    ) -> Result<Arc<dyn RuntimeBundle>, E> {
        if let Some(b) = self.get(key) {
            return Ok(b);
        }
        let made_before_locking = make()?;
        let mut v = self.rest.lock().unwrap();
        if let Some((k, b)) = self.first.get() {
            if *k == key {
                return Ok(b.clone());
            }
        } else {
            let _ = self.first.set((key, made_before_locking.clone()));
            return Ok(made_before_locking);
        }
        if let Some((_, first)) = v.iter().find(|(k, _)| *k == key) {
            return Ok(first.clone());
        }
        v.push((key, made_before_locking.clone()));
        Ok(made_before_locking)
    }
}

/// What a backend makes of a tape: a bundle evaluating it, given the
/// tape's pure-argument flags and its number of outputs; `None` where it
/// cannot.
pub type BodyCompiler =
    dyn Fn(&Tape, &[bool], usize) -> Option<Arc<dyn RuntimeBundle>> + Send + Sync;

/// Where work runs that its caller does not wait for: a function taking a
/// job, which it runs later.
pub type Submit = Arc<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync>;

/// How a program runs the tapes its bodies carry of their own (see
/// [`TapeBody::with_backend`]): what compiles them, where work runs
/// that nothing waits for, and how bodies specialize per binding.
#[derive(Clone, Default)]
pub struct BodyBackend {
    /// What a tape becomes; `None` interprets it.
    pub compile: Option<Arc<BodyCompiler>>,
    /// Identifies what `compile` makes (its options), so the form it made
    /// of a tape is kept with the tape's bundle and shared by every program
    /// (see [`BackendCache`]).
    pub key: u64,
    /// Where compiles and other work go that an evaluation need not wait
    /// for; `None` does it in the evaluation that asks, so what runs is a
    /// function of the calls made alone.
    pub submit: Option<Submit>,
    /// How bodies specialize per binding; `None` keeps what the bundle has
    /// (a backend compiling a program its owner configured).
    pub variants: Option<crate::variant::VariantPolicy>,
}
