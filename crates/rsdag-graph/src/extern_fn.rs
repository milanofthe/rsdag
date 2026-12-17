//! Compiled multi-output bodies behind extern functions.
//!
//! An extern function (see [`Graph::define_extern_func`](crate::graph::Graph::define_extern_func))
//! has no expressions for its outputs: each output is a slot of an
//! [`ExternBundle`], and a [`Node::Call`](crate::node::Node::Call) to it is
//! evaluated by calling the bundle. A tape of `rsdag-tape` does that, so a device template body or an externally compiled model
//! plugs in here.
//!
//! The trait is object-safe and shared as `Arc<dyn ExternBundle>`, so a
//! compiled body survives `Graph` mutation and crosses thread boundaries with
//! the per-thread tapes the solver clones.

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
    /// [`state_len`](ExternBundle::state_len).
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

/// A multi-output compiled body shared by several opaque operators.
///
/// A compiled multi-output body typically produces many correlated outputs at
/// once: a device's terminal currents *and* the entries of its Jacobian.
/// Computing them in one call (the shared interior runs once) is the whole
/// point of compilation, so the outputs of one extern function are slots of a
/// single `ExternBundle`. The compiled tape calls the bundle once per distinct
/// argument list and scatters its outputs to every call that reads one.
pub trait ExternBundle: Send + Sync {
    /// Number of outputs this bundle writes.
    fn n_outputs(&self) -> usize;

    /// Scratch values [`call_into`](Self::call_into) needs; `0` for a bundle
    /// that keeps none (an opaque body with its own state, a native one).
    fn work_len(&self) -> usize {
        0
    }

    /// What an op of this bundle costs: what a stage
    /// of its calls is worth on a pool (an [`rspool`] section). The default
    /// is one rate all bundles without their own share.
    fn rate(&self) -> &rspool::Rate {
        static SHARED: rspool::Rate = rspool::Rate::new(crate::constants::INTERPRETED_NS_PER_OP);
        &SHARED
    }

    /// Whether the calls of this bundle run one at a time, in the order of
    /// the program that calls them, on the thread that evaluates it: a body
    /// whose result depends on the calls before it (a random number, a
    /// state of its own) or that runs code that two threads may not enter
    /// at once needs this. A tape runs such a call on its own and never in
    /// a stage, and in the main phase also where its arguments are
    /// parameters, so that every evaluation calls it. The body of a
    /// function has no calls, because a function that calls others is
    /// compiled into the program that calls it.
    fn ordered(&self) -> bool {
        false
    }

    /// The instances a batch of this bundle runs side by side in one pass
    /// ([`main_batch`](Self::main_batch) and the other batches): a pass
    /// costs as much with lanes left empty, so this many instances are the
    /// smallest part of a batch worth running alone, the unit a stage's
    /// instances are claimed in ([`rspool::ranges`]). The default
    /// runs them one by one.
    fn batch_lanes(&self) -> usize {
        1
    }

    /// Evaluate all outputs from the arguments (`args`, one value per
    /// boundary input, in input order) into `out` ([`n_outputs`](Self::n_outputs)
    /// values), over a work buffer the caller owns: nothing allocated and
    /// nothing hidden in a thread-local.
    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]);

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
    /// [`work_len`](Self::work_len) values.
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
        crate::scratch::with_len(self.work_len(), 0.0, |w| {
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
        let (na, sl, st, no) = (at.n_args, self.state_len(), at.stride, self.n_outputs());
        crate::scratch::with_len(self.work_len(), 0.0, |w| {
            for g in at.iter() {
                let (a, r) = (&args[g * na..(g + 1) * na], at.row(g));
                let s = &states[r * st..r * st + sl];
                self.main_into(a, s, w, &mut out[g * no..(g + 1) * no]);
            }
        });
    }

    /// Evaluate `n_groups` independent argument groups at once (instance
    /// batching): `args` is group-major (`n_groups * n_args`), `out` likewise
    /// (`n_groups * n_outputs`). The default loops over
    /// [`call_into`](Self::call_into);
    /// implementations may evaluate the groups as SIMD lanes -- results must
    /// stay bit-identical to the sequential loop.
    fn call_batch(&self, args: &[f64], n_groups: usize, n_args: usize, out: &mut [f64]) {
        let n_out = self.n_outputs();
        crate::scratch::with_len(self.work_len(), 0.0, |w| {
            for g in 0..n_groups {
                let a = &args[g * n_args..(g + 1) * n_args];
                self.call_into(a, w, &mut out[g * n_out..(g + 1) * n_out]);
            }
        });
    }
    /// The arguments [`main_into`](Self::main_into) reads, ascending, when
    /// it reads only some: the others need not be passed per evaluation
    /// once the prolog ran. `None` for all.
    fn main_reads(&self) -> Option<Vec<u32>> {
        None
    }
}
