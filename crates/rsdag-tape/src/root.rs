//! The body of a root function (see `Graph::root` of `rsdag-graph`): a
//! Newton iteration over a program of the residuals and of their
//! derivatives with respect to the unknowns. The program is a function body
//! like any other, so it runs as the calling program runs its bodies: a
//! native program runs it natively (see [`TapeBody::with_backend`]).
//!
//! Each instance of a batch iterates on its own, because the instances take
//! different numbers of steps, and all the work of a call is in the work
//! buffer its caller lends.

use std::sync::Arc;

use rsdag_graph::extern_fn::ExternBundle;
use rsdag_graph::func::Root;
use rsdag_graph::semantics::{solve_many_into, solve_scratch_len};

use crate::tape::{BackendCache, BodyBackend, Tape, TapeBody};

/// The body of a root function. Its outputs are the unknowns, then the
/// scaled residual at them.
pub struct RootBody {
    program: Arc<dyn TapeBody>,
    run: Arc<dyn ExternBundle>,
    unknowns: Arc<[u32]>,
    n_args: usize,
    iterations: u32,
    backends: BackendCache,
}

impl RootBody {
    /// The iteration of `root` over `program`, which evaluates the
    /// residuals and their derivatives (`root.program`) from the `n_args`
    /// parameters of the function whose root it is.
    pub(crate) fn new(program: Arc<dyn TapeBody>, root: &Root, n_args: usize) -> RootBody {
        RootBody {
            run: program.clone(),
            program,
            unknowns: root.unknowns.iter().copied().collect(),
            n_args,
            iterations: root.iterations,
            backends: BackendCache::default(),
        }
    }

    fn n(&self) -> usize {
        self.unknowns.len()
    }
}

/// `max_k |r_k| / (atol + rtol |z_k|)`, NaN where a quotient is.
fn scaled_residual(r: &[f64], x: &[f64], unknowns: &[u32], atol: f64, rtol: f64) -> f64 {
    let mut scaled = 0.0f64;
    for (rk, &u) in r.iter().zip(unknowns) {
        let q = rk.abs() / (atol + rtol * x[u as usize].abs());
        if q.is_nan() {
            return f64::NAN;
        }
        scaled = scaled.max(q);
    }
    scaled
}

impl ExternBundle for RootBody {
    fn n_outputs(&self) -> usize {
        self.n() + 1
    }

    fn work_len(&self) -> usize {
        let n = self.n();
        self.n_args + (n + n * n) + n + solve_scratch_len(n, 1) + self.run.work_len()
    }

    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]) {
        let (m, n) = (self.n_args, self.n());
        let (x, rest) = work.split_at_mut(m);
        let (rj, rest) = rest.split_at_mut(n + n * n);
        let (dz, rest) = rest.split_at_mut(n);
        let (scratch, inner) = rest.split_at_mut(solve_scratch_len(n, 1));
        x.copy_from_slice(&args[..m]);
        let (atol, rtol) = (args[m], args[m + 1]);
        let mut steps = 0;
        let scaled = loop {
            self.run.call_into(x, inner, rj);
            let (r, jacobian) = rj.split_at(n);
            let scaled = scaled_residual(r, x, &self.unknowns, atol, rtol);
            if !(scaled > 1.0) || steps == self.iterations {
                break scaled;
            }
            solve_many_into(jacobian, r, n, 1, dz, scratch);
            for (&u, d) in self.unknowns.iter().zip(dz.iter()) {
                x[u as usize] -= d;
            }
            steps += 1;
        };
        for (o, &u) in out.iter_mut().zip(self.unknowns.iter()) {
            *o = x[u as usize];
        }
        out[n] = scaled;
    }
}

impl TapeBody for RootBody {
    fn body(&self) -> &Tape {
        self.program.body()
    }

    fn backend_cache(&self) -> &BackendCache {
        &self.backends
    }

    fn with_backend(&self, backend: &BodyBackend) -> Option<Arc<dyn TapeBody>> {
        let p = &self.program;
        let interpreted = || -> Arc<dyn ExternBundle> { p.clone() };
        let run = match (p.with_backend(backend), &backend.compile) {
            (Some(own), _) => own as Arc<dyn ExternBundle>,
            (None, Some(compile)) => (p.backend_cache())
                .get_or_try_insert(backend.key, || {
                    compile(p.body(), p.pure_args(), p.n_outputs()).ok_or(())
                })
                .unwrap_or_else(|()| interpreted()),
            (None, None) => interpreted(),
        };
        Some(Arc::new(RootBody {
            program: p.clone(),
            run,
            unknowns: self.unknowns.clone(),
            n_args: self.n_args,
            iterations: self.iterations,
            backends: BackendCache::default(),
        }))
    }
}
