//! What compiling the programs of one graph keeps for the next: the bodies
//! compiled of its functions and their lowered forms, and the templates and
//! plans of its composite functions. A [`Cache`] serves one graph; the
//! tapes compiled through one share their function bodies, and with them the
//! forms a backend compiles of the bodies.

use std::sync::{Arc, Mutex, OnceLock};

use rustc_hash::FxHashMap as HashMap;

use super::compile::{Between, Plan, Program};
use super::{BackendCache, Bundle, Lowered, Program as _, Tape, TapeBody};
use rsdag_graph::extern_fn::ExternBundle;
use rsdag_graph::field::Field;
use rsdag_graph::func::{FuncId, Function, Output};
use rsdag_graph::graph::Graph;
use rsdag_graph::node::{ExprId, SymbolId};
use rsdag_graph::role::ParamRole;

type Key = (u32, Vec<u32>, Option<Vec<bool>>);

/// The compiled forms of one graph's functions, shared by the tapes
/// compiled of it.
#[derive(Default)]
pub struct Cache {
    graph: OnceLock<u64>,
    funcs: Mutex<HashMap<FuncId, Forms>>,
    pub(crate) templates: Mutex<HashMap<Key, Arc<Program>>>,
    pub(crate) plans: Mutex<HashMap<Key, Arc<Plan>>>,
    pub(crate) between: Mutex<HashMap<usize, Arc<Between>>>,
}

#[derive(Default)]
struct Forms {
    interpreted: Vec<Body>,
    lowered: Option<Arc<Lowered>>,
}

#[derive(Clone)]
pub(crate) struct Body {
    pub(crate) bundle: Bundle,
    pub(crate) slot_of: Vec<Option<u32>>,
}

impl Cache {
    pub fn new() -> Cache {
        Cache::default()
    }

    pub(crate) fn check<K: Field>(&self, ctx: &Graph<K>) {
        let first = *self.graph.get_or_init(|| ctx.id());
        assert_eq!(
            first,
            ctx.id(),
            "a cache serves the graph it was first used with"
        );
    }

    fn built(&self, f: FuncId) -> Vec<Body> {
        let funcs = self.funcs.lock().unwrap();
        funcs
            .get(&f)
            .map(|x| x.interpreted.clone())
            .unwrap_or_default()
    }

    pub(crate) fn body_for<K: Field>(&self, ctx: &Graph<K>, f: FuncId, needed: &[u32]) -> Body {
        let func = ctx.func(f);
        if func.extern_body().is_none() {
            let built = self.built(f);
            let covering = built.iter().filter(|c| covers(func, c, needed));
            if let Some(c) = covering.min_by_key(|c| c.bundle.n_outputs()) {
                return c.clone();
            }
        }
        self.build_body(ctx, f, needed)
    }

    pub(crate) fn body_exact<K: Field>(&self, ctx: &Graph<K>, f: FuncId, needed: &[u32]) -> Body {
        let func = ctx.func(f);
        if func.extern_body().is_none() {
            let mut exprs: Vec<u32> = (needed.iter().copied())
                .filter(|&k| matches!(func.outputs()[k as usize], Output::Expr(_)))
                .collect();
            exprs.sort_unstable();
            exprs.dedup();
            let built = self.built(f);
            let exact = (built.iter())
                .find(|c| covers(func, c, needed) && c.bundle.n_outputs() == exprs.len());
            if let Some(c) = exact {
                return c.clone();
            }
        }
        self.build_body(ctx, f, needed)
    }

    pub(crate) fn slot_outputs(&self, f: FuncId, bundle: &Bundle) -> Option<Vec<u32>> {
        let built = self.built(f);
        let body = built.iter().find(|c| c.bundle.same(bundle))?;
        let mut outs = vec![u32::MAX; body.bundle.n_outputs()];
        for (k, s) in body.slot_of.iter().enumerate() {
            if let Some(s) = s {
                outs[*s as usize] = k as u32;
            }
        }
        Some(outs)
    }

    fn build_body<K: Field>(&self, ctx: &Graph<K>, f: FuncId, needed: &[u32]) -> Body {
        let func = ctx.func(f);
        if let Some(b) = func.extern_body() {
            return Body {
                bundle: Bundle::Extern(b.clone()),
                slot_of: (func.outputs().iter())
                    .map(|o| match o {
                        Output::Slot(k) => Some(*k),
                        _ => None,
                    })
                    .collect(),
            };
        }
        let mut roots = Vec::new();
        let mut slot_of = vec![None; func.outputs().len()];
        for &k in needed {
            if let (Output::Expr(e), None) = (func.outputs()[k as usize], slot_of[k as usize]) {
                slot_of[k as usize] = Some(roots.len() as u32);
                roots.push(e);
            }
        }
        let globals = &func.globals_in(ctx).symbols;
        let params_then_globals: Vec<SymbolId> = (func.params().iter().copied())
            .chain(globals.iter().copied())
            .collect();
        let pure: Vec<bool> = (func.param_roles().iter())
            .map(|r| matches!(r, ParamRole::Param))
            .chain(globals.iter().map(|_| true))
            .collect();
        let pure = if pure.iter().any(|&p| p) {
            pure
        } else {
            Vec::new()
        };
        let tape = self.view(ctx, f, &roots, &params_then_globals, &pure);
        let bundle = body_bundle(tape, roots.len(), pure);
        let body = Body { bundle, slot_of };
        let mut funcs = self.funcs.lock().unwrap();
        funcs.entry(f).or_default().interpreted.push(body.clone());
        body
    }

    fn view<K: Field>(
        &self,
        ctx: &Graph<K>,
        f: FuncId,
        roots: &[ExprId],
        inputs: &[SymbolId],
        pure: &[bool],
    ) -> Tape {
        let split = (!pure.is_empty()).then_some(pure);
        let held = (self.funcs.lock().unwrap().get(&f)).and_then(|x| x.lowered.clone());
        let lowered = match held {
            Some(l) if l.serves(roots, inputs, split) => l,
            held => {
                let mut all: Vec<ExprId> = (held.iter())
                    .filter(|l| l.signature(inputs, split))
                    .flat_map(|l| l.roots().to_vec())
                    .collect();
                all.extend_from_slice(roots);
                let l = Arc::new(Lowered::new(ctx, &all, inputs, split, self));
                self.funcs.lock().unwrap().entry(f).or_default().lowered = Some(l.clone());
                l
            }
        };
        lowered.tape(ctx, roots, self)
    }
}

fn covers(func: &Function, body: &Body, needed: &[u32]) -> bool {
    needed.iter().all(|&k| {
        !matches!(func.outputs()[k as usize], Output::Expr(_))
            || body.slot_of.get(k as usize).is_some_and(|s| s.is_some())
    })
}

pub(crate) struct InterpretedBody {
    pub(crate) tape: Tape,
    n_out: usize,
    pure: Vec<bool>,
    reads: Vec<u32>,
    pub(crate) backends: BackendCache,
    rate: rspool::Rate,
}

impl InterpretedBody {
    pub(crate) fn new(tape: Tape, n_out: usize, pure: Vec<bool>) -> InterpretedBody {
        let reads = tape.main_reads();
        InterpretedBody {
            tape,
            n_out,
            pure,
            reads,
            backends: Default::default(),
            rate: rspool::Rate::new(rsdag_graph::constants::INTERPRETED_NS_PER_OP),
        }
    }
}

impl ExternBundle for InterpretedBody {
    fn n_outputs(&self) -> usize {
        self.n_out
    }
    fn rate(&self) -> &rspool::Rate {
        &self.rate
    }
    fn work_len(&self) -> usize {
        self.tape.work_len() + self.pure.len()
    }
    fn batch_lanes(&self) -> usize {
        self.tape.batch_lanes()
    }
    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]) {
        if self.n_out == self.tape.out_len() {
            let needed = self.tape.work_len();
            if work.len() >= needed {
                self.tape.eval_into(args, work, &mut out[..self.n_out]);
            } else {
                rsdag_graph::scratch::with_len(needed, 0.0, |w| {
                    self.tape.eval_into(args, w, &mut out[..self.n_out]);
                });
            }
            return;
        }
        let at = rsdag_graph::Instances::first(1, args.len(), 0);
        self.tape.eval_batch(args, out, self.n_out, &at);
    }
    fn call_batch(&self, args: &[f64], n_groups: usize, n_args: usize, out: &mut [f64]) {
        let at = rsdag_graph::Instances::first(n_groups, n_args, 0);
        self.tape.eval_batch(args, out, self.n_out, &at);
    }
    fn state_len(&self) -> usize {
        self.tape.state_len()
    }
    fn pure_args(&self) -> &[bool] {
        &self.pure
    }
    fn prolog_into(&self, pure: &[f64], work: &mut [f64], state: &mut [f64]) {
        let tape_work = self.tape.work_len();
        let sl = self.tape.state_len();
        let mut run = |buf: &mut [f64]| {
            let (w, a) = buf.split_at_mut(tape_work);
            let a = &mut a[..self.pure.len()];
            rsdag_graph::extern_fn::spread_pure(&self.pure, pure, a);
            self.tape.eval_prolog_into(a, w);
            state[..sl].copy_from_slice(&w[..sl]);
        };
        let needed = self.work_len();
        if work.len() >= needed {
            run(work);
        } else {
            rsdag_graph::scratch::with_len(needed, 0.0, run);
        }
    }
    fn prolog_batch(&self, pure: &[f64], states: &mut [f64], at: &rsdag_graph::Instances) {
        self.tape.prolog_batch(&self.pure, pure, states, at);
    }
    fn main_into(&self, args: &[f64], state: &[f64], work: &mut [f64], out: &mut [f64]) {
        if self.n_out == self.tape.out_len() {
            let needed = self.tape.work_len();
            let sl = self.tape.state_len();
            let mut run = |w: &mut [f64]| {
                w[..sl].copy_from_slice(&state[..sl]);
                self.tape.eval_main_into(args, w, &mut out[..self.n_out]);
            };
            if work.len() >= needed {
                run(work);
            } else {
                rsdag_graph::scratch::with_len(needed, 0.0, run);
            }
            return;
        }
        let at = rsdag_graph::Instances::first(1, args.len(), self.tape.state_len());
        self.main_batch(args, state, out, &at);
    }
    fn main_batch(
        &self,
        args: &[f64],
        states: &[f64],
        out: &mut [f64],
        at: &rsdag_graph::Instances,
    ) {
        self.tape.main_batch(args, states, out, self.n_out, at);
    }
    fn main_reads(&self) -> Option<Vec<u32>> {
        Some(self.reads.clone())
    }
}

impl TapeBody for InterpretedBody {
    fn body(&self) -> &Tape {
        &self.tape
    }
    fn backend_cache(&self) -> &BackendCache {
        &self.backends
    }
}

pub(crate) fn body_bundle(tape: Tape, n_out: usize, pure: Vec<bool>) -> Bundle {
    let specializes =
        (!pure.is_empty() && tape.has_param_selects(&pure)) || tape.n_main_selects() > 0;
    let full = InterpretedBody::new(tape, n_out, pure);
    Bundle::Body(match specializes {
        true => Arc::new(crate::variant::VariantBody::new(full)),
        false => Arc::new(full),
    })
}
