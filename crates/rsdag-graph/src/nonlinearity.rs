//! How an expression depends on a chosen set of variables: its exact
//! polynomial degree, and what breaks polynomial structure.
//!
//! This is the graph fact a black-box harmonic-balance engine cannot read. A
//! degree-`d` nonlinearity of a signal with `k` harmonics generates
//! harmonics up to `d * k`, so the alias-free sample count `2 d k + 1` is
//! exact rather than a heuristic. A transcendental, rational, piecewise or
//! opaque part has no finite bandwidth; it is flagged so a solver
//! oversamples and says why.

use std::collections::BTreeSet;

use rustc_hash::FxHashMap as HashMap;

use crate::field::Field;
use crate::graph::Graph;
use crate::node::{ExprId, Node, ReduceOp, SymbolId, UnaryOp};

/// Polynomial degree in the variables.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Degree {
    /// A polynomial of this degree; `Finite(0)` does not depend on the
    /// variables at all.
    Finite(u32),
    /// Not a polynomial in the variables.
    Unbounded,
}

impl Default for Degree {
    fn default() -> Degree {
        Degree::Finite(0)
    }
}

impl Degree {
    fn finite(d: u32) -> Degree {
        Degree::Finite(d)
    }
    fn value(self) -> Option<u32> {
        match self {
            Degree::Finite(d) => Some(d),
            Degree::Unbounded => None,
        }
    }
    fn times(self, other: Degree) -> Degree {
        match (self.value(), other.value()) {
            (Some(a), Some(b)) => a.checked_add(b).map_or(Degree::Unbounded, Degree::finite),
            _ => Degree::Unbounded,
        }
    }
    fn plus(self, other: Degree) -> Degree {
        match (self.value(), other.value()) {
            (Some(a), Some(b)) => Degree::finite(a.max(b)),
            _ => Degree::Unbounded,
        }
    }
    fn power(self, n: u32) -> Degree {
        match self.value() {
            Some(d) => d.checked_mul(n).map_or(Degree::Unbounded, Degree::finite),
            None => Degree::Unbounded,
        }
    }
}

/// A set of unary ops, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UnarySet(u64);

const _: () = assert!(crate::node::UNARY_OPS.len() <= u64::BITS as usize);

impl UnarySet {
    pub fn insert(&mut self, op: UnaryOp) {
        self.0 |= 1 << op.code();
    }
    pub fn contains(&self, op: &UnaryOp) -> bool {
        self.0 & (1 << op.code()) != 0
    }
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }
    /// The ops in the set, in the order of the enum.
    pub fn iter(&self) -> impl Iterator<Item = UnaryOp> + '_ {
        crate::node::UNARY_OPS
            .iter()
            .map(|s| s.op)
            .filter(|op| self.contains(op))
    }
}

/// The classification of an expression, or of a whole residual system, as
/// far as a harmonic-balance solve cares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Nonlinearity {
    pub degree: Degree,
    /// Elementary functions applied to a variable-dependent argument (the
    /// `exp` of a diode, the `tanh` of an EKV model). Empty for a polynomial.
    pub transcendental: UnarySet,
    /// A variable appears in a denominator (a negative integer power).
    pub rational: bool,
    /// A comparison, a select or an ordered reduction branches on a
    /// variable-dependent value: the expression is piecewise.
    pub piecewise: bool,
    /// A call depends on a variable; its body is not classified here.
    pub opaque: bool,
}

impl Nonlinearity {
    fn constant() -> Nonlinearity {
        Nonlinearity::default()
    }
    fn is_constant(&self) -> bool {
        *self == Nonlinearity::default()
    }
    fn absorb(&mut self, other: &Nonlinearity) {
        self.transcendental.0 |= other.transcendental.0;
        self.rational |= other.rational;
        self.piecewise |= other.piecewise;
        self.opaque |= other.opaque;
    }
    fn plus(&self, other: &Nonlinearity) -> Nonlinearity {
        let mut sum = Nonlinearity {
            degree: self.degree.plus(other.degree),
            ..Default::default()
        };
        sum.absorb(self);
        sum.absorb(other);
        sum
    }
    fn unbounded(flag: impl FnOnce(&mut Nonlinearity)) -> Nonlinearity {
        let mut out = Nonlinearity {
            degree: Degree::Unbounded,
            ..Default::default()
        };
        flag(&mut out);
        out
    }

    /// A polynomial in the variables: its harmonics follow from finite
    /// spectral convolution, so time sampling is optional. Every structural
    /// feature that defeats this also makes the degree unbounded.
    pub fn is_polynomial(&self) -> bool {
        self.degree != Degree::Unbounded
    }

    /// Smallest alias-free number of time samples over one period for every
    /// harmonic the expression generates from `k` solved harmonics:
    /// `2 d k + 1` for degree `d`, `None` when unbounded.
    pub fn alias_free_samples(&self, k: u32) -> Option<usize> {
        self.degree.value().map(|d| (2 * d * k + 1) as usize)
    }
}

/// Classify a residual system: the worst degree over the residuals and the
/// union of their flags. What the solver has to plan for.
///
/// A call is classified through its function's body, each parameter taking
/// its argument's class: the same answer as for the inlined expression,
/// computed once per output and argument classes. A call into an extern
/// body is opaque.
pub fn nonlinearity_of<K: Field>(
    g: &Graph<K>,
    exprs: &[ExprId],
    vars: &BTreeSet<SymbolId>,
) -> Nonlinearity {
    let leaf = |s: SymbolId| Nonlinearity {
        degree: Degree::Finite(vars.contains(&s) as u32),
        ..Default::default()
    };
    let classes = classify_cone(g, exprs, &leaf, &mut HashMap::default());
    let mut acc = Nonlinearity::constant();
    for c in classes {
        acc.degree = acc.degree.plus(c.degree);
        acc.absorb(&c);
    }
    acc
}

type CallMemo = HashMap<(crate::func::FuncId, u32, Vec<Nonlinearity>), Nonlinearity>;

fn classify_cone<K: Field>(
    g: &Graph<K>,
    exprs: &[ExprId],
    leaf: &dyn Fn(SymbolId) -> Nonlinearity,
    calls: &mut CallMemo,
) -> Vec<Nonlinearity> {
    let cone = g.cone(exprs, false);
    let mut memo: Vec<Nonlinearity> = Vec::with_capacity(cone.nodes.len());
    for &e in cone.nodes.iter() {
        let c = match *g.node(e) {
            Node::Symbol(s) => leaf(s),
            Node::Call(o, l) => {
                let args = g
                    .full_args(o, l)
                    .iter()
                    .map(|&a| memo[cone.pos(a)])
                    .collect();
                let (f, out) = g.output(o);
                classify_call(g, f, out, args, leaf, calls)
            }
            Node::Scatter(s, t) => {
                let mut sum = Nonlinearity::constant();
                for r in g.scatter_of(s).reads(t) {
                    let args = (g.site_args(r.ctx, r.list).iter())
                        .map(|&a| memo[cone.pos(a)])
                        .collect();
                    sum = sum.plus(&classify_call(g, r.func, r.out, args, leaf, calls));
                }
                sum
            }
            _ => classify(g, e, |a| memo[cone.pos(a)]),
        };
        memo.push(c);
    }
    exprs.iter().map(|&e| memo[cone.pos(e)]).collect()
}

fn classify_call<K: Field>(
    g: &Graph<K>,
    f: crate::func::FuncId,
    out: u32,
    mut args: Vec<Nonlinearity>,
    leaf: &dyn Fn(SymbolId) -> Nonlinearity,
    calls: &mut CallMemo,
) -> Nonlinearity {
    let func = g.func(f);
    let n_params = func.params().len();
    for &s in func.globals_in(g).symbols.iter() {
        args.push(leaf(s));
    }
    let key = (f, out, args);
    if let Some(&c) = calls.get(&key) {
        return c;
    }
    let param_args = &key.2[..n_params];
    let c = match func.outputs()[out as usize] {
        crate::func::Output::Zero => Nonlinearity::constant(),
        crate::func::Output::Slot(_) => {
            if param_args.iter().all(Nonlinearity::is_constant) {
                Nonlinearity::constant()
            } else {
                let mut out = Nonlinearity::unbounded(|o| o.opaque = true);
                for a in param_args {
                    out.absorb(a);
                }
                out
            }
        }
        crate::func::Output::Expr(e) => {
            let params: HashMap<SymbolId, Nonlinearity> = func
                .params()
                .iter()
                .copied()
                .zip(param_args.iter().copied())
                .collect();
            let param_or_outer = |s: SymbolId| params.get(&s).copied().unwrap_or_else(|| leaf(s));
            classify_cone(g, &[e], &param_or_outer, calls)[0]
        }
    };
    calls.insert(key, c);
    c
}

fn classify<K: Field>(
    g: &Graph<K>,
    expr: ExprId,
    sub: impl Fn(ExprId) -> Nonlinearity,
) -> Nonlinearity {
    let parts = || g.operands(expr).iter().map(|&a| sub(a)).collect::<Vec<_>>();
    let joined = |parts: &[Nonlinearity], mut out: Nonlinearity| {
        for c in parts {
            out.absorb(c);
        }
        out
    };
    match *g.node(expr) {
        Node::Const(_) => Nonlinearity::constant(),
        Node::Symbol(_) | Node::Call(..) | Node::Scatter(..) => {
            unreachable!("classified by the cone sweep")
        }
        Node::Neg(a) => sub(a),
        Node::Add(a, b) => sub(a).plus(&sub(b)),
        Node::Mul(a, b) => joined(
            &[sub(a), sub(b)],
            Nonlinearity {
                degree: sub(a).degree.times(sub(b).degree),
                ..Default::default()
            },
        ),
        Node::Pow(a, n) => {
            let ca = sub(a);
            if n == 0 || ca.is_constant() {
                Nonlinearity::constant()
            } else if n > 0 {
                Nonlinearity {
                    degree: ca.degree.power(n as u32),
                    ..ca
                }
            } else {
                joined(&[ca], Nonlinearity::unbounded(|o| o.rational = true))
            }
        }
        Node::Unary(op, a) => {
            let ca = sub(a);
            if ca.is_constant() {
                Nonlinearity::constant()
            } else {
                joined(
                    &[ca],
                    Nonlinearity::unbounded(|o| o.transcendental.insert(op)),
                )
            }
        }
        // https://github.com/milanofthe/rsdag/issues/242
        Node::Binary(..) | Node::Cmp(..) => {
            let parts = parts();
            if parts.iter().all(Nonlinearity::is_constant) {
                return Nonlinearity::constant();
            }
            let out = Nonlinearity::unbounded(|o| {
                if let Node::Cmp(..) = g.node(expr) {
                    o.piecewise = true;
                }
            });
            joined(&parts, out)
        }
        Node::Select(c, t, e) => {
            let (cc, ct, ce) = (sub(c), sub(t), sub(e));
            let out = if cc.is_constant() {
                Nonlinearity {
                    degree: ct.degree.plus(ce.degree),
                    ..Default::default()
                }
            } else {
                Nonlinearity::unbounded(|o| o.piecewise = true)
            };
            joined(&[cc, ct, ce], out)
        }
        Node::Reduce(op, _) => {
            let parts = parts();
            let mut out = joined(&parts, Nonlinearity::constant());
            out.degree = match op {
                ReduceOp::Sum => parts
                    .iter()
                    .fold(Degree::Finite(0), |d, c| d.plus(c.degree)),
                ReduceOp::Product => parts
                    .iter()
                    .fold(Degree::Finite(0), |d, c| d.times(c.degree)),
                ReduceOp::Min | ReduceOp::Max => {
                    if parts.iter().all(Nonlinearity::is_constant) {
                        Degree::Finite(0)
                    } else {
                        out.piecewise = true;
                        Degree::Unbounded
                    }
                }
            };
            out
        }
        Node::Dot(l) => {
            let (a, b) = g.dot_args(l);
            let mut out = Nonlinearity::constant();
            for (&x, &y) in a.iter().zip(b) {
                let (cx, cy) = (sub(x), sub(y));
                out.degree = out.degree.plus(cx.degree.times(cy.degree));
                out.absorb(&cx);
                out.absorb(&cy);
            }
            out
        }
    }
}
