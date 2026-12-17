//! Symbolic differentiation over the DAG.
//!
//! Builds the derivative as new nodes in the same context, so common
//! subexpressions are shared (hash-consing) and the result can be exported or
//! differentiated again. Used to produce analytic Jacobians for DAE export.

use crate::field::Field;
use rustc_hash::FxHashMap as HashMap;

use crate::func::{FuncId, OutputId};
use crate::graph::{non_diff_prefix, Cone, Graph, Join, NodeTable, Set, Through};
use crate::node::{ArgList, BinOp, CmpOp, ExprId, Node, ReduceOp, ScatterId, SymbolId, UnaryOp};
use crate::scratch::Pooled;

/// Derivative of `expr` with respect to the symbol `wrt`.
pub fn differentiate<K: Field>(ctx: &mut Graph<K>, expr: ExprId, wrt: SymbolId) -> ExprId {
    let _s = rsprobe::scope!("differentiate");
    let mut memo = NodeTable::new(ctx.len());
    let mut calls = CallOperands::new(&|_| true);
    forward(ctx, &[expr], wrt, &mut memo, &|_| true, &mut calls)[0]
}

// https://github.com/milanofthe/rsdag/issues/242
fn unary_factor<K: Field>(ctx: &mut Graph<K>, op: UnaryOp, a: ExprId) -> ExprId {
    match op {
        UnaryOp::Exp => {
            let limit = ctx.konst_f64(crate::semantics::EXP_LIMIT);
            let above_limit = ctx.cmp(CmpOp::Gt, a, limit);
            let primal_exp = ctx.exp(a);
            let tail_slope = ctx.konst_f64(crate::semantics::EXP_AT_LIMIT);
            ctx.select(above_limit, tail_slope, primal_exp)
        }
        UnaryOp::Ln => {
            let floor = ctx.konst_f64(crate::semantics::LN_FLOOR);
            let clamped_flat = ctx.cmp(CmpOp::Le, a, floor);
            let inv_a = ctx.recip(a);
            let zero = ctx.zero();
            ctx.select(clamped_flat, zero, inv_a)
        }
        UnaryOp::Sqrt => {
            let s = ctx.sqrt(a);
            let rs = ctx.recip(s);
            let half = ctx.ratio(1, 2);
            let d = ctx.mul(half, rs);
            let zero = ctx.zero();
            let clamped_to_zero = ctx.cmp(CmpOp::Le, a, zero);
            ctx.select(clamped_to_zero, zero, d)
        }
        UnaryOp::Sin => ctx.cos(a),
        UnaryOp::Cos => {
            let s = ctx.sin(a);
            ctx.neg(s)
        }
        UnaryOp::Floor => ctx.zero(),
        UnaryOp::Sinh => ctx.cosh(a),
        UnaryOp::Cosh => ctx.sinh(a),
        UnaryOp::Tanh => {
            let t = ctx.tanh(a);
            let t2 = ctx.mul(t, t);
            let one = ctx.one();
            ctx.sub(one, t2)
        }
        UnaryOp::Atan => {
            let a2 = ctx.mul(a, a);
            let one = ctx.one();
            let denom = ctx.add(one, a2);
            ctx.recip(denom)
        }
        UnaryOp::Tan => {
            let t = ctx.unary(UnaryOp::Tan, a);
            let t2 = ctx.mul(t, t);
            let one = ctx.one();
            ctx.add(one, t2)
        }
        UnaryOp::Log10 => {
            let r = ctx.recip(a);
            let c = ctx.konst_f64(1.0 / std::f64::consts::LN_10);
            ctx.mul(c, r)
        }
        UnaryOp::Log2 => {
            let r = ctx.recip(a);
            let c = ctx.konst_f64(1.0 / std::f64::consts::LN_2);
            ctx.mul(c, r)
        }
        UnaryOp::Log1p => {
            let one = ctx.one();
            let d = ctx.add(one, a);
            ctx.recip(d)
        }
        UnaryOp::Expm1 => {
            let limit = ctx.konst_f64(crate::semantics::EXP_LIMIT);
            let above_limit = ctx.cmp(CmpOp::Gt, a, limit);
            let primal_expm1 = ctx.unary(UnaryOp::Expm1, a);
            let one = ctx.one();
            let unguarded_exp = ctx.add(primal_expm1, one);
            let guarded_exp = ctx.exp(a);
            ctx.select(above_limit, unguarded_exp, guarded_exp)
        }
        UnaryOp::Cbrt => {
            let c = ctx.unary(UnaryOp::Cbrt, a);
            let c2 = ctx.mul(c, c);
            let degree = ctx.konst_int(crate::constants::CBRT_DEGREE);
            let d = ctx.mul(degree, c2);
            ctx.recip(d)
        }
        UnaryOp::Abs => ctx.unary(UnaryOp::Sign, a),
        UnaryOp::Sign | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::RandUniform => {
            ctx.zero()
        }
        UnaryOp::Asin | UnaryOp::Acos => {
            let a2 = ctx.mul(a, a);
            let one = ctx.one();
            let d = ctx.sub(one, a2);
            let s = ctx.sqrt(d);
            let r = ctx.recip(s);
            if op == UnaryOp::Asin {
                r
            } else {
                ctx.neg(r)
            }
        }
        UnaryOp::Asinh => {
            let a2 = ctx.mul(a, a);
            let one = ctx.one();
            let d = ctx.add(one, a2);
            let s = ctx.sqrt(d);
            ctx.recip(s)
        }
        UnaryOp::Acosh => {
            let a2 = ctx.mul(a, a);
            let one = ctx.one();
            let d = ctx.sub(a2, one);
            let s = ctx.sqrt(d);
            ctx.recip(s)
        }
        UnaryOp::Atanh => {
            let a2 = ctx.mul(a, a);
            let one = ctx.one();
            let d = ctx.sub(one, a2);
            ctx.recip(d)
        }
        UnaryOp::Erf | UnaryOp::Erfc => {
            let a2 = ctx.mul(a, a);
            let na2 = ctx.neg(a2);
            let e = ctx.exp(na2);
            let c = ctx.konst_f64(std::f64::consts::FRAC_2_SQRT_PI);
            let d = ctx.mul(c, e);
            if op == UnaryOp::Erf {
                d
            } else {
                ctx.neg(d)
            }
        }
        UnaryOp::Lgamma => ctx.unary(UnaryOp::Digamma, a),
        UnaryOp::Tgamma => {
            let g = ctx.unary(UnaryOp::Tgamma, a);
            let p = ctx.unary(UnaryOp::Digamma, a);
            ctx.mul(g, p)
        }
        UnaryOp::Digamma => ctx.unary(UnaryOp::Trigamma, a),
        UnaryOp::Trigamma => {
            panic!("rsdag: the derivative of trigamma (polygamma of order 2) is not available")
        }
    }
}

fn binary_partials<K: Field>(
    ctx: &mut Graph<K>,
    op: BinOp,
    a: ExprId,
    b: ExprId,
    want: [bool; 2],
) -> [ExprId; 2] {
    let zero = ctx.zero();
    match op {
        BinOp::Powf => {
            let da = if want[0] {
                let one = ctx.one();
                let bm1 = ctx.sub(b, one);
                let p = ctx.binary(BinOp::Powf, a, bm1);
                ctx.mul(b, p)
            } else {
                zero
            };
            let db = if want[1] {
                let ab = ctx.binary(BinOp::Powf, a, b);
                let log2 = ctx.unary(UnaryOp::Log2, a);
                let ln2 = ctx.konst_f64(std::f64::consts::LN_2);
                let ln = ctx.mul(log2, ln2);
                let slope = ctx.mul(ab, ln);
                let zero_base = ctx.cmp(CmpOp::Eq, a, zero);
                let positive_exponent = ctx.cmp(CmpOp::Gt, b, zero);
                let constant = ctx.mul(zero_base, positive_exponent);
                ctx.select(constant, zero, slope)
            } else {
                zero
            };
            [da, db]
        }
        BinOp::FloorDiv => [zero, zero],
        BinOp::Mod | BinOp::FloorMod => {
            let db = if want[1] {
                let quotient = if op == BinOp::FloorMod {
                    ctx.floordiv(a, b)
                } else {
                    let q = ctx.div(a, b);
                    ctx.unary(UnaryOp::Trunc, q)
                };
                ctx.neg(quotient)
            } else {
                zero
            };
            [ctx.one(), db]
        }
        BinOp::Atan2 => {
            let h = ctx.binary(BinOp::Hypot, a, b);
            let mut partial = |x| {
                let unit = ctx.div(x, h);
                ctx.div(unit, h)
            };
            let da = if want[0] { partial(b) } else { zero };
            let db = if want[1] {
                let d = partial(a);
                ctx.neg(d)
            } else {
                zero
            };
            [da, db]
        }
        BinOp::Hypot => {
            let h = ctx.binary(BinOp::Hypot, a, b);
            let r = ctx.recip(h);
            let da = if want[0] { ctx.mul(a, r) } else { zero };
            let db = if want[1] { ctx.mul(b, r) } else { zero };
            [da, db]
        }
        BinOp::RandStream => [zero, zero],
    }
}

fn extremum_masks<K: Field>(ctx: &mut Graph<K>, result: ExprId, args: &[ExprId]) -> Vec<ExprId> {
    let one = ctx.one();
    let mut available = one;
    args.iter()
        .map(|&x| {
            let equal = ctx.cmp(CmpOp::Eq, x, result);
            let mask = ctx.mul(available, equal);
            let different = ctx.sub(one, equal);
            available = ctx.mul(available, different);
            mask
        })
        .collect()
}

fn cofactors<K: Field>(
    ctx: &mut Graph<K>,
    args: &[ExprId],
    want: impl Fn(usize) -> bool,
) -> Vec<Option<ExprId>> {
    let mut prefix = Vec::with_capacity(args.len());
    let mut acc = ctx.one();
    for &x in args {
        prefix.push(acc);
        acc = ctx.mul(acc, x);
    }
    let mut out = vec![None; args.len()];
    let mut suffix = ctx.one();
    for i in (0..args.len()).rev() {
        if want(i) {
            out[i] = Some(ctx.mul(prefix[i], suffix));
        }
        suffix = ctx.mul(suffix, args[i]);
    }
    out
}

pub(crate) struct CallOperands<'a> {
    live: &'a dyn Fn(ExprId) -> bool,
    live_by_call: HashMap<ExprId, Box<[(u32, ExprId)]>>,
    live_by_entry: HashMap<ExprId, Box<[(u32, u32, ExprId)]>>,
}

impl<'a> CallOperands<'a> {
    pub(crate) fn new(live: &'a dyn Fn(ExprId) -> bool) -> Self {
        CallOperands {
            live,
            live_by_call: HashMap::default(),
            live_by_entry: HashMap::default(),
        }
    }

    fn live_terms<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        e: ExprId,
        s: ScatterId,
        t: u32,
    ) -> &[(u32, u32, ExprId)] {
        let live = self.live;
        self.live_by_entry.entry(e).or_insert_with(|| {
            let mut all = Vec::new();
            for (i, r) in ctx.scatter_of(s).reads(t).enumerate() {
                for &p in ctx.output_support(r.func, r.out).iter() {
                    let c = ctx.site_operand(r.func, r.ctx, r.list, p);
                    if live(c) {
                        all.push((i as u32, p, c));
                    }
                }
            }
            all.into()
        })
    }

    fn live_operands<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        e: ExprId,
        o: OutputId,
        l: ArgList,
    ) -> &[(u32, ExprId)] {
        let live = self.live;
        self.live_by_call.entry(e).or_insert_with(|| {
            let (f, k) = ctx.output(o);
            (ctx.output_support(f, k).iter())
                .map(|&p| (p, ctx.call_operand(o, l, p)))
                .filter(|&(_, c)| live(c))
                .collect()
        })
    }
}

pub(crate) fn carrying<K: Field>(ctx: &Graph<K>, e: ExprId, out: &mut Vec<ExprId>) {
    out.clear();
    match *ctx.node(e) {
        Node::Call(o, l) => {
            let (f, k) = ctx.output(o);
            out.extend(
                ctx.output_support(f, k)
                    .iter()
                    .map(|&p| ctx.call_operand(o, l, p)),
            );
        }
        Node::Scatter(s, t) => {
            for r in ctx.scatter_of(s).reads(t) {
                out.extend(
                    (ctx.output_support(r.func, r.out).iter())
                        .map(|&p| ctx.site_operand(r.func, r.ctx, r.list, p)),
                );
            }
        }
        ref node => out.extend_from_slice(&ctx.operands(e)[non_diff_prefix(node)..]),
    }
}

pub(crate) fn forward<K: Field>(
    ctx: &mut Graph<K>,
    roots: &[ExprId],
    wrt: SymbolId,
    memo: &mut NodeTable<ExprId>,
    moves: &dyn Fn(ExprId) -> bool,
    calls: &mut CallOperands,
) -> Vec<ExprId> {
    let zero = ctx.zero();
    let mut fixed: Pooled<Vec<ExprId>> = Pooled::take_uncleared();
    fixed.clear();
    let cone = {
        let (g, memo) = (&*ctx, &*memo);
        let operands = |e: ExprId, ops: &mut Vec<ExprId>| {
            if memo.get(e).is_some() {
                return;
            }
            match *g.node(e) {
                Node::Call(o, l) => {
                    ops.extend(calls.live_operands(g, e, o, l).iter().map(|&(_, c)| c))
                }
                Node::Scatter(s, t) => {
                    ops.extend(calls.live_terms(g, e, s, t).iter().map(|&(_, _, c)| c))
                }
                _ => carrying(g, e, ops),
            }
            fixed.extend(ops.iter().filter(|&&c| memo.get(c).is_none() && !moves(c)));
        };
        g.cone_by(roots, operands, |c| memo.get(c).is_none() && moves(c))
    };
    for &c in fixed.iter() {
        memo.set(c, zero);
    }
    for &e in cone.nodes.iter() {
        if memo.get(e).is_none() {
            let d = tangent(ctx, e, wrt, memo, calls);
            memo.set(e, d);
        }
    }
    roots
        .iter()
        .map(|&r| memo.get(r).expect("root differentiated"))
        .collect()
}

fn tangent<K: Field>(
    ctx: &mut Graph<K>,
    e: ExprId,
    wrt: SymbolId,
    memo: &mut NodeTable<ExprId>,
    calls: &mut CallOperands,
) -> ExprId {
    let zero = ctx.zero();
    let node = *ctx.node(e);
    if let Node::Symbol(s) = node {
        return if s == wrt { ctx.one() } else { zero };
    }
    let d = |c: ExprId| memo.get(c).expect("operand differentiated");
    let no_operand_moves = match node {
        Node::Call(o, l) => calls
            .live_operands(ctx, e, o, l)
            .iter()
            .all(|&(_, c)| d(c) == zero),
        Node::Scatter(s, t) => {
            (calls.live_terms(ctx, e, s, t).iter()).all(|&(_, _, c)| d(c) == zero)
        }
        _ => ctx.operands(e)[non_diff_prefix(&node)..]
            .iter()
            .all(|&c| d(c) == zero),
    };
    if no_operand_moves {
        return zero;
    }
    match node {
        Node::Const(_) | Node::Symbol(_) | Node::Cmp(..) => unreachable!("no moving operand"),
        Node::Add(a, b) => ctx.add(d(a), d(b)),
        Node::Mul(a, b) => {
            let t1 = ctx.mul(d(a), b);
            let t2 = ctx.mul(a, d(b));
            ctx.add(t1, t2)
        }
        Node::Neg(a) => ctx.neg(d(a)),
        Node::Pow(a, n) => {
            let coeff = ctx.konst_int(n);
            let p = ctx.pow_i(a, n - 1);
            let cp = ctx.mul(coeff, p);
            ctx.mul(cp, d(a))
        }
        Node::Unary(op, a) => {
            let factor = unary_factor(ctx, op, a);
            ctx.mul(factor, d(a))
        }
        Node::Binary(op, a, b) => {
            let (da, db) = (d(a), d(b));
            let [pa, pb] = binary_partials(ctx, op, a, b, [da != zero, db != zero]);
            let t1 = ctx.mul(pa, da);
            let t2 = ctx.mul(pb, db);
            ctx.add(t1, t2)
        }
        Node::Select(c, t, f) => ctx.select(c, d(t), d(f)),
        Node::Reduce(op, l) => match op {
            ReduceOp::Sum => {
                let dargs: Vec<ExprId> = ctx.args(l).iter().map(|&a| d(a)).collect();
                ctx.reduce(ReduceOp::Sum, dargs)
            }
            ReduceOp::Product => {
                let args = ctx.args(l).to_vec();
                let others = cofactors(ctx, &args, |i| d(args[i]) != zero);
                let mut terms = Vec::with_capacity(args.len());
                for (&a, other) in args.iter().zip(others) {
                    if let Some(other) = other {
                        terms.push(ctx.mul(d(a), other));
                    }
                }
                ctx.reduce(ReduceOp::Sum, terms)
            }
            ReduceOp::Min | ReduceOp::Max => {
                let args = ctx.args(l).to_vec();
                let masks = extremum_masks(ctx, e, &args);
                args.iter()
                    .zip(masks)
                    .fold(zero, |acc, (&x, mask)| ctx.select(mask, d(x), acc))
            }
        },
        Node::Dot(l) => {
            let (a, b) = ctx.dot_args(l);
            let (a, b) = (a.to_vec(), b.to_vec());
            let mut terms = Vec::with_capacity(a.len());
            for (&ai, &bi) in a.iter().zip(b.iter()) {
                let t1 = ctx.mul(d(ai), bi);
                let t2 = ctx.mul(ai, d(bi));
                terms.push(ctx.add(t1, t2));
            }
            ctx.reduce(ReduceOp::Sum, terms)
        }
        Node::Solve(l, i) => {
            let (n, a, b) = ctx.solve_args(l);
            let (a, b) = (a.to_vec(), b.to_vec());
            let x = ctx.solve_dense(a.clone(), b.clone());
            let mut rhs = Vec::with_capacity(n);
            for r in 0..n {
                let da: Vec<ExprId> = a[r * n..(r + 1) * n].iter().map(|&c| d(c)).collect();
                let dax = ctx.dot(da, x.clone());
                rhs.push(ctx.sub(d(b[r]), dax));
            }
            let dx = ctx.solve_dense(a, rhs);
            for (&xk, &dk) in x.iter().zip(&dx) {
                memo.set(xk, dk);
            }
            dx[i as usize]
        }
        Node::Call(o, l) => {
            let (f, out) = ctx.output(o);
            let moving: Vec<(u32, ExprId)> = (calls.live_operands(ctx, e, o, l).iter())
                .map(|&(i, c)| (i, d(c)))
                .filter(|&(_, da)| da != zero)
                .collect();
            chain(ctx, (f, ctx.context_of(o), l), out, &moving, zero)
        }
        Node::Scatter(s, t) => {
            let moving: Vec<(u32, (u32, ExprId))> = (calls.live_terms(ctx, e, s, t).iter())
                .map(|&(term, i, c)| (term, (i, d(c))))
                .filter(|&(_, (_, da))| da != zero)
                .collect();
            let reads: Vec<crate::graph::Read> = ctx.scatter_of(s).reads(t).collect();
            let mut acc = zero;
            for of_term in moving.chunk_by(|a, b| a.0 == b.0) {
                let r = reads[of_term[0].0 as usize];
                let moving: Vec<(u32, ExprId)> = of_term.iter().map(|m| m.1).collect();
                acc = chain(ctx, (r.func, r.ctx, r.list), r.out, &moving, acc);
            }
            acc
        }
    }
}

fn chain<K: Field>(
    ctx: &mut Graph<K>,
    (f, context, l): (FuncId, u32, ArgList),
    out: u32,
    moving: &[(u32, ExprId)],
    mut acc: ExprId,
) -> ExprId {
    if ctx.func(f).root().is_some() {
        return root_tangent(ctx, (f, context, l), out, moving, acc);
    }
    let params: Vec<u32> = moving.iter().map(|&(i, _)| i).collect();
    let partial_outputs = ctx.derivative_outputs(f, out, &params);
    for (&(_, dai), k) in moving.iter().zip(partial_outputs) {
        let partial = ctx.call_list_in(f, k, context, l);
        let term = ctx.mul(partial, dai);
        acc = ctx.add(acc, term);
    }
    acc
}

/// The point a call of the root function `g` stands for (see
/// [`Graph::root_point`]): the unknowns, a call of its function there, and
/// the derivatives of that call's residuals with respect to the unknowns,
/// row-major.
struct RootAt {
    z: Vec<ExprId>,
    f: (FuncId, u32, ArgList),
    residuals: Box<[u32]>,
    jacobian: Vec<ExprId>,
}

impl RootAt {
    fn new<K: Field>(ctx: &mut Graph<K>, (g, context, l): (FuncId, u32, ArgList)) -> RootAt {
        let root = ctx.func(g).root().expect("a root function");
        let (f, unknowns, residuals) = (root.f, root.unknowns.clone(), root.residuals.clone());
        let (z, lf) = ctx.root_point(g, context, l);
        let (zero, one) = (ctx.zero(), ctx.one());
        let site = (f, crate::graph::NO_CONTEXT, lf);
        let mut jacobian = Vec::with_capacity(z.len() * z.len());
        for &r in residuals.iter() {
            for &u in unknowns.iter() {
                jacobian.push(chain(ctx, site, r, &[(u, one)], zero));
            }
        }
        RootAt {
            z,
            f: site,
            residuals,
            jacobian,
        }
    }
}

// https://github.com/milanofthe/rsdag/issues/242
/// The tangent of output `out` of a call of the root function `g`, the
/// call's operands moving as `moving` says: by the implicit function
/// theorem, the tangent `dz` of the unknowns solves `(dr/dz) dz = -dr`,
/// where `dr` is the tangent of the residuals with the unknowns held. A
/// guess and a tolerance do not move the root, and the scaled residual
/// has no derivative.
fn root_tangent<K: Field>(
    ctx: &mut Graph<K>,
    site: (FuncId, u32, ArgList),
    out: u32,
    moving: &[(u32, ExprId)],
    acc: ExprId,
) -> ExprId {
    let root = ctx.func(site.0).root().expect("a root function");
    let (n, m) = (root.unknowns.len(), ctx.func(root.f).params().len());
    let held = |&&(i, _): &&(u32, ExprId)| (i as usize) < m && !root.unknowns.contains(&i);
    let moving: Vec<(u32, ExprId)> = moving.iter().filter(held).copied().collect();
    if out as usize >= n || moving.is_empty() {
        return acc;
    }
    let at = RootAt::new(ctx, site);
    let zero = ctx.zero();
    let rhs: Vec<ExprId> = (at.residuals.iter())
        .map(|&r| {
            let dr = chain(ctx, at.f, r, &moving, zero);
            ctx.neg(dr)
        })
        .collect();
    let dz = ctx.solve_dense(at.jacobian, rhs);
    ctx.add(acc, dz[out as usize])
}

/// A sparse matrix of expressions: for each row, the `(column, entry)`
/// pairs that are not the structural zero, in ascending column order.
pub type SparseRows = Vec<Vec<(usize, ExprId)>>;

pub use crate::constants::REVERSE_MIN_TOUCHED;

/// Sparse Jacobian of `residuals` with respect to `wrt`: row `i` lists the
/// nonzero `(column, d residuals[i] / d wrt[column])`, by column.
///
/// Only the symbols a row reads through operands that carry a derivative
/// can have a nonzero one: through a call, the ones the called output reads
/// (its output support).
/// A row that touches few unknowns is differentiated forward, one sweep
/// per unknown, and a sweep is shared by every such row that touches that
/// unknown, so a subexpression common to several rows (a device current
/// in two node equations) is differentiated once per unknown, not once per
/// row. A row that touches [`REVERSE_MIN_TOUCHED`] unknowns or more (a
/// scalar output over a deep shared graph, a node many devices meet at)
/// takes one reverse sweep instead: its cost is the row's graph once, not
/// once per unknown.
///
/// A row that is an entry of a scatter ([`Graph::scatter`]) is
/// differentiated by its sites: the entries of the Jacobian are the entries
/// of a scatter over the same sites, which places the derivative outputs of
/// their functions, so the Jacobian of many instances costs their maps and
/// one derivative per function, output and parameter. That holds for a site
/// whose operands are unknowns themselves or read none; the terms of any
/// other site are differentiated as the calls they are.
pub fn sparse_jacobian<K: Field>(
    ctx: &mut Graph<K>,
    residuals: &[ExprId],
    wrt: &[SymbolId],
) -> SparseRows {
    let _s = rsprobe::scope!("sparse jacobian");
    let entries: Vec<(usize, ScatterId, u32)> = (residuals.iter().enumerate())
        .filter_map(|(i, &r)| match *ctx.node(r) {
            Node::Scatter(s, t) => Some((i, s, t)),
            _ => None,
        })
        .collect();
    if entries.is_empty() {
        return jacobian_of_expressions(ctx, residuals, wrt);
    }
    let (mut rows, terms_as_calls) = {
        let _s = rsprobe::scope!("scatter");
        jacobian_of_entries(ctx, residuals.len(), &entries, wrt)
    };
    let zero = ctx.zero();
    let mut expressions = residuals.to_vec();
    for &(i, _, _) in &entries {
        expressions[i] = zero;
    }
    expressions.extend(terms_as_calls.iter().map(|&(_, e)| e));
    let of_expressions = jacobian_of_expressions(ctx, &expressions, wrt);
    for (k, row) in of_expressions.into_iter().enumerate() {
        let i = match k.checked_sub(residuals.len()) {
            Some(k) => terms_as_calls[k].0,
            None => k,
        };
        if !row.is_empty() {
            rows[i] = sum_of_rows(ctx, &rows[i], &row);
        }
    }
    rows
}

fn sum_of_rows<K: Field>(
    ctx: &mut Graph<K>,
    a: &[(usize, ExprId)],
    b: &[(usize, ExprId)],
) -> Vec<(usize, ExprId)> {
    let mut sum = Vec::with_capacity(a.len() + b.len());
    let (mut ia, mut ib) = (0, 0);
    while ia < a.len() || ib < b.len() {
        let column = |row: &[(usize, ExprId)], k: usize| row.get(k).map_or(usize::MAX, |e| e.0);
        let (ca, cb) = (column(a, ia), column(b, ib));
        let entry = match ca.cmp(&cb) {
            std::cmp::Ordering::Less => a[ia].1,
            std::cmp::Ordering::Greater => b[ib].1,
            std::cmp::Ordering::Equal => ctx.add(a[ia].1, b[ib].1),
        };
        if !ctx.is_zero(entry) {
            sum.push((ca.min(cb), entry));
        }
        ia += usize::from(ca <= cb);
        ib += usize::from(cb <= ca);
    }
    sum
}

fn jacobian_of_entries<K: Field>(
    ctx: &mut Graph<K>,
    n_rows: usize,
    entries: &[(usize, ScatterId, u32)],
    wrt: &[SymbolId],
) -> (SparseRows, Vec<(usize, ExprId)>) {
    use crate::graph::{Part, Placed, Read};
    let column: HashMap<SymbolId, u32> = (wrt.iter().enumerate())
        .map(|(j, &s)| (s, j as u32))
        .collect();
    let mut rows: SparseRows = vec![Vec::new(); n_rows];
    let mut terms_as_calls: Vec<(usize, ExprId)> = Vec::new();
    let mut scatters: Vec<ScatterId> = entries.iter().map(|e| e.1).collect();
    scatters.sort_unstable();
    scatters.dedup();
    for s in scatters {
        let scatter = ctx.scatter_of(s).clone();
        let of_scatter = || entries.iter().filter(move |e| e.1 == s);
        const UNREAD: u8 = 0;
        const DIRECT: u8 = 1;
        const THROUGH_AN_EXPRESSION: u8 = 2;
        let mut site_class: Vec<Vec<u8>> = (scatter.parts.iter())
            .map(|p| vec![UNREAD; p.sites.len()])
            .collect();
        let operands_of = |ctx: &Graph<K>, r: &Read| -> Vec<ExprId> {
            let mut ops = ctx.site_args(r.ctx, r.list).into_owned();
            ops.extend_from_slice(&ctx.globals(r.func));
            ops
        };
        let mut operands: Vec<ExprId> = Vec::new();
        let mut listed = rustc_hash::FxHashSet::default();
        for &(_, _, t) in of_scatter() {
            for r in scatter.reads(t) {
                let class = &mut site_class[r.part as usize][r.site as usize];
                if *class == UNREAD {
                    *class = DIRECT;
                    operands.extend(
                        operands_of(ctx, &r)
                            .into_iter()
                            .filter(|&a| listed.insert(a)),
                    );
                }
            }
        }
        drop(listed);
        let moved = ctx.flow(&operands, Through::Carries, |n| match *n {
            Node::Symbol(s) => column
                .get(&s)
                .map_or(Set::bottom(), |&j| Set::one(j, wrt.len())),
            _ => Set::bottom(),
        });
        let column_of = |ctx: &Graph<K>, a: ExprId| ctx.as_symbol(a).and_then(|s| column.get(&s));
        let mut classified = rustc_hash::FxHashSet::default();
        for &(_, _, t) in of_scatter() {
            for r in scatter.reads(t) {
                if !classified.insert((r.part, r.site)) {
                    continue;
                }
                let direct = ctx.func(r.func).root().is_none()
                    && (operands_of(ctx, &r).iter())
                        .all(|&a| moved.get(a).is_bottom() || column_of(ctx, a).is_some());
                if !direct {
                    site_class[r.part as usize][r.site as usize] = THROUGH_AN_EXPRESSION;
                }
            }
        }
        drop((classified, moved));
        let is_direct = |r: &Read| site_class[r.part as usize][r.site as usize] == DIRECT;
        let mut support: HashMap<(FuncId, u32), std::sync::Arc<[u32]>> = HashMap::default();
        let mut moving_params: HashMap<(FuncId, u32), Vec<u32>> = HashMap::default();
        for &(_, _, t) in of_scatter() {
            for r in scatter.reads(t).filter(is_direct) {
                let reads = (support.entry((r.func, r.out)))
                    .or_insert_with(|| ctx.output_support(r.func, r.out));
                let params = moving_params.entry((r.func, r.out)).or_default();
                for &p in reads.iter() {
                    let operand = ctx.site_operand(r.func, r.ctx, r.list, p);
                    if column_of(ctx, operand).is_some() && !params.contains(&p) {
                        params.push(p);
                    }
                }
            }
        }
        let mut wanted: Vec<((FuncId, u32), Vec<u32>)> = moving_params.into_iter().collect();
        wanted.sort_unstable();
        let mut partial: HashMap<(FuncId, u32, u32), u32> = HashMap::default();
        for ((f, out), mut params) in wanted {
            params.sort_unstable();
            let outputs = ctx.derivative_outputs(f, out, &params);
            for (p, d) in params.into_iter().zip(outputs) {
                if !matches!(ctx.func(f).outputs()[d as usize], crate::func::Output::Zero) {
                    partial.insert((f, out, p), d);
                }
            }
        }
        let mut placed: Vec<(usize, u32, Placed)> = Vec::new();
        for &(i, _, t) in of_scatter() {
            let mut as_calls: Option<ExprId> = None;
            for r in scatter.reads(t) {
                if !is_direct(&r) {
                    let call = ctx.call_list_in(r.func, r.out, r.ctx, r.list);
                    as_calls = Some(match as_calls {
                        Some(sum) => ctx.add(sum, call),
                        None => call,
                    });
                    continue;
                }
                for &p in support[&(r.func, r.out)].iter() {
                    let Some(&d) = partial.get(&(r.func, r.out, p)) else {
                        continue;
                    };
                    let operand = ctx.site_operand(r.func, r.ctx, r.list, p);
                    if let Some(&j) = column_of(ctx, operand) {
                        let term = Placed {
                            entry: 0,
                            part: r.part,
                            site: r.site,
                            out: d,
                        };
                        placed.push((i, j, term));
                    }
                }
            }
            terms_as_calls.extend(as_calls.map(|e| (i, e)));
        }
        placed.sort_unstable_by_key(|&(i, j, term)| (i, j, term));
        let mut at: Vec<(usize, u32)> = Vec::new();
        let terms: Vec<Placed> = (placed.into_iter())
            .map(|(i, j, term)| {
                if at.last() != Some(&(i, j)) {
                    at.push((i, j));
                }
                Placed {
                    entry: at.len() as u32 - 1,
                    ..term
                }
            })
            .collect();
        rsprobe::add!("terms", terms.len());
        rsprobe::add!("entries", at.len());
        let parts: Vec<Part> = (scatter.parts.iter())
            .map(|p| Part {
                func: p.func,
                ctx: p.ctx,
                sites: p.sites.clone(),
            })
            .collect();
        for (entry, e) in ctx.scatter_placed(parts, terms) {
            let (i, j) = at[entry as usize];
            rows[i].push((j as usize, e));
        }
    }
    (rows, terms_as_calls)
}

fn jacobian_of_expressions<K: Field>(
    ctx: &mut Graph<K>,
    residuals: &[ExprId],
    wrt: &[SymbolId],
) -> SparseRows {
    let nodes = ctx.len();
    let col: rustc_hash::FxHashMap<SymbolId, u32> = wrt
        .iter()
        .enumerate()
        .map(|(j, &s)| (s, j as u32))
        .collect();
    let flow = ctx.flow(residuals, Through::Carries, |n| match *n {
        Node::Symbol(s) => col
            .get(&s)
            .map_or(Set::bottom(), |&j| Set::one(j, wrt.len())),
        _ => Set::bottom(),
    });
    let touched: Vec<Vec<(usize, SymbolId)>> = residuals
        .iter()
        .map(|&r| {
            flow.get(r)
                .iter()
                .map(|j| (j as usize, wrt[j as usize]))
                .collect()
        })
        .collect();
    let mut rows: SparseRows = vec![Vec::new(); residuals.len()];
    let mut forward_rows_by_col: Vec<Vec<usize>> = vec![Vec::new(); wrt.len()];
    for (i, t) in touched.iter().enumerate() {
        if t.len() >= REVERSE_MIN_TOUCHED {
            let syms: Vec<SymbolId> = t.iter().map(|&(_, s)| s).collect();
            let g = gradient(ctx, residuals[i], &syms);
            rows[i] = t.iter().map(|&(j, _)| j).zip(g).collect();
        } else {
            for &(j, _) in t {
                forward_rows_by_col[j].push(i);
            }
        }
    }
    {
        let _s = rsprobe::scope!("forward");
        let mut memo = NodeTable::new(ctx.len());
        let moved_by_some_column = |c: ExprId| !flow.get(c).is_bottom();
        let mut calls = CallOperands::new(&moved_by_some_column);
        for (j, members) in forward_rows_by_col.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            rsprobe::add!("sweeps", 1);
            memo.begin(ctx.len());
            let roots: Vec<ExprId> = members.iter().map(|&i| residuals[i]).collect();
            let support_holds_column = |c: ExprId| flow.get(c).contains(j as u32);
            let col = forward(
                ctx,
                &roots,
                wrt[j],
                &mut memo,
                &support_holds_column,
                &mut calls,
            );
            for (&i, d) in members.iter().zip(col) {
                rows[i].push((j, d));
            }
        }
    }
    for row in rows.iter_mut() {
        row.retain(|&(_, e)| !ctx.is_zero(e));
    }
    rsprobe::add!("entries", rows.iter().map(Vec::len).sum::<usize>());
    rsprobe::add!("nodes", ctx.len() - nodes);
    rows
}

/// `roots` as affine functions of `syms`: per root its value at `syms` all
/// zero and its coefficients, `(column, d root / d syms[column])` by
/// column, so `root = rest + sum coef * sym`. `Err(i)` where root `i` is not
/// affine in them (a coefficient reads one of `syms`).
pub fn affine_in<K: Field>(
    ctx: &mut Graph<K>,
    roots: &[ExprId],
    syms: &[SymbolId],
) -> Result<(Vec<ExprId>, SparseRows), usize> {
    let coefs = sparse_jacobian(ctx, roots, syms);
    let all: Vec<ExprId> = coefs.iter().flatten().map(|&(_, c)| c).collect();
    let mut nonaffine = ctx.depends_on(&all, syms).into_iter();
    for (i, row) in coefs.iter().enumerate() {
        if nonaffine.by_ref().take(row.len()).any(|d| d) {
            return Err(i);
        }
    }
    let zero = ctx.zero();
    let at_zero: HashMap<SymbolId, ExprId> = syms.iter().map(|&s| (s, zero)).collect();
    Ok((crate::transform::substitute(ctx, roots, &at_zero), coefs))
}

/// The vector-Jacobian product of `outputs` by `wrt`, over weights of its
/// own: the gradient of `sum_k w_k outputs[k]` by `wrt` (one reverse sweep),
/// and the weights `w_k`, symbols of their own (a name no symbol of the
/// graph has) an evaluation binds. Every entry is linear in the weights.
pub fn vjp<K: Field>(
    ctx: &mut Graph<K>,
    outputs: &[ExprId],
    wrt: &[SymbolId],
) -> (Vec<SymbolId>, Vec<ExprId>) {
    let mut weights = Vec::with_capacity(outputs.len());
    let mut terms = Vec::with_capacity(outputs.len());
    for &e in outputs {
        let w = ctx.fresh_symbol("vjp$w");
        weights.push(w);
        let we = ctx.symbol_expr(w);
        terms.push(ctx.mul(we, e));
    }
    let f = ctx.reduce(ReduceOp::Sum, terms);
    (weights, gradient(ctx, f, wrt))
}

/// Reverse-mode symbolic gradient: `d(f)/d(wrt[j])` for every `j`, built in ONE
/// adjoint sweep over the reachable sub-DAG instead of one forward sweep per
/// symbol -- the right shape for a scalar objective over many leaves (a
/// parameter gradient). The local rules (domain-guard mirroring, `Select` /
/// `Min` / `Max` subgradients) are shared with [`differentiate`], so both modes
/// return the same values everywhere; only the graph shape of the result
/// differs. The result is an ordinary expression in the same context, so it can
/// be differentiated again.
pub fn gradient<K: Field>(ctx: &mut Graph<K>, f: ExprId, wrt: &[SymbolId]) -> Vec<ExprId> {
    let _s = rsprobe::scope!("gradient");
    let cone = (ctx.cone_by(&[f], |e, ops| carrying(ctx, e, ops), |_| true)).in_arena_order();
    let nodes = &cone.nodes;
    let at = |e: ExprId| cone.pos(e);
    let wanted: rustc_hash::FxHashSet<SymbolId> = wrt.iter().copied().collect();
    let mut active = vec![false; nodes.len()];
    let mut ops = Vec::new();
    for (k, &e) in nodes.iter().enumerate() {
        active[k] = match *ctx.node(e) {
            Node::Symbol(s) => wanted.contains(&s),
            _ => {
                carrying(ctx, e, &mut ops);
                ops.iter().any(|&c| active[at(c)])
            }
        };
    }
    let act = |e: ExprId| active[at(e)];

    let mut adj = Adjoints::new(nodes.len());
    if act(f) {
        let one = ctx.one();
        adj.push(at(f), one, false);
    }
    let zero = ctx.zero();
    let mut sym_adj: HashMap<SymbolId, ExprId> = HashMap::default();
    let mut carry_at_first_node: HashMap<usize, Vec<CallSite>> = HashMap::default();
    {
        let mut first: HashMap<CallSite, usize> = HashMap::default();
        for (k, &e) in nodes.iter().enumerate() {
            match *ctx.node(e) {
                Node::Call(o, l) => {
                    first.entry(CallSite::of(ctx, o, l)).or_insert(k);
                }
                Node::Scatter(s, t) => {
                    for r in ctx.scatter_of(s).reads(t) {
                        first.entry(CallSite::read(&r)).or_insert(k);
                    }
                }
                _ => {}
            }
        }
        for (site, k) in first {
            carry_at_first_node.entry(k).or_default().push(site);
        }
    }
    let mut pending: HashMap<CallSite, Vec<CarriedAdjoint>> = HashMap::default();
    for k in (0..nodes.len()).rev() {
        'node: {
            if adj.terms[k].is_empty() {
                break 'node;
            }
            let e = nodes[k];
            let terms = std::mem::take(&mut adj.terms[k]);
            let gated = adj.gated[k];
            let a_bar = ctx.reduce(ReduceOp::Sum, terms);
            if a_bar == zero {
                break 'node;
            }
            let sweep = Sweep {
                act: &act,
                at: &at,
                cone: &cone,
            };
            let a = (a_bar, gated);
            sweep_node(ctx, e, a, &sweep, &mut adj, &mut sym_adj, &mut pending);
        }
        for site in carry_at_first_node.remove(&k).unwrap_or_default() {
            if let Some(calls) = pending.remove(&site) {
                carry(ctx, site, calls, &act, &mut adj, &at);
            }
        }
    }
    wrt.iter()
        .map(|s| sym_adj.get(s).copied().unwrap_or(zero))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CallSite {
    func: FuncId,
    context: u32,
    args: ArgList,
}

impl CallSite {
    fn of<K: Field>(ctx: &Graph<K>, o: OutputId, args: ArgList) -> Self {
        CallSite {
            func: ctx.output(o).0,
            context: ctx.context_of(o),
            args,
        }
    }

    fn read(r: &crate::graph::Read) -> Self {
        CallSite {
            func: r.func,
            context: r.ctx,
            args: r.list,
        }
    }
}

fn carry<K: Field>(
    ctx: &mut Graph<K>,
    site: CallSite,
    mut calls: Vec<CarriedAdjoint>,
    act: &dyn Fn(ExprId) -> bool,
    adj: &mut Adjoints,
    at: &dyn Fn(ExprId) -> usize,
) {
    let CallSite {
        func,
        context,
        args: l,
    } = site;
    calls.sort_by_key(|c| c.out);
    let mut merged: Vec<CarriedAdjoint> = Vec::with_capacity(calls.len());
    for c in calls {
        match merged.last_mut() {
            Some(last) if last.out == c.out => {
                last.adjoint = ctx.add(last.adjoint, c.adjoint);
                last.gated |= c.gated;
            }
            _ => merged.push(c),
        }
    }
    let calls = merged;
    if ctx.func(func).root().is_some() {
        return root_carry(ctx, site, calls, act, adj, at);
    }
    let mut moving: Vec<u32> = Vec::new();
    for c in &calls {
        for &i in ctx.output_support(func, c.out).iter() {
            if act(ctx.site_operand(func, context, l, i)) {
                moving.push(i);
            }
        }
    }
    moving.sort_unstable();
    moving.dedup();
    let symbolic = (calls.iter()).all(|c| {
        !matches!(
            ctx.func(func).outputs()[c.out as usize],
            crate::func::Output::Slot(_)
        )
    });
    // https://github.com/milanofthe/rsdag/issues/242
    let any_adjoint_gated = calls.iter().any(|c| c.gated);
    if symbolic && !any_adjoint_gated && moving.len() >= REVERSE_MIN_TOUCHED {
        let outs: Vec<u32> = calls.iter().map(|c| c.out).collect();
        let g = ctx.vjp_function(func, &outs, &moving);
        let mut args = ctx.site_args(context, l).into_owned();
        args.extend(calls.iter().map(|c| c.adjoint));
        let partials = ctx.calls(g, &(0..moving.len() as u32).collect::<Vec<_>>(), &args);
        for (&i, d) in moving.iter().zip(partials) {
            let arg = ctx.site_operand(func, context, l, i);
            adj.push(at(arg), d, false);
        }
        return;
    }
    for CarriedAdjoint {
        out,
        adjoint: a_bar,
        gated,
    } in calls
    {
        let moving: Vec<(u32, ExprId)> = ctx
            .output_support(func, out)
            .iter()
            .map(|&i| (i, ctx.site_operand(func, context, l, i)))
            .filter(|&(_, a)| act(a))
            .collect();
        let params: Vec<u32> = moving.iter().map(|&(i, _)| i).collect();
        let partial_outputs = ctx.derivative_outputs(func, out, &params);
        for (&(_, arg), k) in moving.iter().zip(partial_outputs) {
            let partial = ctx.call_list_in(func, k, context, l);
            let t = scaled(ctx, (a_bar, gated), partial);
            adj.push(at(arg), t, gated);
        }
    }
}

/// The adjoints of a call of the root function `g` carried to its
/// operands: by the implicit function theorem, `w` solves
/// `(dr/dz)^T w = z_bar`, and the operands receive the adjoints of the
/// residuals `-w` carried through a call of the function at the root, the
/// unknowns held.
fn root_carry<K: Field>(
    ctx: &mut Graph<K>,
    site: CallSite,
    calls: Vec<CarriedAdjoint>,
    act: &dyn Fn(ExprId) -> bool,
    adj: &mut Adjoints,
    at: &dyn Fn(ExprId) -> usize,
) {
    let zero = ctx.zero();
    let n = ctx
        .func(site.func)
        .root()
        .expect("a root function")
        .unknowns
        .len();
    let mut z_bar = vec![zero; n];
    let mut gated = false;
    for c in calls.iter().filter(|c| (c.out as usize) < n) {
        z_bar[c.out as usize] = c.adjoint;
        gated |= c.gated;
    }
    if z_bar.iter().all(|&a| a == zero) {
        return;
    }
    let root = RootAt::new(ctx, (site.func, site.context, site.args));
    let transposed: Vec<ExprId> = (0..n * n)
        .map(|k| root.jacobian[(k % n) * n + k / n])
        .collect();
    let mut w = ctx.solve_dense(transposed, z_bar.clone());
    if gated {
        gate_by(ctx, &z_bar, &mut w);
    }
    let residuals: Vec<CarriedAdjoint> = (root.residuals.iter().zip(w))
        .map(|(&out, wk)| CarriedAdjoint {
            out,
            adjoint: ctx.neg(wk),
            gated,
        })
        .collect();
    let (f, context, args) = root.f;
    let at_root = CallSite {
        func: f,
        context,
        args,
    };
    let held = |e: ExprId| !root.z.contains(&e) && act(e);
    carry(ctx, at_root, residuals, &held, adj, at);
}

/// `values` zero where every adjoint of `bar` is: the adjoints of a
/// solve's right-hand side through a branch that is not taken, whose
/// values need not be finite there (see `scaled`).
fn gate_by<K: Field>(ctx: &mut Graph<K>, bar: &[ExprId], values: &mut [ExprId]) {
    let zero = ctx.zero();
    let squares = bar.iter().map(|&v| ctx.mul(v, v)).collect();
    let norm2 = ctx.reduce(ReduceOp::Sum, squares);
    let branch_not_taken = ctx.cmp(CmpOp::Eq, norm2, zero);
    for v in values.iter_mut() {
        *v = ctx.select(branch_not_taken, zero, *v);
    }
}

struct Adjoints {
    terms: Vec<Vec<ExprId>>,
    gated: Vec<bool>,
}

impl Adjoints {
    fn new(n: usize) -> Self {
        Adjoints {
            terms: vec![Vec::new(); n],
            gated: vec![false; n],
        }
    }

    fn push(&mut self, k: usize, term: ExprId, gated: bool) {
        self.terms[k].push(term);
        self.gated[k] |= gated;
    }
}

struct CarriedAdjoint {
    out: u32,
    adjoint: ExprId,
    gated: bool,
}

fn scaled<K: Field>(ctx: &mut Graph<K>, (a_bar, gated): (ExprId, bool), p: ExprId) -> ExprId {
    let ap = ctx.mul(a_bar, p);
    if !gated {
        return ap;
    }
    let zero = ctx.zero();
    let branch_not_taken = ctx.cmp(CmpOp::Eq, a_bar, zero);
    ctx.select(branch_not_taken, zero, ap)
}

struct Sweep<'s> {
    act: &'s dyn Fn(ExprId) -> bool,
    at: &'s dyn Fn(ExprId) -> usize,
    cone: &'s Cone,
}

fn sweep_node<K: Field>(
    ctx: &mut Graph<K>,
    e: ExprId,
    a: (ExprId, bool),
    sweep: &Sweep<'_>,
    adj: &mut Adjoints,
    sym_adj: &mut HashMap<SymbolId, ExprId>,
    pending: &mut HashMap<CallSite, Vec<CarriedAdjoint>>,
) {
    let (a_bar, gated) = a;
    let (act, at, cone) = (sweep.act, sweep.at, sweep.cone);
    let zero = ctx.zero();
    let push_gated_as_node = |adj: &mut Adjoints, child: ExprId, term: ExprId| {
        adj.push(at(child), term, gated);
    };
    {
        match *ctx.node(e) {
            Node::Const(_) | Node::Cmp(..) => {}
            Node::Symbol(s) => {
                sym_adj.insert(s, a_bar);
            }
            Node::Add(x, y) => {
                for c in [x, y] {
                    if act(c) {
                        push_gated_as_node(adj, c, a_bar);
                    }
                }
            }
            Node::Mul(x, y) => {
                if act(x) {
                    let t = scaled(ctx, a, y);
                    push_gated_as_node(adj, x, t);
                }
                if act(y) {
                    let t = scaled(ctx, a, x);
                    push_gated_as_node(adj, y, t);
                }
            }
            Node::Neg(x) => {
                let t = ctx.neg(a_bar);
                push_gated_as_node(adj, x, t);
            }
            Node::Pow(x, n) => {
                let coeff = ctx.konst_int(n);
                let p = ctx.pow_i(x, n - 1);
                let cp = ctx.mul(coeff, p);
                let t = scaled(ctx, a, cp);
                push_gated_as_node(adj, x, t);
            }
            Node::Unary(op, x) => {
                let factor = unary_factor(ctx, op, x);
                let t = scaled(ctx, a, factor);
                push_gated_as_node(adj, x, t);
            }
            Node::Binary(op, x, y) => {
                let p = binary_partials(ctx, op, x, y, [act(x), act(y)]);
                for (c, p) in [(x, p[0]), (y, p[1])] {
                    if act(c) {
                        let t = scaled(ctx, a, p);
                        push_gated_as_node(adj, c, t);
                    }
                }
            }
            Node::Select(c, t, e2) => {
                if act(t) {
                    let tt = ctx.select(c, a_bar, zero);
                    adj.push(at(t), tt, true);
                }
                if act(e2) {
                    let te = ctx.select(c, zero, a_bar);
                    adj.push(at(e2), te, true);
                }
            }
            Node::Reduce(op, l) => match op {
                ReduceOp::Sum => {
                    for &x in ctx.args(l) {
                        if act(x) {
                            push_gated_as_node(adj, x, a_bar);
                        }
                    }
                }
                ReduceOp::Product => {
                    let args = ctx.args(l).to_vec();
                    let others = cofactors(ctx, &args, |i| act(args[i]));
                    for (&arg, other) in args.iter().zip(others) {
                        if let Some(other) = other {
                            let t = scaled(ctx, a, other);
                            push_gated_as_node(adj, arg, t);
                        }
                    }
                }
                ReduceOp::Min | ReduceOp::Max => {
                    let args = ctx.args(l).to_vec();
                    let masks = extremum_masks(ctx, e, &args);
                    for (&x, mask) in args.iter().zip(masks) {
                        if act(x) {
                            let t = ctx.select(mask, a_bar, zero);
                            adj.push(at(x), t, true);
                        }
                    }
                }
            },
            Node::Dot(l) => {
                let (xs, ys) = ctx.dot_args(l);
                let (xs, ys) = (xs.to_vec(), ys.to_vec());
                for (&x, &y) in xs.iter().zip(ys.iter()) {
                    if act(x) {
                        let t = scaled(ctx, a, y);
                        push_gated_as_node(adj, x, t);
                    }
                    if act(y) {
                        let t = scaled(ctx, a, x);
                        push_gated_as_node(adj, y, t);
                    }
                }
            }
            // https://github.com/milanofthe/rsdag/issues/242
            Node::Solve(l, _) => {
                let (n, a, b) = ctx.solve_args(l);
                let (a, b) = (a.to_vec(), b.to_vec());
                let x = ctx.solve_dense(a.clone(), b.clone());
                debug_assert!(x.windows(2).all(|w| w[1].0 == w[0].0 + 1));
                let mut x_bar = vec![zero; n];
                let mut rhs_gated = gated;
                for (k, &xk) in x.iter().enumerate() {
                    x_bar[k] = if xk == e {
                        a_bar
                    } else {
                        match cone.find(xk) {
                            Some(p) => {
                                let t = std::mem::take(&mut adj.terms[p]);
                                rhs_gated |= adj.gated[p];
                                ctx.reduce(ReduceOp::Sum, t)
                            }
                            None => zero,
                        }
                    };
                }
                let a_transposed: Vec<ExprId> =
                    (0..n * n).map(|k| a[(k % n) * n + k / n]).collect();
                let mut b_bar = ctx.solve_dense(a_transposed, x_bar.clone());
                if rhs_gated {
                    gate_by(ctx, &x_bar, &mut b_bar);
                }
                for r in 0..n {
                    if act(b[r]) {
                        adj.push(at(b[r]), b_bar[r], rhs_gated);
                    }
                    for j in 0..n {
                        if act(a[r * n + j]) {
                            let t = scaled(ctx, (b_bar[r], rhs_gated), x[j]);
                            let nt = ctx.neg(t);
                            adj.push(at(a[r * n + j]), nt, rhs_gated);
                        }
                    }
                }
            }
            Node::Call(o, l) => {
                let out = ctx.output(o).1;
                pending
                    .entry(CallSite::of(ctx, o, l))
                    .or_default()
                    .push(CarriedAdjoint {
                        out,
                        adjoint: a_bar,
                        gated,
                    });
            }
            Node::Scatter(s, t) => {
                for r in ctx.scatter_of(s).reads(t) {
                    let carried = CarriedAdjoint {
                        out: r.out,
                        adjoint: a_bar,
                        gated,
                    };
                    pending.entry(CallSite::read(&r)).or_default().push(carried);
                }
            }
        }
    }
}
