//! The exact value of a program over the ring operations at given inputs,
//! and a bound on the error of its evaluation in `f64`, so that two forms of
//! one expression that round differently are each checked against the same
//! reference rather than against each other.
//!
//! The values are those of `Graph<BigRational>` arithmetic. The bound
//! follows the standard model of floating-point arithmetic, a rounded
//! operation within `u |x| + eta` of its exact result `x` (`u = 2^-53`,
//! `eta = 2^-1075` for an underflow), carried through every node with the
//! error of its operands. A node is bounded for any evaluation that rounds
//! it at most as often as the model counts: an addition or a product once,
//! a sum or a product of `n` terms `n - 1` times in any order, a dot product
//! of `n` pairs `2n - 1` times, a power `b^k` by squaring and a negative
//! power as the reciprocal of the positive one. A fused form rounds at most
//! as often as its parts (`a * b + c`, `a / b^k`), so it is bounded too.
//!
//! A node outside the ring (an elementary function, a call, a solve), a
//! comparison or a selection whose condition the bound does not decide, a
//! divisor that the bound does not keep from zero and a value that may
//! overflow have no reference: [`reference`] returns `None` for every root
//! that reads one.

use std::any::Any;
use std::collections::HashMap;

use rsdag_graph::dot::reachable;
use rsdag_graph::{BigRational, CmpOp, ExprId, Field, Graph, Node, ReduceOp, SymbolId};

type Q = BigRational;

/// The exact value of a root and the bound on the error of its evaluation.
#[derive(Clone, Debug)]
pub struct Reference {
    pub exact: Q,
    pub bound: Q,
}

impl Reference {
    /// Whether `got` lies within the bound of the exact value.
    pub fn admits(&self, got: f64) -> bool {
        Q::from_f64(got).is_some_and(|g| abs(&(g - &self.exact)) <= self.bound)
    }
}

/// The reference of every root of `roots` at the inputs `values` of the
/// symbols `syms`, `None` where the model gives none (see the module docs).
pub fn reference<K: Field>(
    g: &Graph<K>,
    roots: &[ExprId],
    syms: &[SymbolId],
    values: &[f64],
) -> Vec<Option<Reference>> {
    let input: HashMap<SymbolId, f64> = syms.iter().copied().zip(values.iter().copied()).collect();
    let mut nodes: Vec<ExprId> = reachable(g, roots).into_iter().collect();
    nodes.sort_unstable_by_key(|e| e.0);
    let mut at: HashMap<ExprId, Option<Reference>> = HashMap::new();
    for e in nodes {
        let r = node(g, e, &input, &at);
        at.insert(e, r);
    }
    roots.iter().map(|r| at[r].clone()).collect()
}

fn q(n: i64) -> Q {
    Q::from_i64(n)
}

fn abs(x: &Q) -> Q {
    if *x < Q::zero() {
        x.neg()
    } else {
        x.clone()
    }
}

/// The unit roundoff `2^-53`.
fn unit() -> Q {
    Q::from_ratio(1, 1 << 53)
}

/// Half the smallest subnormal, the error of a product that underflows.
fn eta() -> Q {
    Q::from_f64(f64::from_bits(1)).expect("a finite value") * Q::from_ratio(1, 2)
}

/// `gamma_n = n u / (1 - n u)`, the relative error of `n` roundings.
fn gamma(n: usize) -> Q {
    let nu = q(n as i64) * unit();
    nu.clone() / (Q::one() - nu)
}

/// `|v| + e`, the largest magnitude of a value within the bound.
fn magnitude(r: &Reference) -> Q {
    abs(&r.exact) + &r.bound
}

/// The reference, or `None` where a value within the bound may overflow.
fn finite(exact: Q, bound: Q) -> Option<Reference> {
    let max = Q::from_f64(f64::MAX).expect("a finite value");
    let r = Reference { exact, bound };
    (magnitude(&r) < max).then_some(r)
}

/// A product of the operands' magnitudes, at least one each: what an
/// underflow of a partial product can be multiplied by afterwards.
fn spread<'a>(ops: impl IntoIterator<Item = &'a Reference>) -> Q {
    ops.into_iter().fold(Q::one(), |p, r| {
        let m = magnitude(r);
        if m > Q::one() {
            p * m
        } else {
            p
        }
    })
}

/// The exact product and the bound of `n` operands multiplied with `n - 1`
/// roundings in any order.
fn product(ops: &[&Reference]) -> Option<Reference> {
    let exact = ops.iter().fold(Q::one(), |p, r| p * &r.exact);
    let reach = ops.iter().fold(Q::one(), |p, r| p * magnitude(r));
    let propagated = reach.clone() - abs(&exact);
    let roundings = ops.len().saturating_sub(1);
    let underflows = q(2 * roundings as i64) * eta() * spread(ops.iter().copied());
    finite(exact, propagated + gamma(roundings) * reach + underflows)
}

/// `b^k`, `k > 0`, by squaring: `floor(log2 k)` squarings and one product
/// per further set bit.
fn power(b: &Reference, k: u64) -> Option<Reference> {
    let exact = b.exact.powi(k as i64)?;
    let reach = magnitude(b).powi(k as i64)?;
    let propagated = reach.clone() - abs(&exact);
    let roundings = (k.ilog2() + k.count_ones() - 1) as usize;
    let lifted = if magnitude(b) > Q::one() {
        reach.clone()
    } else {
        Q::one()
    };
    let underflows = q(2 * roundings as i64) * eta() * lifted;
    finite(exact, propagated + gamma(roundings) * reach + underflows)
}

/// `1 / d`, rounded once, where the bound keeps `d` from zero.
fn reciprocal(d: &Reference) -> Option<Reference> {
    let m = abs(&d.exact);
    if d.bound >= m {
        return None;
    }
    let exact = Q::one() / d.exact.clone();
    let propagated = d.bound.clone() / (m.clone() * (m - &d.bound));
    let rounding = unit() * (abs(&exact) + &propagated) + eta();
    finite(exact, propagated + rounding)
}

/// Whether `a op b` holds for every pair within the bounds, `None` where
/// the bounds admit both answers.
fn decide(op: CmpOp, a: &Reference, b: &Reference) -> Option<bool> {
    let gap = a.exact.clone() - &b.exact;
    let slack = a.bound.clone() + &b.bound;
    let zero = Q::zero();
    let sign = if gap > slack {
        std::cmp::Ordering::Greater
    } else if -gap.clone() > slack {
        std::cmp::Ordering::Less
    } else if gap == zero && slack == zero {
        std::cmp::Ordering::Equal
    } else {
        return None;
    };
    use std::cmp::Ordering::*;
    Some(match op {
        CmpOp::Gt => sign == Greater,
        CmpOp::Ge => sign != Less,
        CmpOp::Lt => sign == Less,
        CmpOp::Le => sign != Greater,
        CmpOp::Eq => sign == Equal,
        CmpOp::Ne => sign != Equal,
    })
}

fn node<K: Field>(
    g: &Graph<K>,
    e: ExprId,
    input: &HashMap<SymbolId, f64>,
    at: &HashMap<ExprId, Option<Reference>>,
) -> Option<Reference> {
    let of = |x: ExprId| at[&x].as_ref();
    let exactly = |v: Q| Reference {
        exact: v,
        bound: Q::zero(),
    };
    match *g.node(e) {
        Node::Const(c) => {
            let k = g.const_val(c);
            let held = Q::from_f64(k.to_f64())?;
            let exact = match (k as &dyn Any).downcast_ref::<Q>() {
                Some(v) => v.clone(),
                None => held.clone(),
            };
            let bound = abs(&(held - &exact));
            finite(exact, bound)
        }
        Node::Symbol(s) => Some(exactly(Q::from_f64(*input.get(&s)?)?)),
        Node::Neg(a) => {
            let a = of(a)?;
            Some(Reference {
                exact: a.exact.neg(),
                bound: a.bound.clone(),
            })
        }
        Node::Add(a, b) => {
            let (a, b) = (of(a)?, of(b)?);
            sum(&[a, b])
        }
        Node::Mul(a, b) => product(&[of(a)?, of(b)?]),
        Node::Pow(a, k) => {
            let a = of(a)?;
            match k {
                0 => Some(exactly(Q::one())),
                k if k > 0 => power(a, k as u64),
                k => reciprocal(&power(a, k.unsigned_abs())?),
            }
        }
        Node::Reduce(op, l) => {
            let ops: Vec<&Reference> = g.args(l).iter().map(|&x| of(x)).collect::<Option<_>>()?;
            match op {
                ReduceOp::Sum => sum(&ops),
                ReduceOp::Product => product(&ops),
                ReduceOp::Min | ReduceOp::Max => {
                    let pick = |a: &Q, b: &Q| match op {
                        ReduceOp::Min => a < b,
                        _ => a > b,
                    };
                    let exact = (ops.iter().map(|r| &r.exact))
                        .fold(None::<&Q>, |m, v| match m {
                            Some(m) if !pick(v, m) => Some(m),
                            _ => Some(v),
                        })?
                        .clone();
                    let bound = (ops.iter().map(|r| &r.bound)).fold(Q::zero(), |m, b| {
                        if *b > m {
                            b.clone()
                        } else {
                            m
                        }
                    });
                    finite(exact, bound)
                }
            }
        }
        Node::Dot(l) => {
            let (xs, ys) = g.dot_args(l);
            let pairs: Vec<Reference> = (xs.iter().zip(ys))
                .map(|(&x, &y)| product(&[of(x)?, of(y)?]))
                .collect::<Option<_>>()?;
            sum(&pairs.iter().collect::<Vec<_>>())
        }
        Node::Cmp(op, a, b) => {
            let holds = decide(op, of(a)?, of(b)?)?;
            Some(exactly(q(i64::from(holds))))
        }
        Node::Select(c, t, f) => {
            let zero = exactly(Q::zero());
            match decide(CmpOp::Ne, of(c)?, &zero)? {
                true => of(t).cloned(),
                false => of(f).cloned(),
            }
        }
        Node::Unary(..) | Node::Binary(..) | Node::Solve(..) | Node::Call(..) => None,
        Node::Scatter(..) => None,
    }
}

/// The exact sum and the bound of `n` terms added with `n - 1` roundings in
/// any order. A sum does not underflow: a sum of doubles that lands below
/// the normal range is exact.
fn sum(ops: &[&Reference]) -> Option<Reference> {
    let exact = ops.iter().fold(Q::zero(), |s, r| s + &r.exact);
    let propagated = ops.iter().fold(Q::zero(), |s, r| s + &r.bound);
    let reach = ops.iter().fold(Q::zero(), |s, r| s + magnitude(r));
    let roundings = ops.len().saturating_sub(1);
    finite(exact, propagated + gamma(roundings) * reach)
}
