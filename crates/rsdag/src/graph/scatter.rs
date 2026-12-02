//! Scatters: the outputs of many call sites summed into the entries of a
//! vector.
//!
//! A call site is a function, its binding and one argument list: an
//! instance. A [`Node::Call`] reads one output of one site. A scatter reads
//! outputs of many sites at once: a map places each of them at an entry,
//! and an entry is the sum of what is placed there. The rows of a system
//! assembled from the instances of a few functions are the entries of one
//! scatter, and so are the entries of its Jacobian; an output of an instance
//! is then a position in a map and never a node.
//!
//! An entry is defined by its expansion ([`Graph::expansion`]): the sum of
//! the `Call` nodes of its terms, folded from the left in the order of the
//! terms. Every pass gives for an entry what it gives for the expansion.

use std::hash::{Hash, Hasher};

use super::*;
use crate::node::ScatterId;

/// The entry of a [`Placement`] that places an output nowhere.
pub const NO_ENTRY: u32 = u32::MAX;

/// Outputs of the instances of one function, placed among the entries of a
/// scatter (see [`Graph::scatter`]).
#[derive(Clone, Copy, Debug)]
pub struct Placement<'a> {
    /// The function the instances call, with its binding.
    pub bound: Bound,
    /// The outputs placed, as indices of the function's outputs.
    pub outs: &'a [u32],
    /// The arguments, one row per instance, each as long as the parameters
    /// the binding leaves.
    pub args: &'a [ExprId],
    /// Per instance and output of `outs`, instance-major: the entry the
    /// output is added to, or [`NO_ENTRY`].
    pub at: &'a [u32],
}

pub(crate) struct Part {
    pub(crate) func: FuncId,
    pub(crate) ctx: u32,
    pub(crate) sites: Arc<[ArgList]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Term {
    pub(crate) site: u32,
    col: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Read {
    pub(crate) part: u32,
    pub(crate) site: u32,
    pub(crate) func: FuncId,
    pub(crate) ctx: u32,
    pub(crate) list: ArgList,
    pub(crate) out: u32,
}

pub(crate) struct Scatter {
    pub(crate) first: ExprId,
    pub(crate) parts: Box<[Part]>,
    cols: Box<[(u32, u32)]>,
    starts: Box<[u32]>,
    terms: Box<[Term]>,
}

impl Scatter {
    pub(crate) fn n(&self) -> usize {
        self.starts.len() - 1
    }

    pub(crate) fn n_terms(&self) -> usize {
        self.terms.len()
    }

    pub(crate) fn entry(&self, t: u32) -> ExprId {
        ExprId(self.first.0 + t)
    }

    pub(crate) fn reads(&self, t: u32) -> impl Iterator<Item = Read> + '_ {
        let (a, b) = (self.starts[t as usize], self.starts[t as usize + 1]);
        self.terms[a as usize..b as usize]
            .iter()
            .map(|term| self.read(*term))
    }

    fn read(&self, term: Term) -> Read {
        let (part, out) = self.cols[term.col as usize];
        let p = &self.parts[part as usize];
        Read {
            part,
            site: term.site,
            func: p.func,
            ctx: p.ctx,
            list: p.sites[term.site as usize],
            out,
        }
    }

    pub(crate) fn outputs_read(&self) -> impl Iterator<Item = (FuncId, u32)> + '_ {
        (self.cols.iter()).map(|&(part, out)| (self.parts[part as usize].func, out))
    }

    fn same(&self, parts: &[Part], cols: &[(u32, u32)], starts: &[u32], terms: &[Term]) -> bool {
        *self.cols == *cols
            && *self.starts == *starts
            && *self.terms == *terms
            && self.parts.len() == parts.len()
            && (self.parts.iter().zip(parts))
                .all(|(a, b)| a.func == b.func && a.ctx == b.ctx && *a.sites == *b.sites)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Placed {
    pub(crate) entry: u32,
    pub(crate) part: u32,
    pub(crate) site: u32,
    pub(crate) out: u32,
}

impl<K: Field> Graph<K> {
    /// A vector of `n` entries, each the sum of the outputs the placements
    /// put there: entry `t` adds, in the order of the placements, their
    /// instances and the function's outputs, every output placed at `t`,
    /// from the left. An entry nothing is placed at is the constant zero.
    ///
    /// The instances are call sites as the calls of [`calls`](Self::calls)
    /// are, and a `Call` node over the same function, binding and arguments
    /// reads the same instance. Only an entry is a node; see the module
    /// docs.
    pub fn scatter(&mut self, n: usize, placements: &[Placement<'_>]) -> Vec<ExprId> {
        let mut parts: Vec<Part> = Vec::with_capacity(placements.len());
        let mut placed: Vec<Placed> = Vec::new();
        for p in placements {
            let (f, ctx) = (p.bound.func, p.bound.ctx);
            let (arity, k) = (self.bound_arity(p.bound), p.outs.len());
            if k == 0 {
                continue;
            }
            let n_sites = p.at.len() / k;
            assert_eq!(p.at.len(), n_sites * k, "one entry per instance and output");
            assert_eq!(
                p.args.len(),
                n_sites * arity,
                "one row of arguments per instance"
            );
            let carried: Vec<bool> = (p.outs.iter())
                .map(|&o| !matches!(self.funcs[f.0 as usize].outputs()[o as usize], Output::Zero))
                .collect();
            let part = parts.len() as u32;
            let mut sites: Vec<ArgList> = Vec::with_capacity(n_sites);
            for i in 0..n_sites {
                let at = &p.at[i * k..(i + 1) * k];
                let reads = |j: usize| carried[j] && at[j] != NO_ENTRY;
                if !(0..k).any(reads) {
                    continue;
                }
                let site = sites.len() as u32;
                sites.push(self.site(ctx, &p.args[i * arity..(i + 1) * arity]));
                placed.extend((0..k).filter(|&j| reads(j)).map(|j| {
                    debug_assert!((at[j] as usize) < n, "an entry of the scatter");
                    Placed {
                        entry: at[j],
                        part,
                        site,
                        out: p.outs[j],
                    }
                }));
            }
            parts.push(Part {
                func: f,
                ctx,
                sites: sites.into(),
            });
        }
        let dense = self.scatter_placed(parts, placed);
        let mut out = vec![self.zero; n];
        for (t, e) in dense {
            out[t as usize] = e;
        }
        out
    }

    pub(crate) fn site(&mut self, ctx: u32, args: &[ExprId]) -> ArgList {
        let l = self.intern_args(args);
        self.note_list_shape(ctx, l);
        l
    }

    pub(crate) fn note_list_shape(&mut self, ctx: u32, l: ArgList) {
        if ctx != NO_CONTEXT && !self.list_shape.contains_key(&(ctx, l)) {
            let c = &self.contexts[ctx as usize];
            let (args, bound) = (self.args(l), self.args(c.exprs));
            let shape_in_param_order = (0..c.slot.len()).fold(0, |h, p| {
                crate::node::shape::mix(h, self.shape[c.pick(p, args, bound).0 as usize])
            });
            self.list_shape.insert((ctx, l), shape_in_param_order);
        }
    }

    pub(crate) fn scatter_placed(
        &mut self,
        mut parts: Vec<Part>,
        mut placed: Vec<Placed>,
    ) -> Vec<(u32, ExprId)> {
        if placed.is_empty() {
            return Vec::new();
        }
        placed.sort_unstable();
        let mut site_read: Vec<Vec<u32>> = (parts.iter())
            .map(|p| vec![NO_ENTRY; p.sites.len()])
            .collect();
        for p in &placed {
            site_read[p.part as usize][p.site as usize] = 0;
        }
        let mut part_read: Vec<u32> = Vec::with_capacity(parts.len());
        let mut n_parts = 0;
        for (part, read) in parts.iter_mut().zip(site_read.iter_mut()) {
            let mut kept: Vec<ArgList> = Vec::new();
            for (i, r) in read.iter_mut().enumerate() {
                if *r != NO_ENTRY {
                    *r = kept.len() as u32;
                    kept.push(part.sites[i]);
                }
            }
            part_read.push(n_parts);
            n_parts += u32::from(!kept.is_empty());
            if kept.len() != part.sites.len() {
                part.sites = kept.into();
            }
        }
        parts.retain(|p| !p.sites.is_empty());
        for p in placed.iter_mut() {
            p.site = site_read[p.part as usize][p.site as usize];
            p.part = part_read[p.part as usize];
        }
        let mut cols: Vec<(u32, u32)> = placed.iter().map(|p| (p.part, p.out)).collect();
        cols.sort_unstable();
        cols.dedup();
        let col_of: HashMap<(u32, u32), u32> = (cols.iter().enumerate())
            .map(|(c, &key)| (key, c as u32))
            .collect();
        let mut entries: Vec<u32> = Vec::new();
        let mut starts: Vec<u32> = Vec::new();
        let mut terms: Vec<Term> = Vec::with_capacity(placed.len());
        for p in &placed {
            if entries.last() != Some(&p.entry) {
                entries.push(p.entry);
                starts.push(terms.len() as u32);
            }
            terms.push(Term {
                site: p.site,
                col: col_of[&(p.part, p.out)],
            });
        }
        starts.push(terms.len() as u32);
        let key = {
            let mut h = rustc_hash::FxHasher::default();
            for p in &parts {
                (p.func, p.ctx, &*p.sites).hash(&mut h);
            }
            (&cols, &starts, &terms).hash(&mut h);
            h.finish()
        };
        let known = (self.scatter_dedup.get(&key).into_iter().flatten())
            .find(|&&s| self.scatters[s.0 as usize].same(&parts, &cols, &starts, &terms));
        let s = match known {
            Some(&s) => s,
            None => {
                let s = ScatterId(self.scatters.len() as u32);
                let scatter = Scatter {
                    first: ExprId(self.nodes.len() as u32),
                    parts: parts.into(),
                    cols: cols.into(),
                    starts: starts.into(),
                    terms: terms.into(),
                };
                for t in 0..scatter.n() as u32 {
                    let shape = self.entry_shape(&scatter, t);
                    self.nodes.push(Node::Scatter(s, t));
                    self.shape.push(shape);
                }
                self.scatters.push(Arc::new(scatter));
                self.scatter_dedup.entry(key).or_default().push(s);
                s
            }
        };
        let first = self.scatters[s.0 as usize].first.0;
        (entries.into_iter().enumerate())
            .map(|(t, entry)| (entry, ExprId(first + t as u32)))
            .collect()
    }

    fn entry_shape(&self, s: &Scatter, t: u32) -> u64 {
        use crate::node::shape::{mix, of_hash, Tag};
        s.reads(t).fold(Tag::Scatter as u64, |h, r| {
            let callee = of_hash(self.func(r.func).name());
            mix(
                mix(h, mix(callee, r.out as u64)),
                self.list_shape[&(r.ctx, r.list)],
            )
        })
    }

    pub(crate) fn scatter_of(&self, s: ScatterId) -> &Arc<Scatter> {
        &self.scatters[s.0 as usize]
    }

    pub(crate) fn site_args(&self, ctx: u32, l: ArgList) -> std::borrow::Cow<'_, [ExprId]> {
        let bound = match ctx {
            NO_CONTEXT => &[][..],
            c => self.args(self.contexts[c as usize].exprs),
        };
        self.in_param_order(ctx, self.args(l), bound)
    }

    /// What `e` stands for where it is an entry of a scatter: the sum of the
    /// calls of its terms, folded from the left in their order. Any other
    /// node is itself.
    pub fn expansion(&mut self, e: ExprId) -> ExprId {
        let Node::Scatter(s, t) = *self.node(e) else {
            return e;
        };
        let scatter = self.scatter_of(s).clone();
        let mut sum: Option<ExprId> = None;
        for r in scatter.reads(t) {
            let call = self.call_list_in(r.func, r.out, r.ctx, r.list);
            sum = Some(match sum {
                Some(acc) => self.add(acc, call),
                None => call,
            });
        }
        sum.unwrap_or(self.zero)
    }

    /// `roots` with every entry of a scatter they reach replaced by its
    /// [`expansion`](Self::expansion): the same values over `Call` nodes
    /// alone.
    pub fn expand(&mut self, roots: &[ExprId]) -> Vec<ExprId> {
        let mut rule = Expand { g: self };
        crate::transform::rewrite_sites(&mut rule, roots)
    }
}

struct Expand<'a, K: Field> {
    g: &'a mut Graph<K>,
}

impl<K: Field> crate::transform::Rule<K> for Expand<'_, K> {
    type V = ExprId;
    fn source(&self) -> &Graph<K> {
        self.g
    }
    fn node(&mut self, _: ExprId, node: Node, ops: &[ExprId]) -> ExprId {
        self.g.build(node, ops)
    }
    fn calls(
        &mut self,
        call: &crate::transform::Call<ExprId>,
        outs: &[(ExprId, u32)],
        vals: &mut Vec<ExprId>,
    ) {
        let ctx = self.g.context_over(call.ctx, call.f, call.bound);
        self.g.calls_over(call.f, ctx, call, outs, vals)
    }
}

impl<K: Field> crate::transform::Resite<K> for Expand<'_, K> {
    const IN_PLACE: bool = true;
    fn target(&mut self) -> &mut Graph<K> {
        self.g
    }
    fn resite(&mut self, _: &crate::transform::Call<ExprId>) -> crate::transform::Resited {
        crate::transform::Resited::Values
    }
}
