//! Structural rewrites of the DAG: the bottom-up rewrite every transform is
//! written in, and substituting expressions for symbols.

use std::borrow::Cow;

use crate::field::Field;
use rustc_hash::FxHashMap as HashMap;

use std::sync::Arc;

use crate::func::FuncId;
use crate::graph::{Graph, Part, Placed, Read, Scatter, NO_CONTEXT};
use crate::node::{ArgList, ExprId, Node, ScatterId, SymbolId};
use crate::scratch::Pooled;

pub(crate) trait Rule<K: Field> {
    /// What a node becomes: a node of a graph, a drawn node.
    type V: Copy + 'static;
    /// The graph rewritten.
    fn source(&self) -> &Graph<K>;
    /// Node `e`, no call, over its operands rewritten, in
    /// [`Graph::operands`] order.
    fn node(&mut self, e: ExprId, node: Node, ops: &[Self::V]) -> Self::V;
    /// The calls `outs` (node, output index) of one instance, in cone
    /// order, over the instance's operands rewritten: one value per call
    /// pushed to `vals`.
    fn calls(&mut self, call: &Call<Self::V>, outs: &[(ExprId, u32)], vals: &mut Vec<Self::V>);
}

pub(crate) trait ScatterRule<K: Field>: Rule<K> {
    fn scatter(
        &mut self,
        sites: &Sites<Self::V>,
        entries: &[(ExprId, u32)],
        vals: &mut Vec<Self::V>,
    );
}

pub(crate) enum Resited {
    Values,
    Site(FuncId, u32),
    SiteOver(FuncId, u32, ArgList),
}

pub(crate) trait Resite<K: Field> {
    const IN_PLACE: bool;
    fn target(&mut self) -> &mut Graph<K>;
    fn resite(&mut self, call: &Call<ExprId>) -> Resited;
}

pub(crate) struct Sites<V> {
    pub scatter: Arc<Scatter>,
    values: Vec<V>,
    args_of_site: HashMap<(u32, u32), (u32, u32)>,
    bound_of_part: Vec<(u32, u32)>,
}

impl<V: Copy> Sites<V> {
    pub(crate) fn call(&self, r: &Read) -> Call<'_, V> {
        let slice = |(start, len): (u32, u32)| &self.values[start as usize..(start + len) as usize];
        Call {
            f: r.func,
            ctx: r.ctx,
            args: slice(self.args_of_site[&(r.part, r.site)]),
            bound: slice(self.bound_of_part[r.part as usize]),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Unit {
    Site(FuncId, u32, ArgList),
    Scatter(ScatterId),
}

pub(crate) struct Call<'a, V> {
    pub f: FuncId,
    pub ctx: u32,
    pub args: &'a [V],
    pub bound: &'a [V],
}

impl<V: Copy> Call<'_, V> {
    pub(crate) fn params<K: Field>(&self, g: &Graph<K>) -> Cow<'_, [V]> {
        g.in_param_order(self.ctx, self.args, self.bound)
    }
}

pub(crate) fn rewrite<K: Field, R: ScatterRule<K>>(r: &mut R, roots: &[ExprId]) -> Vec<R::V> {
    type V<K, R> = <R as Rule<K>>::V;
    let cone = r.source().cone(roots, false);
    let reads_a_scatter =
        (cone.nodes.iter()).any(|&e| matches!(r.source().node(e), Node::Scatter(..)));
    let cone = match reads_a_scatter {
        true => cone.in_arena_order(),
        false => cone,
    };
    let mut scratch: Pooled<Scratch<R::V>> = Pooled::take_uncleared();
    let Scratch {
        index,
        place,
        start,
        found,
        outs,
        next,
        at_done,
        done,
        vals,
        contexts,
        ops,
        args,
    } = &mut *scratch;
    index.clear();
    contexts.clear();
    place.clear();
    start.clear();
    found.clear();
    outs.clear();
    done.clear();
    vals.clear();
    let g = r.source();
    for &e in cone.nodes.iter() {
        let member = match *g.node(e) {
            Node::Call(o, l) => {
                let (f, k) = g.output(o);
                Some((Unit::Site(f, g.context_of(o), l), k))
            }
            Node::Scatter(s, t) => Some((Unit::Scatter(s), t)),
            _ => None,
        };
        place.push(match member {
            Some((unit, k)) => {
                let fresh = index.len() as u32;
                let s = *index.entry(unit).or_insert(fresh);
                if s == fresh {
                    start.push(0);
                }
                start[s as usize] += 1;
                found.push((s, (e, k)));
                (s, start[s as usize] - 1)
            }
            None => (u32::MAX, 0),
        });
    }
    let mut sum = 0;
    for n in start.iter_mut() {
        (*n, sum) = (sum, sum + *n);
    }
    start.push(sum);
    outs.resize(sum as usize, (ExprId(0), 0));
    next.clone_from(start);
    for &(s, call) in found.iter() {
        outs[next[s as usize] as usize] = call;
        next[s as usize] += 1;
    }
    at_done.clear();
    at_done.resize(index.len(), u32::MAX);
    for (&e, &(s, k)) in cone.nodes.iter().zip(place.iter()) {
        let g = r.source();
        let node = *g.node(e);
        let v = match node {
            Node::Call(o, l) => {
                let s = s as usize;
                if at_done[s] == u32::MAX {
                    let (f, c) = (g.output(o).0, g.context_of(o));
                    let at = |a: &ExprId| vals[cone.pos(*a)];
                    args.clear();
                    args.extend(g.args(l).iter().map(at));
                    let bound = match c {
                        NO_CONTEXT => &[][..],
                        c => contexts
                            .entry(c)
                            .or_insert_with(|| g.args(g.context_list(c)).iter().map(at).collect()),
                    };
                    let call = Call {
                        f,
                        ctx: c,
                        args,
                        bound,
                    };
                    at_done[s] = done.len() as u32;
                    let calls = &outs[start[s] as usize..start[s + 1] as usize];
                    r.calls(&call, calls, done);
                    debug_assert_eq!(done.len() as u32 - at_done[s], calls.len() as u32);
                }
                done[(at_done[s] + k) as usize]
            }
            Node::Scatter(id, _) => {
                let s = s as usize;
                if at_done[s] == u32::MAX {
                    let entries = &outs[start[s] as usize..start[s + 1] as usize];
                    let scatter = g.scatter_of(id).clone();
                    let mut sites = Sites {
                        values: Vec::new(),
                        args_of_site: HashMap::default(),
                        bound_of_part: vec![(0, 0); scatter.parts.len()],
                        scatter,
                    };
                    let gather = |values: &mut Vec<V<K, R>>, l: ArgList| {
                        let at = values.len() as u32;
                        values.extend(g.args(l).iter().map(|a| vals[cone.pos(*a)]));
                        (at, l.len)
                    };
                    for &(_, t) in entries {
                        for r in sites.scatter.reads(t) {
                            if !sites.args_of_site.contains_key(&(r.part, r.site)) {
                                let args = gather(&mut sites.values, r.list);
                                sites.args_of_site.insert((r.part, r.site), args);
                            }
                            let bound = &mut sites.bound_of_part[r.part as usize];
                            if r.ctx != NO_CONTEXT && bound.1 == 0 {
                                *bound = gather(&mut sites.values, g.context_list(r.ctx));
                            }
                        }
                    }
                    at_done[s] = done.len() as u32;
                    r.scatter(&sites, entries, done);
                    debug_assert_eq!(done.len() as u32 - at_done[s], entries.len() as u32);
                }
                done[(at_done[s] + k) as usize]
            }
            _ => {
                ops.clear();
                ops.extend(g.operands(e).iter().map(|&a| vals[cone.pos(a)]));
                r.node(e, node, ops)
            }
        };
        vals.push(v);
    }
    roots.iter().map(|&e| vals[cone.pos(e)]).collect()
}

struct Scratch<V> {
    index: HashMap<Unit, u32>,
    place: Vec<(u32, u32)>,
    start: Vec<u32>,
    found: Vec<(u32, (ExprId, u32))>,
    outs: Vec<(ExprId, u32)>,
    next: Vec<u32>,
    at_done: Vec<u32>,
    done: Vec<V>,
    vals: Vec<V>,
    contexts: HashMap<u32, Vec<V>>,
    ops: Vec<V>,
    args: Vec<V>,
}

impl<V> Default for Scratch<V> {
    fn default() -> Self {
        Scratch {
            index: HashMap::default(),
            place: Vec::new(),
            start: Vec::new(),
            found: Vec::new(),
            outs: Vec::new(),
            next: Vec::new(),
            at_done: Vec::new(),
            done: Vec::new(),
            vals: Vec::new(),
            contexts: HashMap::default(),
            ops: Vec::new(),
            args: Vec::new(),
        }
    }
}

#[derive(Default)]
pub(crate) struct Contexts(HashMap<(u32, FuncId), u32>);

impl Contexts {
    pub(crate) fn of<K: Field>(&mut self, g: &mut Graph<K>, call: &Call<ExprId>, f: FuncId) -> u32 {
        match call.ctx {
            NO_CONTEXT => NO_CONTEXT,
            c => *(self.0.entry((c, f))).or_insert_with(|| g.context_over(c, f, call.bound)),
        }
    }
}

struct Substitute<'a, K: Field> {
    g: &'a mut Graph<K>,
    map: &'a HashMap<SymbolId, ExprId>,
    copies: HashMap<FuncId, Option<FuncId>>,
    contexts: Contexts,
    specialized: Option<HashMap<(FuncId, u32), u32>>,
}

impl<K: Field> Rule<K> for Substitute<'_, K> {
    type V = ExprId;
    fn source(&self) -> &Graph<K> {
        self.g
    }
    fn node(&mut self, e: ExprId, node: Node, ops: &[ExprId]) -> ExprId {
        match node {
            Node::Symbol(s) => self.map.get(&s).copied().unwrap_or(e),
            _ => self.g.build(node, ops),
        }
    }
    fn calls(&mut self, call: &Call<ExprId>, outs: &[(ExprId, u32)], vals: &mut Vec<ExprId>) {
        match self.site(call) {
            (f, ctx, Some(rest)) => {
                for &(_, k) in outs {
                    vals.push(self.g.call_list_in(f, k, ctx, rest));
                }
            }
            (f, ctx, None) => self.g.calls_over(f, ctx, call, outs, vals),
        }
    }
}

impl<K: Field> Substitute<'_, K> {
    fn site(&mut self, call: &Call<ExprId>) -> (FuncId, u32, Option<ArgList>) {
        let (g, map) = (&mut *self.g, self.map);
        let f = *self
            .copies
            .entry(call.f)
            .or_insert_with(|| g.rebound(call.f, map));
        let f = f.unwrap_or(call.f);
        let ctx = self.contexts.of(g, call, f);
        if let Some(kept_contexts) = &mut self.specialized {
            let full = call.params(g);
            if let Some((copy, ctx, rest)) = g.specialize_instance(f, ctx, &full, kept_contexts) {
                return (copy, ctx, Some(rest));
            }
        }
        (f, ctx, None)
    }
}

impl<K: Field> Resite<K> for Substitute<'_, K> {
    const IN_PLACE: bool = true;
    fn target(&mut self) -> &mut Graph<K> {
        self.g
    }
    fn resite(&mut self, call: &Call<ExprId>) -> Resited {
        match self.site(call) {
            (f, ctx, Some(rest)) => {
                self.g.note_list_shape(ctx, rest);
                Resited::SiteOver(f, ctx, rest)
            }
            (f, ctx, None) => Resited::Site(f, ctx),
        }
    }
}

pub(crate) fn rewrite_sites<K: Field, R: Rule<K, V = ExprId> + Resite<K>>(
    r: &mut R,
    roots: &[ExprId],
) -> Vec<ExprId> {
    rewrite(&mut BySite(r), roots)
}

struct BySite<'r, R>(&'r mut R);

impl<K: Field, R: Rule<K, V = ExprId> + Resite<K>> Rule<K> for BySite<'_, R> {
    type V = ExprId;
    fn source(&self) -> &Graph<K> {
        self.0.source()
    }
    fn node(&mut self, e: ExprId, node: Node, ops: &[ExprId]) -> ExprId {
        self.0.node(e, node, ops)
    }
    fn calls(&mut self, call: &Call<ExprId>, outs: &[(ExprId, u32)], vals: &mut Vec<ExprId>) {
        self.0.calls(call, outs, vals)
    }
}

impl<K: Field, R: Rule<K, V = ExprId> + Resite<K>> ScatterRule<K> for BySite<'_, R> {
    fn scatter(
        &mut self,
        sites: &Sites<ExprId>,
        entries: &[(ExprId, u32)],
        vals: &mut Vec<ExprId>,
    ) {
        let mut read_sites: Vec<Read> = (entries.iter())
            .flat_map(|&(_, t)| sites.scatter.reads(t))
            .collect();
        read_sites.sort_unstable_by_key(|r| (r.part, r.site));
        read_sites.dedup_by_key(|r| (r.part, r.site));
        let mut part_of: HashMap<(u32, FuncId, u32), u32> = HashMap::default();
        let mut lists: Vec<Vec<ArgList>> = Vec::new();
        let mut keys: Vec<(FuncId, u32)> = Vec::new();
        let mut site_of: HashMap<(u32, u32), Option<(u32, u32)>> = HashMap::default();
        let mut unchanged = R::IN_PLACE;
        for read in &read_sites {
            let call = sites.call(read);
            let at = match self.0.resite(&call) {
                Resited::Values => None,
                Resited::Site(f, ctx) => Some((f, ctx, self.0.target().site(ctx, call.args))),
                Resited::SiteOver(f, ctx, l) => Some((f, ctx, l)),
            };
            let at = at.map(|(f, ctx, l)| {
                unchanged &= (f, ctx, l) == (read.func, read.ctx, read.list);
                let part = *part_of.entry((read.part, f, ctx)).or_insert_with(|| {
                    lists.push(Vec::new());
                    keys.push((f, ctx));
                    lists.len() as u32 - 1
                });
                lists[part as usize].push(l);
                (part, lists[part as usize].len() as u32 - 1)
            });
            unchanged &= at.is_some();
            site_of.insert((read.part, read.site), at);
        }
        if unchanged {
            return vals.extend(entries.iter().map(|&(e, _)| e));
        }
        let mut placed: Vec<Placed> = Vec::new();
        for (entry, &(_, t)) in entries.iter().enumerate() {
            for read in sites.scatter.reads(t) {
                let Some((part, site)) = site_of[&(read.part, read.site)] else {
                    continue;
                };
                let (f, _) = keys[part as usize];
                let zero = matches!(
                    self.0.target().func(f).outputs()[read.out as usize],
                    crate::func::Output::Zero
                );
                if !zero {
                    placed.push(Placed {
                        entry: entry as u32,
                        part,
                        site,
                        out: read.out,
                    });
                }
            }
        }
        let parts: Vec<Part> = (keys.into_iter().zip(lists))
            .map(|((func, ctx), sites)| Part {
                func,
                ctx,
                sites: sites.into(),
            })
            .collect();
        let mut sums: Vec<Option<ExprId>> = vec![None; entries.len()];
        for (entry, e) in self.0.target().scatter_placed(parts, placed) {
            sums[entry as usize] = Some(e);
        }
        let mut one = Vec::with_capacity(1);
        for (&(e, t), mut sum) in entries.iter().zip(sums) {
            for read in sites.scatter.reads(t) {
                if site_of[&(read.part, read.site)].is_some() {
                    continue;
                }
                one.clear();
                self.0.calls(&sites.call(&read), &[(e, read.out)], &mut one);
                sum = Some(match sum {
                    Some(acc) => self.0.target().add(acc, one[0]),
                    None => one[0],
                });
            }
            let zero = self.0.target().zero();
            vals.push(sum.unwrap_or(zero));
        }
    }
}

/// [`substitute`] of every free symbol of `roots` by what `f` maps it to,
/// `None` keeping it: a renaming into another frame, say, where the map is
/// a rule rather than a table.
pub fn substitute_with<K: Field>(
    ctx: &mut Graph<K>,
    roots: &[ExprId],
    mut f: impl FnMut(&mut Graph<K>, SymbolId) -> Option<ExprId>,
) -> Vec<ExprId> {
    let free: Vec<SymbolId> = ctx.free_symbols_in(roots).into_iter().collect();
    let map: HashMap<SymbolId, ExprId> = (free.into_iter())
        .filter_map(|s| f(ctx, s).map(|e| (s, e)))
        .collect();
    substitute(ctx, roots, &map)
}

/// [`substitute`] where `map` pins symbols to what every evaluation reads
/// them at (a constant, mostly), the calls that pass one specialized to it
/// (see [`Graph::specialize_calls`]): what remains of `roots` once the
/// symbols are no inputs.
pub fn pin<K: Field>(
    ctx: &mut Graph<K>,
    roots: &[ExprId],
    map: &HashMap<SymbolId, ExprId>,
) -> Vec<ExprId> {
    substitute_in(ctx, roots, map, true)
}

/// Replace every symbol in `map` with its expression, in every root, in
/// one pass: a subexpression reachable from several roots is rebuilt once.
/// Rebuilt through the smart constructors, so the result is re-folded and
/// hash-consed. The substitution is simultaneous, so a target expression
/// that itself mentions a mapped symbol is not re-substituted. This is the
/// primitive behind merging two nodes (one voltage symbol for another),
/// eliminating one (its solved expression for its symbol) and instantiating
/// a template (its ports for the instance's).
pub fn substitute<K: Field>(
    ctx: &mut Graph<K>,
    roots: &[ExprId],
    map: &HashMap<SymbolId, ExprId>,
) -> Vec<ExprId> {
    let _s = rsprobe::scope!(DEBUG, "substitute");
    substitute_in(ctx, roots, map, false)
}

pub(crate) fn substitute_in<K: Field>(
    g: &mut Graph<K>,
    roots: &[ExprId],
    map: &HashMap<SymbolId, ExprId>,
    specialize: bool,
) -> Vec<ExprId> {
    let mut rule = Substitute {
        g,
        map,
        copies: HashMap::default(),
        contexts: Contexts::default(),
        specialized: specialize.then(HashMap::default),
    };
    rewrite_sites(&mut rule, roots)
}
