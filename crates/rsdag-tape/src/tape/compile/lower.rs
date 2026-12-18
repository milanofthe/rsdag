//! Passes 1 and 2: forest reachability/purity/fusion analysis (`Forest::analyze`)
//! and lowering into a [`Program`] (`Forest::lower`), grouping composite sites,
//! dot-product kernels (`Gemv`/`Gemm`), and scatters (`Sums`). Leaf calls lower
//! per site and are batched afterward by `Program::merge_calls`.

use std::sync::Arc;

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use super::plan::{Plan, PlanRef, StageKind};
use super::{Kind, Program, Ref, Site, Table, NO_SITE};
use crate::constants::{GEMV_MIN_ROWS, INLINE_MAX_OPS};
use crate::tape::cache::{Body, Cache};
use crate::tape::Bundle;
use rsdag_graph::field::Field;
use rsdag_graph::func::{FuncId, Output};
use rsdag_graph::graph::{Graph, NO_CONTEXT};
use rsdag_graph::node::{ExprId, Node, ScatterId, SymbolId};

pub(super) fn lower<K: Field>(
    ctx: &Graph<K>,
    roots: &[ExprId],
    input_syms: &[SymbolId],
    pure_inputs: Option<&[bool]>,
    cache: &Cache,
) -> Program {
    cache.check(ctx);
    let forest = {
        let _s = rsprobe::scope!("analyze");
        Forest::analyze(ctx, roots, input_syms, pure_inputs)
    };
    rsprobe::add!("nodes", forest.base.len());
    let mut templates = Templates { cache };
    let mut program = {
        let _s = rsprobe::scope!("lower");
        forest.lower(ctx, roots, &mut templates)
    };
    {
        let _s = rsprobe::scope!("merge");
        program.merge_calls(true);
    }
    program
}

// https://github.com/milanofthe/rsdag/issues/241
#[derive(Default)]
struct Scratch {
    generation: u32,
    seen: Vec<u32>,
    pos: Vec<u32>,
    input_seen: Vec<u32>,
    input: Vec<u32>,
}

impl Scratch {
    fn take(n_nodes: usize, n_symbols: usize) -> Scratch {
        let mut t = rsdag_graph::scratch::Pooled::<Scratch>::take_uncleared().into_inner();
        t.generation = t.generation.wrapping_add(1);
        if t.generation == 0 {
            t.seen.fill(0);
            t.input_seen.fill(0);
            t.generation = 1;
        }
        if t.seen.len() < n_nodes {
            t.seen.resize(n_nodes, 0);
            t.pos.resize(n_nodes, u32::MAX);
        }
        if t.input_seen.len() < n_symbols {
            t.input_seen.resize(n_symbols, 0);
            t.input.resize(n_symbols, u32::MAX);
        }
        t
    }

    #[inline]
    fn mark(&mut self, e: ExprId) -> bool {
        let k = e.0 as usize;
        let fresh = self.seen[k] != self.generation;
        self.seen[k] = self.generation;
        fresh
    }

    fn set_input(&mut self, s: SymbolId, k: u32) {
        if let Some(slot) = self.input.get_mut(s.0 as usize) {
            *slot = k;
            self.input_seen[s.0 as usize] = self.generation;
        }
    }

    #[inline]
    fn input(&self, s: SymbolId) -> Option<u32> {
        let k = s.0 as usize;
        (self.input_seen.get(k) == Some(&self.generation)).then(|| self.input[k])
    }
}

struct Forest {
    base: Vec<ExprId>,
    tables: Scratch,
    pure: Vec<bool>,
    fused_into: Vec<Option<u32>>,
    pure_inputs: Option<Vec<bool>>,
    extended_call_operands: HashMap<(u32, Site), Vec<ExprId>>,
}

impl Drop for Forest {
    fn drop(&mut self) {
        let t = std::mem::take(&mut self.tables);
        rsdag_graph::scratch::Pooled::give(t);
    }
}

impl Forest {
    #[inline]
    fn pos(&self, e: ExprId) -> usize {
        self.tables.pos[e.0 as usize] as usize
    }

    #[inline]
    fn input(&self, s: SymbolId) -> Option<u32> {
        self.tables.input(s)
    }

    fn call_ops<'a, K: Field>(&'a self, ctx: &'a Graph<K>, f: u32, site: Site) -> &'a [ExprId] {
        match self.extended_call_operands.get(&(f, site)) {
            Some(ops) => ops,
            None => ctx.args(site.1),
        }
    }

    fn analyze<K: Field>(
        ctx: &Graph<K>,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        pure_inputs: Option<&[bool]>,
    ) -> Forest {
        let mut t = Scratch::take(ctx.len(), ctx.n_symbols());
        for (k, &s) in input_syms.iter().enumerate() {
            t.set_input(s, k as u32);
        }
        let mut base: Vec<ExprId> = Vec::new();
        let mut stack = roots.to_vec();
        let mut walked: HashSet<Site> = HashSet::default();
        let mut ext: HashMap<(u32, Site), Vec<ExprId>> = HashMap::default();
        let mut funcs: HashSet<u32> = HashSet::default();
        while let Some(id) = stack.pop() {
            if !t.mark(id) {
                continue;
            }
            base.push(id);
            let mut walk_site = |f: FuncId, site: Site, stack: &mut Vec<ExprId>| {
                let globals = ctx.globals(f);
                if !globals.is_empty() || site.0 != NO_CONTEXT {
                    ext.entry((f.0, site)).or_insert_with(|| {
                        let mut ops = ctx.site_args(site.0, site.1).into_owned();
                        ops.extend_from_slice(&globals);
                        ops
                    });
                    if funcs.insert(f.0) {
                        stack.extend_from_slice(&globals);
                    }
                }
                if walked.insert(site) {
                    stack.extend_from_slice(&ctx.site_args(site.0, site.1));
                }
            };
            match *ctx.node(id) {
                Node::Call(o, l) => walk_site(ctx.output(o).0, (ctx.context_of(o), l), &mut stack),
                Node::Scatter(s, t) => {
                    for r in ctx.scatter_of(s).reads(t) {
                        walk_site(r.func, (r.ctx, r.list), &mut stack);
                    }
                }
                _ => stack.extend_from_slice(&ctx.operands(id)),
            }
        }
        let call_ops = |f: u32, site: Site| -> &[ExprId] {
            match ext.get(&(f, site)) {
                Some(ops) => ops,
                None => ctx.args(site.1),
            }
        };
        base.sort_unstable_by_key(|e| e.0);
        debug_assert!(
            base.iter()
                .all(|&e| ctx.operands(e).iter().all(|a| a.0 < e.0)),
            "ascending arena ids are a dependency order"
        );
        let m = base.len();
        for (i, id) in base.iter().enumerate() {
            t.pos[id.0 as usize] = i as u32;
        }
        let bpos = &t.pos;
        let bp = |e: ExprId| bpos[e.0 as usize] as usize;

        // https://github.com/milanofthe/rsdag/issues/241
        let mut pure = vec![false; m];
        if let Some(mask) = pure_inputs {
            let mut pure_list: HashMap<(u32, Site), bool> = HashMap::default();
            let mut site_pure = |f: u32, site: Site, pure: &[bool]| {
                *pure_list.entry((f, site)).or_insert_with(|| {
                    !runs_every_evaluation(ctx, f) && call_ops(f, site).iter().all(|a| pure[bp(*a)])
                })
            };
            for (i, id) in base.iter().enumerate() {
                pure[i] = match *ctx.node(*id) {
                    Node::Const(_) => true,
                    Node::Symbol(s) => match t.input(s) {
                        None => true,
                        Some(k) => mask.get(k as usize).copied().unwrap_or(false),
                    },
                    Node::Call(o, l) => {
                        site_pure(ctx.output(o).0 .0, (ctx.context_of(o), l), &pure)
                    }
                    Node::Scatter(s, t) => (ctx.scatter_of(s).reads(t))
                        .all(|r| site_pure(r.func.0, (r.ctx, r.list), &pure)),
                    _ => ctx.operands(*id).iter().all(|a| pure[bp(*a)]),
                };
            }
        }
        let mut is_root = vec![false; m];
        for r in roots {
            is_root[bp(*r)] = true;
        }
        let mut uses = vec![0u32; m];
        walked.clear();
        for id in &base {
            let mut use_site = |site: Site| {
                if walked.insert(site) {
                    for a in ctx.site_args(site.0, site.1).iter() {
                        uses[bp(*a)] += 1;
                    }
                }
            };
            match *ctx.node(*id) {
                Node::Call(o, l) => use_site((ctx.context_of(o), l)),
                Node::Scatter(s, t) => {
                    for r in ctx.scatter_of(s).reads(t) {
                        use_site((r.ctx, r.list));
                    }
                }
                _ => {
                    for a in ctx.operands(*id).iter() {
                        uses[bp(*a)] += 1;
                    }
                }
            }
        }
        // https://github.com/milanofthe/rsdag/issues/241
        let mut fused_into: Vec<Option<u32>> = vec![None; m];
        let single_use =
            |px: usize, fused: &[Option<u32>]| !is_root[px] && uses[px] == 1 && fused[px].is_none();
        for (i, id) in base.iter().enumerate() {
            let at = i as u32;
            match *ctx.node(*id) {
                Node::Mul(a, b) => {
                    let in_the_phase_of_the_product = |px: usize| pure[px] == pure[i];
                    let reciprocal = |x: ExprId, fused: &[Option<u32>]| {
                        matches!(*ctx.node(x), Node::Pow(_, n) if divisor_power(n).is_some())
                            && single_use(bp(x), fused)
                            && in_the_phase_of_the_product(bp(x))
                    };
                    if reciprocal(b, &fused_into) {
                        fused_into[bp(b)] = Some(at);
                    } else if reciprocal(a, &fused_into) {
                        fused_into[bp(a)] = Some(at);
                    }
                }
                Node::Add(a, b) => {
                    let in_the_phase_of_the_sum = |px: usize| pure[px] == pure[i];
                    let product_or_neg = |x: ExprId, fused: &[Option<u32>]| {
                        let px = bp(x);
                        single_use(px, fused)
                            && match *ctx.node(x) {
                                Node::Neg(_) => true,
                                Node::Mul(y, z) => {
                                    let p = Some(px as u32);
                                    in_the_phase_of_the_sum(px)
                                        && fused[bp(y)] != p
                                        && fused[bp(z)] != p
                                }
                                _ => false,
                            }
                    };
                    if product_or_neg(a, &fused_into) {
                        fused_into[bp(a)] = Some(at);
                    } else if product_or_neg(b, &fused_into) {
                        fused_into[bp(b)] = Some(at);
                    }
                }
                _ => {}
            }
        }
        Forest {
            base,
            tables: t,
            pure,
            fused_into,
            pure_inputs: pure_inputs.map(<[bool]>::to_vec),
            extended_call_operands: ext,
        }
    }

    fn mask(&self, ops: &[ExprId]) -> Option<Vec<bool>> {
        (self.pure_inputs.as_ref()).map(|_| ops.iter().map(|&a| self.pure[self.pos(a)]).collect())
    }

    fn site_pure<K: Field>(&self, ctx: &Graph<K>, f: u32, site: Site) -> bool {
        !runs_every_evaluation(ctx, f)
            && (self.call_ops(ctx, f, site).iter()).all(|&a| self.pure[self.pos(a)])
    }

    fn lower<K: Field>(
        &self,
        ctx: &Graph<K>,
        roots: &[ExprId],
        templates: &mut Templates,
    ) -> Program {
        let calls = self.call_sets(ctx);
        let composite: HashSet<u32> = (calls.sites.iter())
            .map(|&(f, _)| f)
            .filter(|&f| ctx.func(FuncId(f)).composite_in(ctx))
            .collect();
        let inlined = small_leaves(ctx, &calls, &composite);
        let groups = self.groups(ctx, &calls, &composite, &inlined);
        let order = self.unit_order(ctx, roots, &calls, &groups);
        let m = self.base.len();
        let mut lw = Lowering {
            p: Program {
                insts: Vec::with_capacity(m),
                pool: Vec::with_capacity(2 * m),
                bundles: Vec::new(),
                roots: Vec::new(),
                placeholder: None,
                state: None,
            },
            value: vec![None; m],
            site: vec![SiteValue::Unset; calls.sites.len()],
            batches: Vec::new(),
            template_consts_by_bits: HashMap::default(),
        };
        let mut bodies = Bodies {
            cache: templates.cache,
            of: HashMap::default(),
            bundle_idx: HashMap::default(),
        };
        for unit in order {
            match unit {
                Unit::Node(i) => {
                    if self.fused_into[i].is_none() {
                        self.lower_node(ctx, &mut lw, i);
                    }
                }
                Unit::Group(g) => {
                    let (key, members) = &groups.groups[g];
                    let sites = &groups.sites[g];
                    match key {
                        GroupKey::Composite {
                            func,
                            mask,
                            output_set,
                            ..
                        } => {
                            let of = (*func, *output_set);
                            let plan =
                                templates.plan(ctx, of.0, &calls.sets[of.1 as usize], mask.clone());
                            self.lower_composites(
                                ctx,
                                &mut lw,
                                &mut bodies,
                                &calls,
                                of.0,
                                &plan,
                                sites,
                            )
                        }
                        _ => self.lower_group(ctx, &mut lw, &bodies, &calls, key, members),
                    }
                }
                Unit::Site(sid) => {
                    let (f, site) = calls.sites[sid as usize];
                    let set = calls.set_of[sid as usize];
                    if !composite.contains(&f) && !inlined.contains(&f) {
                        self.lower_call_site(ctx, &mut lw, &mut bodies, &calls, f, set, sid);
                        continue;
                    }
                    let outs = &calls.sets[set as usize];
                    let ops = self.call_ops(ctx, f, site);
                    let args: Vec<Ref> = ops.iter().map(|&a| self.val(&lw, a)).collect();
                    let mask = self.mask(ops);
                    let t = templates.get(ctx, f, outs, mask);
                    let values = lw.expand(&mut bodies, &t, &args);
                    for &(mi, at) in &calls.members[sid as usize] {
                        lw.value[mi] = Some(values[at as usize]);
                    }
                    lw.site[sid as usize] = SiteValue::Outputs(values);
                }
            }
        }
        lw.p.roots = roots.iter().map(|&r| self.val(&lw, r)).collect();
        lw.p
    }

    fn val(&self, lw: &Lowering, e: ExprId) -> Ref {
        lw.value[self.pos(e)].expect("an operand precedes its consumer")
    }

    fn call_sets<K: Field>(&self, ctx: &Graph<K>) -> CallSets {
        let mut calls = CallSets {
            site_of_node: vec![NO_SITE; self.base.len()],
            ..Default::default()
        };
        let mut nodes: Vec<Vec<(usize, u32)>> = Vec::new();
        let mut parts: Vec<Vec<(ScatterId, u32)>> = Vec::new();
        let mut outs_of_part: HashMap<(ScatterId, u32), Vec<u32>> = HashMap::default();
        for (i, &id) in self.base.iter().enumerate() {
            match *ctx.node(id) {
                Node::Call(o, l) => {
                    let (f, out) = ctx.output(o);
                    let sid = calls.site_id(f.0, (ctx.context_of(o), l), &mut nodes, &mut parts);
                    nodes[sid as usize].push((i, out));
                    calls.site_of_node[i] = sid;
                }
                Node::Scatter(s, t) => {
                    let scatter = ctx.scatter_of(s);
                    let mut sid_of = calls.scatter_sites.remove(&s).unwrap_or_else(|| {
                        (scatter.parts.iter())
                            .map(|p| vec![NO_SITE; p.sites.len()])
                            .collect()
                    });
                    for r in scatter.reads(t) {
                        let sid = &mut sid_of[r.part as usize][r.site as usize];
                        if *sid == NO_SITE {
                            *sid = calls.site_id(r.func.0, (r.ctx, r.list), &mut nodes, &mut parts);
                            parts[*sid as usize].push((s, r.part));
                        }
                        outs_of_part.entry((s, r.part)).or_default().push(r.out);
                    }
                    calls.scatter_sites.insert(s, sid_of);
                }
                _ => {}
            }
        }
        for outs in outs_of_part.values_mut() {
            outs.sort_unstable();
            outs.dedup();
        }
        type Reads = (u32, Vec<u32>, Vec<(ScatterId, u32)>);
        let mut set_of_reads: HashMap<Reads, u32> = HashMap::default();
        let mut ids: HashMap<(u32, Vec<u32>), u32> = HashMap::default();
        for (sid, (mut of_nodes, of_parts)) in nodes.into_iter().zip(parts).enumerate() {
            let f = calls.sites[sid].0;
            of_nodes.sort_unstable_by_key(|&(i, out)| (out, i));
            let mut node_outs: Vec<u32> = of_nodes.iter().map(|&(_, out)| out).collect();
            node_outs.dedup();
            let sets = &mut calls.sets;
            let set = *(set_of_reads.entry((f, node_outs, of_parts))).or_insert_with_key(|key| {
                let mut outs = key.1.clone();
                for part in &key.2 {
                    outs.extend_from_slice(&outs_of_part[part]);
                }
                outs.sort_unstable();
                outs.dedup();
                *ids.entry((f, outs)).or_insert_with_key(|(_, outs)| {
                    sets.push(outs.clone());
                    sets.len() as u32 - 1
                })
            });
            let outs = &calls.sets[set as usize];
            let mut members: Vec<(usize, u32)> = (of_nodes.iter())
                .map(|&(i, out)| (i, outs.partition_point(|&o| o < out) as u32))
                .collect();
            members.sort_unstable();
            calls.set_of.push(set);
            calls.members.push(members);
        }
        calls
    }

    fn groups<K: Field>(
        &self,
        ctx: &Graph<K>,
        calls: &CallSets,
        composite: &HashSet<u32>,
        inlined: &HashSet<u32>,
    ) -> Groups {
        let base = &self.base;
        let m = base.len();
        let mut composite_lists: HashMap<u32, Vec<u32>> = HashMap::default();
        for (sid, &(f, _)) in calls.sites.iter().enumerate() {
            if composite.contains(&f) {
                composite_lists.entry(f).or_default().push(sid as u32);
            }
        }
        composite_lists.retain(|&f, g| {
            let width = |&s: &u32| self.call_ops(ctx, f, calls.sites[s as usize].1).len();
            g.len() >= 2 && g.iter().all(|a| width(a) == width(&g[0]))
        });
        let batched_composite =
            |sid: u32| composite_lists.contains_key(&calls.sites[sid as usize].0);
        let mut rows_of: HashMap<Vec<ExprId>, Vec<usize>> = HashMap::default();
        for (i, &id) in base.iter().enumerate() {
            if let Node::Dot(l) = *ctx.node(id) {
                let (_, x) = ctx.dot_args(l);
                if !x.is_empty() {
                    rows_of.entry(x.to_vec()).or_default().push(i);
                }
            }
        }
        rows_of.retain(|_, rows| rows.len() >= GEMV_MIN_ROWS);
        let mut is_member = vec![false; m];
        for rows in rows_of.values() {
            for &r in rows {
                is_member[r] = true;
            }
        }
        for (i, &id) in base.iter().enumerate() {
            if matches!(*ctx.node(id), Node::Call(..)) {
                is_member[i] |= batched_composite(calls.site_of_node[i]);
            }
        }
        let mut depth = vec![0u32; m];
        let mut operand_depth_of_site = vec![u32::MAX; calls.sites.len()];
        let deepest = |depth: &[u32], ops: &[ExprId]| {
            ops.iter().map(|&a| depth[self.pos(a)]).max().unwrap_or(0)
        };
        let mut site_depth = |sid: u32, depth: &[u32]| -> u32 {
            let (f, site) = calls.sites[sid as usize];
            let d = &mut operand_depth_of_site[sid as usize];
            if *d == u32::MAX {
                *d = deepest(depth, self.call_ops(ctx, f, site));
            }
            *d + u32::from(!inlined.contains(&f))
        };
        for (i, &id) in base.iter().enumerate() {
            depth[i] = match *ctx.node(id) {
                Node::Call(..) => site_depth(calls.site_of_node[i], &depth),
                Node::Scatter(s, t) => {
                    let sid_of = &calls.scatter_sites[&s];
                    (ctx.scatter_of(s).reads(t))
                        .map(|r| site_depth(sid_of[r.part as usize][r.site as usize], &depth))
                        .max()
                        .unwrap_or(0)
                }
                _ => deepest(&depth, &ctx.operands(id)) + u32::from(is_member[i]),
            };
        }
        let mut index: HashMap<GroupKey, usize> = HashMap::default();
        let mut groups: Vec<(GroupKey, Vec<usize>)> = Vec::new();
        let mut sites: Vec<Vec<u32>> = Vec::new();
        let mut batch_of_site: Vec<Option<usize>> = vec![None; calls.sites.len()];
        let mut group =
            |key: GroupKey, groups: &mut Vec<(GroupKey, Vec<usize>)>, sites: &mut Vec<Vec<u32>>| {
                *index.entry(key.clone()).or_insert_with(|| {
                    groups.push((key, Vec::new()));
                    sites.push(Vec::new());
                    groups.len() - 1
                })
            };
        let composite_key = |sid: u32| {
            let (f, site) = calls.sites[sid as usize];
            GroupKey::Composite {
                func: f,
                depth: operand_depth_of_site[sid as usize] + 1,
                mask: self.mask(self.call_ops(ctx, f, site)),
                output_set: calls.set_of[sid as usize],
            }
        };
        for (i, &id) in base.iter().enumerate() {
            let mut join_composite = |sid: u32,
                                      groups: &mut Vec<(GroupKey, Vec<usize>)>,
                                      sites: &mut Vec<Vec<u32>>|
             -> usize {
                let g = group(composite_key(sid), groups, sites);
                if batch_of_site[sid as usize].is_none() {
                    batch_of_site[sid as usize] = Some(g);
                    sites[g].push(sid);
                }
                g
            };
            let key = match *ctx.node(id) {
                Node::Call(..) if is_member[i] => {
                    let g = join_composite(calls.site_of_node[i], &mut groups, &mut sites);
                    groups[g].1.push(i);
                    continue;
                }
                Node::Scatter(s, t) => {
                    let sid_of = &calls.scatter_sites[&s];
                    for r in ctx.scatter_of(s).reads(t) {
                        let sid = sid_of[r.part as usize][r.site as usize];
                        if batched_composite(sid) {
                            join_composite(sid, &mut groups, &mut sites);
                        }
                    }
                    GroupKey::Scatter {
                        id: s,
                        depth: depth[i],
                        pure: self.pure[i],
                    }
                }
                Node::Dot(l) if is_member[i] => GroupKey::Gemv {
                    vector: ctx.dot_args(l).1.to_vec(),
                    depth: depth[i],
                    pure: self.pure[i],
                },
                _ => continue,
            };
            let g = group(key, &mut groups, &mut sites);
            groups[g].1.push(i);
        }
        self.merge_gemm(ctx, &mut groups);
        let mut kernel_of: Vec<Option<u32>> = vec![None; m];
        for (g, (key, members)) in groups.iter().enumerate() {
            let is_kernel = match key {
                GroupKey::Gemv { .. } => members.len() >= GEMV_MIN_ROWS,
                GroupKey::Composite { .. } => sites[g].len() >= 2,
                GroupKey::Gemm { .. } | GroupKey::Scatter { .. } => true,
            };
            if is_kernel {
                for &i in members {
                    kernel_of[i] = Some(g as u32);
                }
            } else {
                for &sid in &sites[g] {
                    batch_of_site[sid as usize] = None;
                }
            }
        }
        Groups {
            groups,
            sites,
            kernel_of,
            batch_of_site,
        }
    }

    // https://github.com/milanofthe/rsdag/issues/241
    fn merge_gemm<K: Field>(&self, ctx: &Graph<K>, groups: &mut [(GroupKey, Vec<usize>)]) {
        use std::hash::{Hash, Hasher};
        let row_of = |mi: usize| -> &[ExprId] {
            let Node::Dot(l) = *ctx.node(self.base[mi]) else {
                unreachable!()
            };
            ctx.dot_args(l).0
        };
        let row_hash = |mi: usize| -> u64 {
            let mut h = rustc_hash::FxHasher::default();
            row_of(mi).hash(&mut h);
            h.finish()
        };
        let mut by_row_fingerprint: HashMap<(Vec<u64>, u32, bool), Vec<usize>> = HashMap::default();
        for (g, (key, members)) in groups.iter().enumerate() {
            if let GroupKey::Gemv { depth: d, pure, .. } = key {
                if members.len() < GEMV_MIN_ROWS {
                    continue;
                }
                let mut hashes: Vec<u64> = members.iter().map(|&mi| row_hash(mi)).collect();
                hashes.sort_unstable();
                if hashes.windows(2).any(|w| w[0] == w[1]) {
                    continue;
                }
                by_row_fingerprint
                    .entry((hashes, *d, *pure))
                    .or_default()
                    .push(g);
            }
        }
        let mut merged: Vec<Vec<usize>> = by_row_fingerprint
            .into_values()
            .filter(|gs| gs.len() >= 2)
            .collect();
        merged.sort();
        let rows = |g: usize, groups: &[(GroupKey, Vec<usize>)]| -> Vec<Vec<ExprId>> {
            let mut r: Vec<Vec<ExprId>> =
                groups[g].1.iter().map(|&mi| row_of(mi).to_vec()).collect();
            r.sort();
            r
        };
        for gs in merged {
            let first = rows(gs[0], groups);
            if !gs[1..].iter().all(|&g| rows(g, groups) == first) {
                continue;
            }
            let xs: Vec<Vec<ExprId>> = gs
                .iter()
                .map(|&g| match &groups[g].0 {
                    GroupKey::Gemv { vector, .. } => vector.clone(),
                    _ => unreachable!(),
                })
                .collect();
            let members: Vec<usize> = gs
                .iter()
                .flat_map(|&g| std::mem::take(&mut groups[g].1))
                .collect();
            groups[gs[0]] = (
                GroupKey::Gemm {
                    sorted_rows: first,
                    vectors: xs,
                },
                members,
            );
        }
    }

    fn unit_order<K: Field>(
        &self,
        ctx: &Graph<K>,
        roots: &[ExprId],
        calls: &CallSets,
        groups: &Groups,
    ) -> Vec<Unit> {
        let m = self.base.len();
        let n_groups = groups.groups.len();
        let n_units = m + n_groups + calls.sites.len();
        let unit = |u: usize| match u {
            i if i < m => Unit::Node(i),
            g if g < m + n_groups => Unit::Group(g - m),
            s => Unit::Site((s - m - n_groups) as u32),
        };
        let unit_of_site = |sid: u32| match groups.batch_of_site[sid as usize] {
            Some(g) => m + g,
            None => m + n_groups + sid as usize,
        };
        let unit_of = |i: usize| match (groups.kernel_of[i], calls.site_of_node[i]) {
            (Some(g), _) => m + g as usize,
            (None, NO_SITE) => i,
            (None, sid) => unit_of_site(sid),
        };
        // https://github.com/milanofthe/rsdag/issues/241
        let mut last_unit_listing: Vec<u32> = vec![u32::MAX; n_units];
        let mut deps_of_unit = |u: usize, deps: &mut Vec<usize>| {
            deps.clear();
            let mut dep = |d: usize| {
                if last_unit_listing[d] != u as u32 {
                    last_unit_listing[d] = u as u32;
                    deps.push(d);
                }
            };
            let of_site = |sid: u32, dep: &mut dyn FnMut(usize)| {
                let (f, site) = calls.sites[sid as usize];
                for &a in self.call_ops(ctx, f, site) {
                    dep(unit_of(self.pos(a)));
                }
            };
            let of_node = |i: usize, dep: &mut dyn FnMut(usize)| {
                for &a in ctx.operands(self.base[i]).iter() {
                    let pa = self.pos(a);
                    if self.fused_into[pa] == Some(i as u32) {
                        for &x in ctx.operands(a).iter() {
                            dep(unit_of(self.pos(x)));
                        }
                    } else {
                        dep(unit_of(pa));
                    }
                }
            };
            match unit(u) {
                Unit::Node(i) => of_node(i, &mut dep),
                Unit::Site(sid) => of_site(sid, &mut dep),
                Unit::Group(g) => match groups.groups[g].0 {
                    GroupKey::Composite { .. } => {
                        for &sid in &groups.sites[g] {
                            of_site(sid, &mut dep);
                        }
                    }
                    GroupKey::Scatter { id, .. } => {
                        let sid_of = &calls.scatter_sites[&id];
                        for &mi in &groups.groups[g].1 {
                            let Node::Scatter(_, t) = *ctx.node(self.base[mi]) else {
                                unreachable!("the members of a scatter are its entries")
                            };
                            for r in ctx.scatter_of(id).reads(t) {
                                dep(unit_of_site(sid_of[r.part as usize][r.site as usize]));
                            }
                        }
                    }
                    _ => {
                        for &mi in &groups.groups[g].1 {
                            of_node(mi, &mut dep);
                        }
                    }
                },
            }
        };
        let mut deps: Vec<usize> = Vec::new();
        let mut done = vec![false; n_units];
        let mut order: Vec<Unit> = Vec::with_capacity(m);
        let mut stack: Vec<(usize, bool)> = roots
            .iter()
            .rev()
            .map(|r| (unit_of(self.pos(*r)), false))
            .collect();
        while let Some((u, expanded)) = stack.pop() {
            if done[u] {
                continue;
            }
            if expanded {
                done[u] = true;
                order.push(unit(u));
                continue;
            }
            stack.push((u, true));
            deps_of_unit(u, &mut deps);
            for &d in deps.iter().rev() {
                if !done[d] {
                    stack.push((d, false));
                }
            }
        }
        order
    }

    fn lower_group<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &Bodies,
        calls: &CallSets,
        key: &GroupKey,
        members: &[usize],
    ) {
        let base = &self.base;
        let pure = members.iter().all(|&mi| self.pure[mi]);
        debug_assert!(
            members.iter().all(|&mi| self.pure[mi] == pure),
            "a kernel of pure and impure members would pull pure work out of the prolog"
        );
        let val = |lw: &Lowering, e: ExprId| self.val(lw, e);
        match key {
            GroupKey::Scatter { id, .. } => {
                self.lower_scatter(ctx, lw, bodies, calls, *id, members)
            }
            GroupKey::Composite { .. } => unreachable!("composite sites lower by their plan"),
            GroupKey::Gemv { vector: x, .. } => {
                let mut ins: Vec<Ref> = Vec::new();
                for &mi in members {
                    let Node::Dot(l) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    ins.extend(ctx.dot_args(l).0.iter().map(|&a| val(lw, a)));
                }
                ins.extend(x.iter().map(|&a| val(lw, a)));
                let kind = Kind::Gemv {
                    m: members.len() as u32,
                    n: x.len() as u32,
                    acc: None,
                };
                let inst = lw.p.push(kind, ins, members.len() as u32, pure);
                for (r, &mi) in members.iter().enumerate() {
                    lw.value[mi] = Some(Ref::Value(inst, r as u32));
                }
            }
            GroupKey::Gemm {
                sorted_rows: rows,
                vectors: xs,
            } => {
                let (rm, k, cn) = (rows.len(), xs[0].len(), xs.len());
                let ins: Vec<Ref> = rows
                    .iter()
                    .chain(xs)
                    .flat_map(|r| r.iter().map(|&a| val(lw, a)))
                    .collect();
                fn index(set: &[Vec<ExprId>]) -> HashMap<&[ExprId], usize> {
                    set.iter()
                        .enumerate()
                        .map(|(i, r)| (r.as_slice(), i))
                        .collect()
                }
                let (row_index, col_index) = (index(rows), index(xs));
                let kind = Kind::Gemm {
                    m: rm as u32,
                    k: k as u32,
                    n: cn as u32,
                    acc: None,
                };
                let inst = lw.p.push(kind, ins, (rm * cn) as u32, pure);
                for &mi in members {
                    let Node::Dot(l) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    let (a, x) = ctx.dot_args(l);
                    let (r, c) = (row_index[a], col_index[x]);
                    lw.value[mi] = Some(Ref::Value(inst, (r * cn + c) as u32));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_call_site<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &mut Bodies,
        calls: &CallSets,
        f: u32,
        set: u32,
        sid: u32,
    ) {
        let (bundle, body) = bodies.get(ctx, &mut lw.p.bundles, f, set, &calls.sets);
        let site = calls.sites[sid as usize].1;
        let ops = self.call_ops(ctx, f, site);
        let pure = self.site_pure(ctx, f, site);
        let whole_args = Table {
            n_groups: 1,
            own: Vec::new(),
            operands: ops.iter().map(|&a| self.val(lw, a)).collect(),
        };
        let split = self.pure_inputs.as_deref();
        let inst = lw.p.call((bundle, f), &whole_args, pure, split);
        lw.site[sid as usize] = SiteValue::Block { inst, f, set };
        let outs = &calls.sets[set as usize];
        for &(mi, at) in &calls.members[sid as usize] {
            let out = outs[at as usize];
            lw.value[mi] = Some(match body.slot_of[out as usize] {
                Some(slot) => Ref::Value(inst, slot),
                None => lw.constant(0.0),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_composites<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &mut Bodies,
        calls: &CallSets,
        f: u32,
        plan: &Arc<Plan>,
        sites: &[u32],
    ) {
        let args: Vec<Ref> = (sites.iter())
            .flat_map(|&sid| self.call_ops(ctx, f, calls.sites[sid as usize].1))
            .map(|&a| self.val(lw, a))
            .collect();
        let split = self.pure_inputs.as_deref();
        let batch = lw.expand_plan(bodies, plan, args, sites.len() as u32, split);
        for (site, &sid) in sites.iter().enumerate() {
            let site = site as u32;
            lw.site[sid as usize] = SiteValue::Planned { batch, site };
            for &(mi, at) in &calls.members[sid as usize] {
                lw.value[mi] = Some(lw.planned_root(batch, site, at as usize));
            }
        }
    }

    fn lower_scatter<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &Bodies,
        calls: &CallSets,
        id: ScatterId,
        members: &[usize],
    ) {
        let (scatter, sid_of) = (ctx.scatter_of(id), &calls.scatter_sites[&id]);
        let mut terms: Vec<Ref> = Vec::new();
        let mut starts: Vec<u32> = vec![0];
        let mut summed: Vec<usize> = Vec::new();
        for &mi in members {
            let Node::Scatter(_, t) = *ctx.node(self.base[mi]) else {
                unreachable!("the members of a scatter are its entries")
            };
            let at = terms.len();
            let mut inlined = true;
            for r in scatter.reads(t) {
                let sid = sid_of[r.part as usize][r.site as usize];
                inlined &= matches!(lw.site[sid as usize], SiteValue::Outputs(_));
                let carried = match &lw.site[sid as usize] {
                    SiteValue::Block { inst, f, set } => (bodies.of[&(*f, *set)].1.slot_of
                        [r.out as usize])
                        .map(|slot| Ref::Value(*inst, slot)),
                    SiteValue::Outputs(values) => {
                        let outs = &calls.sets[calls.set_of[sid as usize] as usize];
                        Some(values[outs.partition_point(|&o| o < r.out)])
                    }
                    SiteValue::Planned { batch, site } => {
                        let outs = &calls.sets[calls.set_of[sid as usize] as usize];
                        let root = outs.partition_point(|&o| o < r.out);
                        Some(lw.planned_root(*batch, *site, root))
                    }
                    SiteValue::Unset => unreachable!("a site precedes the entries reading it"),
                };
                terms.extend(carried);
            }
            // https://github.com/milanofthe/rsdag/issues/279
            if inlined {
                let entry = terms.split_off(at);
                let pure = self.pure[mi];
                lw.value[mi] = Some(match entry.split_first() {
                    None => lw.constant(0.0),
                    Some((&first, rest)) => rest.iter().fold(first, |sum, &term| {
                        Ref::Value(lw.p.push(Kind::Add, [sum, term], 1, pure), 0)
                    }),
                });
                continue;
            }
            starts.push(terms.len() as u32);
            summed.push(mi);
        }
        if summed.is_empty() {
            return;
        }
        let pure = summed.iter().all(|&mi| self.pure[mi]);
        let kind = Kind::Sums {
            starts: starts.into(),
        };
        let inst = lw.p.push(kind, terms, summed.len() as u32, pure);
        for (j, &mi) in summed.iter().enumerate() {
            lw.value[mi] = Some(Ref::Value(inst, j as u32));
        }
    }

    fn lower_node<K: Field>(&self, ctx: &Graph<K>, lw: &mut Lowering, i: usize) {
        let val = |lw: &Lowering, e: ExprId| self.val(lw, e);
        let (kind, ins): (Kind, &[Ref]) = match *ctx.node(self.base[i]) {
            Node::Symbol(s) => {
                lw.value[i] = Some(match self.input(s) {
                    Some(k) => Ref::Input(k),
                    None => lw.constant(f64::NAN),
                });
                return;
            }
            Node::Const(c) => {
                lw.value[i] = Some(lw.constant(ctx.const_val(c).to_f64()));
                return;
            }
            Node::Add(a, b) => match self.fused_operand(i, a, b) {
                None => (Kind::Add, &[val(lw, a), val(lw, b)]),
                Some((f, other)) => match *ctx.node(f) {
                    Node::Mul(x, y) => (Kind::MulAdd, &[val(lw, x), val(lw, y), val(lw, other)]),
                    Node::Neg(x) => (Kind::Sub, &[val(lw, other), val(lw, x)]),
                    _ => unreachable!("only a Mul or a Neg fuses"),
                },
            },
            Node::Mul(a, b) => match self.fused_operand(i, a, b) {
                None => (Kind::Mul, &[val(lw, a), val(lw, b)]),
                Some((r, other)) => {
                    let Node::Pow(d, n) = *ctx.node(r) else {
                        unreachable!("only a reciprocal fuses into a product")
                    };
                    let divisor = match divisor_power(n) {
                        Some(1) => val(lw, d),
                        Some(k) => {
                            let pure = self.pure[self.pos(r)];
                            Ref::Value(lw.p.push(Kind::Powi(k), [val(lw, d)], 1, pure), 0)
                        }
                        None => unreachable!("a fused power is a reciprocal"),
                    };
                    (Kind::Div, &[val(lw, other), divisor])
                }
            },
            Node::Neg(a) => (Kind::Neg, &[val(lw, a)]),
            Node::Pow(a, n) => (Kind::Powi(n as i32), &[val(lw, a)]),
            Node::Unary(op, a) => (Kind::Unary(op), &[val(lw, a)]),
            Node::Binary(op, a, b) => (Kind::Binary(op), &[val(lw, a), val(lw, b)]),
            Node::Cmp(op, a, b) => (Kind::Cmp(op), &[val(lw, a), val(lw, b)]),
            Node::Select(c, t, e) => (Kind::Select, &[val(lw, c), val(lw, t), val(lw, e)]),
            Node::Reduce(op, l) => {
                let ins: Vec<Ref> = ctx.args(l).iter().map(|&a| val(lw, a)).collect();
                return self.push_node(lw, i, Kind::Reduce(op), ins);
            }
            Node::Dot(l) => {
                let ins: Vec<Ref> = ctx.args(l).iter().map(|&a| val(lw, a)).collect();
                return self.push_node(lw, i, Kind::Dot(l.len() as u32 / 2), ins);
            }
            Node::Call(..) | Node::Scatter(..) => {
                unreachable!("calls and scatters lower as groups or sites")
            }
        };
        self.push_node(lw, i, kind, ins.iter().copied());
    }

    fn push_node(
        &self,
        lw: &mut Lowering,
        i: usize,
        kind: Kind,
        ins: impl IntoIterator<Item = Ref>,
    ) {
        let inst = lw.p.push(kind, ins, 1, self.pure[i]);
        lw.value[i] = Some(Ref::Value(inst, 0));
    }

    fn fused_operand(&self, i: usize, a: ExprId, b: ExprId) -> Option<(ExprId, ExprId)> {
        let fused = |x: ExprId| self.fused_into[self.pos(x)] == Some(i as u32);
        match (fused(a), fused(b)) {
            (true, _) => Some((a, b)),
            (_, true) => Some((b, a)),
            _ => None,
        }
    }
}

fn divisor_power(n: i64) -> Option<i32> {
    (n < 0)
        .then(|| i32::try_from(n.unsigned_abs()).ok())
        .flatten()
}

fn runs_every_evaluation<K: Field>(ctx: &Graph<K>, f: u32) -> bool {
    (ctx.func(FuncId(f)).extern_body()).is_some_and(|b| b.ordered())
}

// https://github.com/milanofthe/rsdag/issues/279
fn small_leaves<K: Field>(
    ctx: &Graph<K>,
    calls: &CallSets,
    composite: &HashSet<u32>,
) -> HashSet<u32> {
    let candidates: HashSet<u32> = (calls.sites.iter())
        .map(|&(f, _)| f)
        .filter(|f| !composite.contains(f))
        .collect();
    (candidates.into_iter())
        .filter(|&f| body_ops_at_most(ctx, FuncId(f), INLINE_MAX_OPS))
        .collect()
}

fn body_ops_at_most<K: Field>(ctx: &Graph<K>, f: FuncId, limit: usize) -> bool {
    let func = ctx.func(f);
    if func.extern_body().is_some() {
        return false;
    }
    let mut stack: Vec<ExprId> = (func.outputs().iter().zip(func.output_roles()))
        .filter_map(|(o, r)| match (*o, r) {
            (_, rsdag_graph::OutputRole::Derivative { .. }) => None,
            (Output::Expr(e), _) => Some(e),
            _ => None,
        })
        .collect();
    let mut seen: HashSet<ExprId> = HashSet::default();
    let mut ops = 0;
    while let Some(e) = stack.pop() {
        if !seen.insert(e) || matches!(ctx.node(e), Node::Symbol(_) | Node::Const(_)) {
            continue;
        }
        ops += 1;
        if ops > limit {
            return false;
        }
        stack.extend(ctx.operands(e).iter().copied());
    }
    true
}

#[derive(Default)]
struct CallSets {
    id_of: HashMap<(u32, Site), u32>,
    sites: Vec<(u32, Site)>,
    set_of: Vec<u32>,
    sets: Vec<Vec<u32>>,
    members: Vec<Vec<(usize, u32)>>,
    site_of_node: Vec<u32>,
    scatter_sites: HashMap<ScatterId, Vec<Vec<u32>>>,
}

impl CallSets {
    fn site_id<A, B>(
        &mut self,
        f: u32,
        site: Site,
        a: &mut Vec<Vec<A>>,
        b: &mut Vec<Vec<B>>,
    ) -> u32 {
        *self.id_of.entry((f, site)).or_insert_with(|| {
            self.sites.push((f, site));
            a.push(Vec::new());
            b.push(Vec::new());
            self.sites.len() as u32 - 1
        })
    }
}

#[derive(Clone, Copy)]
enum Unit {
    Node(usize),
    Group(usize),
    Site(u32),
}

#[derive(Clone)]
enum SiteValue {
    Unset,
    Block { inst: u32, f: u32, set: u32 },
    Outputs(Vec<Ref>),
    Planned { batch: u32, site: u32 },
}

// https://github.com/milanofthe/rsdag/issues/241
#[derive(PartialEq, Eq, Hash, Clone)]
enum GroupKey {
    Gemv {
        vector: Vec<ExprId>,
        depth: u32,
        pure: bool,
    },
    Gemm {
        sorted_rows: Vec<Vec<ExprId>>,
        vectors: Vec<Vec<ExprId>>,
    },
    Composite {
        func: u32,
        depth: u32,
        mask: Option<Vec<bool>>,
        output_set: u32,
    },
    Scatter {
        id: ScatterId,
        depth: u32,
        pure: bool,
    },
}

struct Groups {
    groups: Vec<(GroupKey, Vec<usize>)>,
    sites: Vec<Vec<u32>>,
    kernel_of: Vec<Option<u32>>,
    batch_of_site: Vec<Option<usize>>,
}

enum StageOut {
    Inst(u32),
    Refs(Vec<Ref>),
}

struct Batch {
    plan: Arc<Plan>,
    stages: Vec<StageOut>,
    consts: Vec<Ref>,
    args: Vec<Ref>,
}

struct Lowering {
    p: Program,
    value: Vec<Option<Ref>>,
    site: Vec<SiteValue>,
    batches: Vec<Batch>,
    template_consts_by_bits: HashMap<u64, Ref>,
}

impl Lowering {
    fn constant(&mut self, v: f64) -> Ref {
        Ref::Value(self.p.push(Kind::Const(v), [], 1, true), 0)
    }

    fn shared_const(&mut self, v: f64) -> Ref {
        *self
            .template_consts_by_bits
            .entry(v.to_bits())
            .or_insert_with(|| Ref::Value(self.p.push(Kind::Const(v), [], 1, true), 0))
    }

    fn planned(&self, batch: u32, site: u32, r: PlanRef) -> Ref {
        let b = &self.batches[batch as usize];
        match r {
            PlanRef::Input(k) => b.args[site as usize * b.plan.n_inputs + k as usize],
            PlanRef::Const(c) => b.consts[c as usize],
            PlanRef::Out(s, o) => {
                let width = b.plan.stages[s as usize].width;
                let idx = site * width + o;
                match &b.stages[s as usize] {
                    StageOut::Inst(inst) => Ref::Value(*inst, idx),
                    StageOut::Refs(refs) => refs[idx as usize],
                }
            }
        }
    }

    fn planned_root(&self, batch: u32, site: u32, root: usize) -> Ref {
        self.planned(batch, site, self.batches[batch as usize].plan.roots[root])
    }

    fn expand_plan(
        &mut self,
        bodies: &mut Bodies,
        plan: &Arc<Plan>,
        args: Vec<Ref>,
        n_sites: u32,
        pure_inputs: Option<&[bool]>,
    ) -> u32 {
        let consts = plan.consts.iter().map(|&v| self.shared_const(v)).collect();
        let batch = self.batches.len() as u32;
        self.batches.push(Batch {
            plan: plan.clone(),
            stages: Vec::with_capacity(plan.stages.len()),
            consts,
            args,
        });
        for stage in &plan.stages {
            let out = match &stage.kind {
                StageKind::Sums { starts } => {
                    let terms_of_a_site = starts[starts.len() - 1];
                    let of_every_site: Vec<u32> = std::iter::once(0)
                        .chain((0..n_sites).flat_map(|site| {
                            starts[1..]
                                .iter()
                                .map(move |&end| site * terms_of_a_site + end)
                        }))
                        .collect();
                    let kind = Kind::Sums {
                        starts: of_every_site.into(),
                    };
                    let terms: Vec<Ref> = (0..n_sites)
                        .flat_map(|site| stage.ins.iter().map(move |&r| (site, r)))
                        .map(|(site, r)| self.planned(batch, site, r))
                        .collect();
                    StageOut::Inst(self.p.push(kind, terms, n_sites * stage.width, stage.pure))
                }
                StageKind::Call {
                    bundle,
                    func,
                    groups,
                    n_args,
                } => {
                    let b = bodies.intern(&mut self.p.bundles, bundle);
                    let (groups, n) = (*groups as usize, *n_args as usize);
                    let args = Table::of(n_sites * groups as u32, *n_args, |g, j| {
                        let r = stage.ins[(g % groups) * n + j];
                        self.planned(batch, (g / groups) as u32, r)
                    });
                    StageOut::Inst(self.p.call((b, *func), &args, stage.pure, pure_inputs))
                }
                StageKind::Inline { body } => {
                    let mut refs = Vec::with_capacity(n_sites as usize * stage.width as usize);
                    let mut site_args = Vec::with_capacity(stage.ins.len());
                    for site in 0..n_sites {
                        site_args.clear();
                        site_args.extend(stage.ins.iter().map(|&r| self.planned(batch, site, r)));
                        refs.extend(self.expand(bodies, body, &site_args));
                    }
                    StageOut::Refs(refs)
                }
            };
            self.batches[batch as usize].stages.push(out);
        }
        batch
    }

    fn expand(&mut self, bodies: &mut Bodies, t: &Program, args: &[Ref]) -> Vec<Ref> {
        let bundles: Vec<u32> = t
            .bundles
            .iter()
            .map(|b| bodies.intern(&mut self.p.bundles, b))
            .collect();
        let mut shared_const: Vec<Option<Ref>> = vec![None; t.insts.len()];
        for (i, inst) in t.insts.iter().enumerate() {
            if let Kind::Const(v) = inst.kind {
                shared_const[i] = Some(self.shared_const(v));
            }
        }
        let base = self.p.insts.len() as u32;
        let mut next = base;
        let mut index = vec![0u32; t.insts.len()];
        for (i, slot) in shared_const.iter().enumerate() {
            if slot.is_none() {
                index[i] = next;
                next += 1;
            }
        }
        let map = |r: Ref| match r {
            Ref::Input(k) => args[k as usize],
            Ref::Value(i, o) => {
                shared_const[i as usize].unwrap_or(Ref::Value(index[i as usize], o))
            }
        };
        for (i, inst) in t.insts.iter().enumerate() {
            if shared_const[i].is_some() {
                continue;
            }
            let mut kind = inst.kind.clone();
            if let Kind::Call { bundle, .. } | Kind::CallProlog { bundle, .. } = &mut kind {
                *bundle = bundles[*bundle as usize];
            }
            let ins = t.ins(i).iter().map(|&r| map(r));
            self.p.push(kind, ins, inst.n_out, inst.pure);
        }
        t.roots.iter().map(|&r| map(r)).collect()
    }
}

fn get_or_build<K, V>(
    map: &std::sync::Mutex<HashMap<K, Arc<V>>>,
    key: K,
    build: impl FnOnce(&K) -> V,
) -> Arc<V>
where
    K: Eq + std::hash::Hash,
{
    // https://github.com/milanofthe/rsdag/issues/241
    if let Some(v) = map.lock().unwrap().get(&key).cloned() {
        return v;
    }
    let v = Arc::new(build(&key));
    map.lock().unwrap().insert(key, v.clone());
    v
}

struct Templates<'c> {
    cache: &'c Cache,
}

impl Templates<'_> {
    fn get<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        f: u32,
        outs: &[u32],
        mask: Option<Vec<bool>>,
    ) -> Arc<Program> {
        let key = (f, outs.to_vec(), mask);
        get_or_build(&self.cache.templates, key, |k| {
            let func = ctx.func(FuncId(f));
            let mut syms: Vec<SymbolId> = func.params().to_vec();
            syms.extend_from_slice(&func.globals_in(ctx).symbols);
            let exprs: Vec<ExprId> = outs
                .iter()
                .filter_map(|&idx| match func.outputs()[idx as usize] {
                    Output::Expr(e) => Some(e),
                    _ => None,
                })
                .collect();
            let forest = Forest::analyze(ctx, &exprs, &syms, k.2.as_deref());
            let mut p = forest.lower(ctx, &exprs, self);
            drop(forest);
            p.merge_calls(false);
            let mut roots = std::mem::take(&mut p.roots).into_iter();
            p.roots = outs
                .iter()
                .map(|&idx| match func.outputs()[idx as usize] {
                    Output::Expr(_) => roots.next().expect("one per expression"),
                    _ => Ref::Value(p.push(Kind::Const(0.0), [], 1, true), 0),
                })
                .collect();
            p
        })
    }

    fn plan<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        f: u32,
        outs: &[u32],
        mask: Option<Vec<bool>>,
    ) -> Arc<Plan> {
        let key = (f, outs.to_vec(), mask);
        get_or_build(&self.cache.plans, key, |k| {
            let t = self.get(ctx, f, outs, k.2.clone());
            let func = ctx.func(FuncId(f));
            let n_inputs = func.params().len() + func.globals_in(ctx).symbols.len();
            Plan::of(&t, k.2.as_deref(), n_inputs, &self.cache.between)
        })
    }
}

struct Bodies<'c> {
    cache: &'c Cache,
    of: HashMap<(u32, u32), (u32, Body)>,
    bundle_idx: HashMap<usize, u32>,
}

impl Bodies<'_> {
    fn intern(&mut self, bundles: &mut Vec<Bundle>, bundle: &Bundle) -> u32 {
        let ptr = bundle.address();
        *self.bundle_idx.entry(ptr).or_insert_with(|| {
            bundles.push(bundle.clone());
            bundles.len() as u32 - 1
        })
    }

    fn get<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        bundles: &mut Vec<Bundle>,
        f: u32,
        set: u32,
        sets: &[Vec<u32>],
    ) -> (u32, &Body) {
        let (bundle_idx, cache) = (&mut self.bundle_idx, self.cache);
        let (b, body) = self.of.entry((f, set)).or_insert_with(|| {
            let body = cache.body_for(ctx, FuncId(f), &sets[set as usize]);
            let ptr = body.bundle.address();
            let b = *bundle_idx.entry(ptr).or_insert_with(|| {
                bundles.push(body.bundle.clone());
                bundles.len() as u32 - 1
            });
            (b, body)
        });
        (*b, body)
    }
}
