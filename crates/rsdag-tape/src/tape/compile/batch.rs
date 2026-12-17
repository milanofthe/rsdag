//! Unified call depth calculation, call emission, and call batching.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::{FxHashMap as HashMap, FxHasher};

use super::{Kind, Program, Ref, Table};
use crate::tape::calls;

fn dedup_rows<I: Iterator<Item = Ref>>(n: usize, row: impl Fn(usize) -> I) -> Vec<usize> {
    let mut first_alike = vec![0usize; n];
    let hash = |k: usize| {
        let mut h = FxHasher::default();
        row(k).for_each(|r| r.hash(&mut h));
        Some(h.finish())
    };
    calls::find_rows(n, hash, |a, b| row(a).eq(row(b)), |k, r| first_alike[k] = r);
    first_alike
}

impl Program {
    pub(super) fn call_depths(&self, is_barrier: impl Fn(usize) -> bool) -> Vec<u32> {
        let m = self.insts.len();
        let mut depth = vec![0u32; m];
        for i in 0..m {
            let below = self
                .ins(i)
                .iter()
                .filter_map(|r| match *r {
                    Ref::Value(j, _) => {
                        debug_assert!((j as usize) < i, "operands come before their reader");
                        Some(depth[j as usize])
                    }
                    Ref::Input(_) => None,
                })
                .max()
                .unwrap_or(0);
            depth[i] = below + u32::from(is_barrier(i));
        }
        depth
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_call(
        &mut self,
        bundle: u32,
        func: u32,
        n_groups: u32,
        n_args: u32,
        n_out_per_group: u32,
        reads: Option<Arc<[u32]>>,
        pure: bool,
        main: Table<Ref>,
        prolog: Option<Table<Ref>>,
    ) -> u32 {
        let mut ins = main.operands;
        let stateful = prolog.is_some();
        if let Some(prolog) = prolog {
            let state_g = self.bundles[bundle as usize].state_len() as u32;
            let n_pure = prolog.columns().n_in() as u32;
            let kind = Kind::CallProlog {
                bundle,
                n_groups,
                n_pure,
                own: prolog.own.into(),
            };
            let width = calls::state_block(n_groups, state_g);
            let p = self.push(kind, prolog.operands, width, true);
            ins.push(Ref::Value(p, 0));
        }
        let kind = Kind::Call {
            bundle,
            func,
            n_groups,
            n_args,
            reads,
            own: main.own.into(),
            stateful,
        };
        self.push(kind, ins, n_groups * n_out_per_group, pure)
    }

    pub(super) fn call(
        &mut self,
        (bundle, func): (u32, u32),
        args: &Table<Ref>,
        pure: bool,
        pure_inputs: Option<&[bool]>,
    ) -> u32 {
        let b = self.bundles[bundle as usize].clone();
        let (n_groups, all) = (args.n_groups, args.columns());
        let n_args = all.n_in() as u32;
        let mask = b.pure_args();
        let is_pure_where_asked = |(j, r): (u32, Ref)| {
            mask.get(j as usize) != Some(&true) || self.is_pure(r, pure_inputs)
        };
        let own_of = |g: usize| all.own.iter().copied().zip(all.own_row(g).iter().copied());
        let stateful = !pure
            && pure_inputs.is_some()
            && b.state_len() > 0
            && mask.iter().any(|&p| p)
            && mask.len() == n_args as usize
            && all.shared_columns().all(is_pure_where_asked)
            && (0..n_groups as usize).all(|g| own_of(g).all(is_pure_where_asked));
        // https://github.com/milanofthe/rsdag/issues/241
        let reads: Option<Arc<[u32]>> = stateful
            .then(|| b.main_reads())
            .flatten()
            .filter(|r| r.len() < n_args as usize)
            .map(Into::into);
        let main = match &reads {
            None => args.clone(),
            Some(r) => args.select(r),
        };
        let prolog = stateful.then(|| {
            let asked: Vec<u32> = (0..n_args).filter(|&j| mask[j as usize]).collect();
            args.select(&asked)
        });
        self.push_call(
            bundle,
            func,
            n_groups,
            n_args,
            b.n_outputs() as u32,
            reads,
            pure,
            main,
            prolog,
        )
    }

    // https://github.com/milanofthe/rsdag/issues/241
    pub(super) fn merge_calls(&mut self, dedup_single: bool) {
        let mut n_calls = 0usize;
        let mut has_multi = false;
        for inst in &self.insts {
            if let Kind::Call { n_groups, .. } = inst.kind {
                n_calls += 1;
                has_multi |= n_groups > 1;
            }
        }
        if n_calls == 0 || (n_calls == 1 && (!dedup_single || !has_multi)) {
            return;
        }
        #[derive(PartialEq, Eq, Hash)]
        struct Key {
            bundle: u32,
            n_args: u32,
            reads: Option<Vec<u32>>,
            stateful: bool,
            pure: bool,
            depth: u32,
        }
        let m = self.insts.len();
        let depth = self.call_depths(|i| matches!(self.insts[i].kind, Kind::Call { .. }));
        let mut index: HashMap<Key, usize> = HashMap::default();
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for i in 0..m {
            if let Kind::Call {
                bundle,
                n_args,
                ref reads,
                stateful,
                ..
            } = self.insts[i].kind
            {
                let key = Key {
                    bundle,
                    n_args,
                    reads: reads.as_ref().map(|r| r.to_vec()),
                    stateful,
                    pure: self.insts[i].pure,
                    depth: depth[i],
                };
                let g = *index.entry(key).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[g].push(i as u32);
            }
        }
        let mut dead = vec![false; m];
        let mut moved: HashMap<u32, (u32, Vec<u32>, u32)> = HashMap::default();
        for members in &groups {
            if members.len() == 1 && !dedup_single {
                continue;
            }
            let first = &self.insts[members[0] as usize];
            let Kind::Call {
                bundle,
                func,
                n_args,
                ref reads,
                stateful,
                ..
            } = first.kind
            else {
                unreachable!()
            };
            let (reads, pure) = (reads.clone(), first.pure);
            let n_groups_of = |c: u32| match self.insts[c as usize].kind {
                Kind::Call { n_groups, .. } | Kind::CallProlog { n_groups, .. } => {
                    n_groups as usize
                }
                _ => unreachable!(),
            };
            let inst: Vec<(u32, usize)> = (members.iter())
                .flat_map(|&c| (0..n_groups_of(c)).map(move |g| (c, g)))
                .collect();
            let first_alike = if self.bundles[bundle as usize].ordered() {
                (0..inst.len()).collect()
            } else if members.len() == 1 {
                let main_ops = self.operands(members[0]);
                let pro_ops = stateful.then(|| self.operands(self.prolog_of(members[0])));
                dedup_rows(inst.len(), |k| {
                    let pro = pro_ops.as_ref().map(|p| p.own_row(k));
                    main_ops
                        .own_row(k)
                        .iter()
                        .copied()
                        .chain(pro.into_iter().flatten().copied())
                })
            } else {
                dedup_rows(inst.len(), |k| {
                    let (c, g) = inst[k];
                    let pro = stateful.then(|| self.operands(self.prolog_of(c)).row(g));
                    self.operands(c).row(g).chain(pro.into_iter().flatten())
                })
            };
            let one_call_of_distinct_instances =
                members.len() == 1 && first_alike.iter().enumerate().all(|(k, &r)| r == k);
            if one_call_of_distinct_instances {
                continue;
            }
            let mut kept: Vec<usize> = Vec::new();
            let mut at = vec![0u32; inst.len()];
            for k in 0..inst.len() {
                if first_alike[k] != k {
                    at[k] = at[first_alike[k]];
                    continue;
                }
                at[k] = kept.len() as u32;
                kept.push(k);
            }
            let n_groups = kept.len() as u32;
            let table = |of: &dyn Fn(u32) -> u32| {
                let n_in = self.operands(of(members[0])).n_in() as u32;
                Table::of(n_groups, n_in, |g, j| {
                    let (c, g_in_c) = inst[kept[g]];
                    self.operands(of(c)).at(g_in_c, j)
                })
            };
            let main = table(&|c| c);
            let prolog = stateful.then(|| table(&|c| self.prolog_of(c)));
            let mut out_g = 0u32;
            let mut from = 0;
            let mut maps = Vec::with_capacity(members.len());
            for &c in members {
                let ng = n_groups_of(c);
                out_g = self.insts[c as usize].n_out / ng as u32;
                if stateful {
                    dead[self.prolog_of(c) as usize] = true;
                }
                dead[c as usize] = true;
                maps.push((c, at[from..from + ng].to_vec()));
                from += ng;
            }
            let merged = self.push_call(
                bundle, func, n_groups, n_args, out_g, reads, pure, main, prolog,
            );
            for (c, map) in maps {
                moved.insert(c, (merged, map, out_g));
            }
        }
        if moved.is_empty() {
            return;
        }
        dead.resize(self.insts.len(), false);
        let resolve = |r: Ref| match r {
            Ref::Value(i, o) => match moved.get(&i) {
                Some(&(at, ref map, w)) => Ref::Value(at, map[(o / w) as usize] * w + o % w),
                None => r,
            },
            r => r,
        };
        let order = self.operands_first(&dead, resolve);
        self.renumber(&order, resolve);
    }
}
