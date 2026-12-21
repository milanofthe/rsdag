//! Composite function plans: partition a template's instructions by call
//! depth into stages (calls, sums, and between-stage bodies) that execute once
//! over all sites of a composite batch.

use std::sync::{Arc, Mutex};

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use super::{finish, Kind, Program, Ref, NO_FUNC};
use crate::constants::INLINE_MAX_OPS;
use crate::tape::Bundle;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum PlanRef {
    Input(u32),
    Out(u32, u32),
    Const(u32),
}

pub(super) enum StageKind {
    Call {
        bundle: Bundle,
        func: u32,
        groups: u32,
        n_args: u32,
    },
    Sums {
        starts: Arc<[u32]>,
    },
    Inline {
        body: Program,
    },
}

pub(super) struct Stage {
    pub(super) kind: StageKind,
    pub(super) ins: Vec<PlanRef>,
    pub(super) width: u32,
    pub(super) pure: bool,
}

pub(crate) struct Plan {
    pub(super) consts: Vec<f64>,
    pub(super) stages: Vec<Stage>,
    pub(super) roots: Vec<PlanRef>,
    pub(super) n_inputs: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Const(u32),
    Prolog,
    Stage,
    Between,
}

impl Plan {
    pub(super) fn of(
        t: &Program,
        pure_inputs: Option<&[bool]>,
        n_inputs: usize,
        between: &Mutex<HashMap<usize, Arc<Between>>>,
    ) -> Plan {
        let _s = rsprobe::scope!(DEBUG, "plan");
        let m = t.insts.len();
        let mut consts = vec![f64::NAN];
        let unread = PlanRef::Const(0);
        let role: Vec<Role> = (t.insts.iter())
            .map(|inst| match inst.kind {
                Kind::Const(v) => {
                    consts.push(v);
                    Role::Const(consts.len() as u32 - 1)
                }
                Kind::CallProlog { .. } => Role::Prolog,
                Kind::Call { .. } | Kind::Sums { .. } => Role::Stage,
                _ => Role::Between,
            })
            .collect();
        let depth = t.call_depths(|i| role[i] == Role::Stage);
        let body_of = |i: usize| (depth[i], !t.insts[i].pure);
        let mut read_from_outside: HashSet<(u32, u32)> = HashSet::default();
        for i in 0..m {
            for r in t.ins(i) {
                if let Ref::Value(j, o) = *r {
                    let j = j as usize;
                    let same_body = role[i] == Role::Between && body_of(i) == body_of(j);
                    if role[j] == Role::Between && !same_body {
                        read_from_outside.insert((j as u32, o));
                    }
                }
            }
        }
        for r in &t.roots {
            if let Ref::Value(j, o) = *r {
                if role[j as usize] == Role::Between {
                    read_from_outside.insert((j, o));
                }
            }
        }
        let mut stage_of = vec![u32::MAX; m];
        let mut slot_of: HashMap<(u32, u32), u32> = HashMap::default();
        let plan_ref = |r: Ref, stage_of: &[u32], slot_of: &HashMap<(u32, u32), u32>| match r {
            Ref::Input(k) => PlanRef::Input(k),
            Ref::Value(j, o) => match role[j as usize] {
                Role::Const(c) => PlanRef::Const(c),
                Role::Stage => PlanRef::Out(stage_of[j as usize], o),
                Role::Between => PlanRef::Out(stage_of[j as usize], slot_of[&(j, o)]),
                Role::Prolog => unreachable!("only its call reads a prolog"),
            },
        };
        let deepest = depth.iter().copied().max().unwrap_or(0) as usize;
        let mut between_buckets: Vec<[Vec<usize>; 2]> = vec![[Vec::new(), Vec::new()]; deepest + 1];
        let mut stage_buckets: Vec<Vec<usize>> = vec![Vec::new(); deepest + 1];
        let mut has_stages = false;
        let mut total_between_ops = 0usize;
        for i in 0..m {
            match role[i] {
                Role::Between => {
                    between_buckets[depth[i] as usize][usize::from(!t.insts[i].pure)].push(i);
                    total_between_ops += 1;
                }
                Role::Stage => {
                    has_stages = true;
                    stage_buckets[depth[i] as usize - 1].push(i);
                }
                Role::Const(_) | Role::Prolog => {}
            }
        }
        let inline_between = !has_stages && total_between_ops <= INLINE_MAX_OPS;
        let mut stages: Vec<Stage> = Vec::new();
        for d in 0..=deepest {
            for impure in [false, true] {
                let members = &between_buckets[d][usize::from(impure)];
                if members.is_empty() {
                    continue;
                }
                let mut body = Program {
                    insts: Vec::new(),
                    pool: Vec::new(),
                    bundles: Vec::new(),
                    roots: Vec::new(),
                    placeholder: None,
                    state: None,
                };
                let mut local: HashMap<u32, u32> = HashMap::default();
                let mut input_of: HashMap<Ref, u32> = HashMap::default();
                let (mut inputs, mut pure_in): (Vec<PlanRef>, Vec<bool>) = (Vec::new(), Vec::new());
                for &i in members {
                    let mut ins = Vec::with_capacity(t.ins(i).len());
                    for &r in t.ins(i) {
                        ins.push(match r {
                            Ref::Value(j, o) if local.contains_key(&j) => Ref::Value(local[&j], o),
                            Ref::Value(j, _) if matches!(role[j as usize], Role::Const(_)) => {
                                let copy = body.push(t.insts[j as usize].kind.clone(), [], 1, true);
                                local.insert(j, copy);
                                Ref::Value(copy, 0)
                            }
                            r => {
                                let k = *input_of.entry(r).or_insert_with(|| {
                                    inputs.push(plan_ref(r, &stage_of, &slot_of));
                                    pure_in.push(t.is_pure(r, pure_inputs));
                                    inputs.len() as u32 - 1
                                });
                                Ref::Input(k)
                            }
                        });
                    }
                    let inst = &t.insts[i];
                    let at = body.push(inst.kind.clone(), ins, inst.n_out, inst.pure);
                    local.insert(i as u32, at);
                }
                let stage = stages.len() as u32;
                for &i in members {
                    for o in 0..t.insts[i].n_out {
                        if read_from_outside.contains(&(i as u32, o)) {
                            slot_of.insert((i as u32, o), body.roots.len() as u32);
                            body.roots.push(Ref::Value(local[&(i as u32)], o));
                        }
                    }
                }
                if body.roots.is_empty() {
                    continue;
                }
                if !inputs.is_sorted() {
                    let mut order: Vec<u32> = (0..inputs.len() as u32).collect();
                    order.sort_unstable_by_key(|&k| inputs[k as usize]);
                    let mut remap = vec![0u32; inputs.len()];
                    for (new_k, &old_k) in order.iter().enumerate() {
                        remap[old_k as usize] = new_k as u32;
                    }
                    inputs = order.iter().map(|&k| inputs[k as usize]).collect();
                    pure_in = order.iter().map(|&k| pure_in[k as usize]).collect();
                    for r in body.pool.iter_mut().chain(body.roots.iter_mut()) {
                        if let Ref::Input(k) = r {
                            *k = remap[*k as usize];
                        }
                    }
                }
                for &i in members {
                    stage_of[i] = stage;
                }
                let width = body.roots.len();
                let kind = if inline_between {
                    StageKind::Inline { body }
                } else {
                    let split = pure_inputs.is_some();
                    let bundle = Between::bundle(body.clone(), &pure_in, split);
                    let whole = Arc::new(Between {
                        body,
                        pure_in,
                        split,
                        narrowed: Default::default(),
                        bundle: bundle.clone(),
                    });
                    between
                        .lock()
                        .unwrap()
                        .insert(Bundle::address(&bundle), whole);
                    StageKind::Call {
                        bundle,
                        func: NO_FUNC,
                        groups: 1,
                        n_args: inputs.len() as u32,
                    }
                };
                stages.push(Stage {
                    kind,
                    ins: inputs,
                    width: width as u32,
                    pure: !impure,
                });
            }
            for &i in &stage_buckets[d] {
                let inst = &t.insts[i];
                let (kind, ins) = match inst.kind {
                    Kind::Call {
                        bundle,
                        func,
                        n_groups,
                        n_args,
                        ..
                    } => {
                        let kind = StageKind::Call {
                            bundle: t.bundles[bundle as usize].clone(),
                            func,
                            groups: n_groups,
                            n_args,
                        };
                        let args = t.whole_args(i as u32).0;
                        let args = args.columns();
                        let rows = (0..n_groups as usize).flat_map(|g| args.row(g));
                        (kind, rows.collect::<Vec<Option<Ref>>>())
                    }
                    Kind::Sums { ref starts } => {
                        let starts = starts.clone();
                        let terms = t.ins(i).iter().copied().map(Some).collect();
                        (StageKind::Sums { starts }, terms)
                    }
                    _ => unreachable!("a stage is a call or a sum"),
                };
                stage_of[i] = stages.len() as u32;
                stages.push(Stage {
                    kind,
                    ins: (ins.into_iter())
                        .map(|r| r.map_or(unread, |r| plan_ref(r, &stage_of, &slot_of)))
                        .collect(),
                    width: inst.n_out,
                    pure: inst.pure,
                });
            }
        }
        let mut roots: Vec<PlanRef> = (t.roots.iter())
            .map(|&r| plan_ref(r, &stage_of, &slot_of))
            .collect();
        let mut read: Vec<Option<u32>> = vec![None; consts.len()];
        let mut consts_read: Vec<f64> = Vec::new();
        let values = stages.iter_mut().flat_map(|s| s.ins.iter_mut());
        for r in values.chain(roots.iter_mut()) {
            if let PlanRef::Const(c) = r {
                *c = *read[*c as usize].get_or_insert_with(|| {
                    consts_read.push(consts[*c as usize]);
                    consts_read.len() as u32 - 1
                });
            }
        }
        Plan {
            consts: consts_read,
            roots,
            stages,
            n_inputs,
        }
    }
}

pub(crate) struct Between {
    body: Program,
    pure_in: Vec<bool>,
    split: bool,
    narrowed: Mutex<HashMap<Vec<bool>, Arc<Narrowed>>>,
    pub(super) bundle: Bundle,
}

pub(super) struct Narrowed {
    pub(super) bundle: Bundle,
    pub(super) inputs: Vec<u32>,
    pub(super) slots: Vec<u32>,
}

impl Between {
    fn bundle(body: Program, pure_in: &[bool], split: bool) -> Bundle {
        let (n_out, n_in) = (body.roots.len(), pure_in.len());
        let split = split && pure_in.iter().any(|&p| p);
        let tape = finish(body, split.then_some(pure_in), n_in);
        let pure_args = match split {
            true => pure_in.to_vec(),
            false => Vec::new(),
        };
        crate::tape::cache::body_bundle(tape, n_out, pure_args)
    }

    pub(super) fn narrowed(&self, read: &[bool]) -> Arc<Narrowed> {
        if let Some(n) = self.narrowed.lock().unwrap().get(read) {
            return n.clone();
        }
        let mut body = self.body.clone();
        let mut slots = vec![u32::MAX; read.len()];
        let mut kept = Vec::new();
        for (o, &root) in self.body.roots.iter().enumerate() {
            if read[o] {
                slots[o] = kept.len() as u32;
                kept.push(root);
            }
        }
        body.roots = kept;
        body.retain_reachable();
        let mut input_read = vec![false; self.pure_in.len()];
        for r in body.pool.iter().chain(&body.roots) {
            if let Ref::Input(k) = *r {
                input_read[k as usize] = true;
            }
        }
        let inputs: Vec<u32> = (0..input_read.len() as u32)
            .filter(|&k| input_read[k as usize])
            .collect();
        let mut now = vec![u32::MAX; input_read.len()];
        for (rank, &k) in inputs.iter().enumerate() {
            now[k as usize] = rank as u32;
        }
        for r in body.pool.iter_mut().chain(body.roots.iter_mut()) {
            if let Ref::Input(k) = r {
                *k = now[*k as usize];
            }
        }
        let pure_in: Vec<bool> = inputs.iter().map(|&k| self.pure_in[k as usize]).collect();
        let narrowed = Arc::new(Narrowed {
            bundle: Between::bundle(body, &pure_in, self.split),
            inputs,
            slots,
        });
        let mut cache = self.narrowed.lock().unwrap();
        cache.insert(read.to_vec(), narrowed.clone());
        narrowed
    }
}
