//! Passes 4 and 5 (scheduling, region partitioning, slot allocation, and
//! stream emission) plus `Tape::lift` to recover a [`Program`] from a [`Tape`].

use super::{Inst, Kind, Program, Ref, NO_FUNC};
use crate::constants::{PIECE_OPS, PLACE_MIN_RUN, REGION_MIN_OPS};
use crate::tape::{
    compute_call_contiguous, csr, effective_ops_slice, input_index, plan_stages, Accum, Fold,
    Interp, Op, Region, Src, Tape, ALL_ARGS, INPUT, NO_STATE,
};

fn split_state(o: &[u32], stateful: bool) -> (&[u32], u32) {
    match (stateful, o.split_last()) {
        (true, Some((&state, args))) => (args, state),
        _ => (o, NO_STATE),
    }
}

struct SlotAlloc {
    next: u32,
    piece: u32,
    free: Vec<u32>,
    free_blocks: Vec<(u32, u32)>,
    pending_call_blocks: Vec<(u32, u32)>,
    freed_for_this_piece_only: Vec<u32>,
    freed_for_after_the_region: Vec<u32>,
    after_region_blocks: Vec<(u32, u32)>,
}

impl SlotAlloc {
    fn new(next: u32) -> Self {
        SlotAlloc {
            next,
            piece: u32::MAX,
            free: Vec::new(),
            free_blocks: Vec::new(),
            pending_call_blocks: Vec::new(),
            freed_for_this_piece_only: Vec::new(),
            freed_for_after_the_region: Vec::new(),
            after_region_blocks: Vec::new(),
        }
    }

    fn flush_call_blocks(&mut self) {
        if !self.pending_call_blocks.is_empty() {
            self.free_blocks.append(&mut self.pending_call_blocks);
        }
    }

    fn enter_piece(&mut self, piece: u32) {
        if piece != self.piece {
            self.piece = piece;
            self.freed_for_after_the_region
                .append(&mut self.freed_for_this_piece_only);
            if piece == u32::MAX {
                self.free.append(&mut self.freed_for_after_the_region);
                self.free_blocks.append(&mut self.after_region_blocks);
            }
        }
    }

    fn free_dying(
        &mut self,
        dying: &[u32],
        base: &[u32],
        n_out_of: &[u32],
        piece_of: &[u32],
        is_call: bool,
    ) {
        for &j in dying {
            let s = base[j as usize];
            let w = n_out_of[j as usize];
            if w == 1 {
                match self.piece {
                    u32::MAX => self.free.push(s),
                    p if piece_of[j as usize] == p => self.freed_for_this_piece_only.push(s),
                    _ => self.freed_for_after_the_region.push(s),
                }
            } else if w > 1 {
                match self.piece {
                    u32::MAX if is_call => self.pending_call_blocks.push((s, w)),
                    u32::MAX => self.free_blocks.push((s, w)),
                    _ => self.after_region_blocks.push((s, w)),
                }
            }
        }
    }

    fn alloc_scalar(&mut self) -> u32 {
        (self.freed_for_this_piece_only.pop())
            .or_else(|| self.free.pop())
            .or_else(|| {
                if self.piece != u32::MAX {
                    return None;
                }
                let (s, w) = self.free_blocks.pop()?;
                if w > 2 {
                    self.free_blocks.push((s + 1, w - 1));
                } else if w == 2 {
                    self.free.push(s + 1);
                }
                Some(s)
            })
            .unwrap_or_else(|| {
                let s = self.next;
                self.next += 1;
                s
            })
    }

    fn alloc_block(&mut self, n_out: u32) -> u32 {
        if let Some((idx, &(s, w))) = self
            .free_blocks
            .iter()
            .enumerate()
            .filter(|(_, &(_, w))| w >= n_out)
            .min_by_key(|(_, &(_, w))| w)
        {
            self.free_blocks.swap_remove(idx);
            let rem = w - n_out;
            if rem > 1 {
                self.free_blocks.push((s + n_out, rem));
            } else if rem == 1 {
                self.free.push(s + n_out);
            }
            s
        } else {
            let s = self.next;
            self.next += n_out;
            s
        }
    }
}

#[derive(Default)]
struct PoolWriter {
    pool: Vec<u32>,
    max_args: usize,
}

impl PoolWriter {
    fn gather(&mut self, ops: &[u32]) -> u32 {
        let start = self.pool.len() as u32;
        self.pool.extend_from_slice(ops);
        self.max_args = self.max_args.max(ops.len());
        start
    }

    fn columns(&mut self, own: &[u32], operands: &[u32]) -> u32 {
        let start = self.pool.len() as u32;
        self.pool.push(own.len() as u32);
        self.pool.extend_from_slice(own);
        self.pool.extend_from_slice(operands);
        start
    }

    fn dense(&mut self, ops: &[u32]) -> Src {
        let consecutive_from = |k0: u32| ops.iter().enumerate().all(|(j, &k)| k == k0 + j as u32);
        match ops.first() {
            Some(&k0) if consecutive_from(k0) && input_index(k0).is_some() => {
                Src::Inputs(k0 & !INPUT)
            }
            Some(&k0) if consecutive_from(k0) => Src::Slots(k0),
            _ => Src::Pool(self.gather(ops)),
        }
    }

    fn product(
        &mut self,
        o: &[u32],
        a_len: usize,
        b_len: usize,
        out_len: usize,
        acc: Option<&[u32]>,
    ) -> (Src, Src, Option<Accum>) {
        let (a, rest) = o.split_at(a_len);
        let (b, c) = rest.split_at(b_len);
        let a = self.dense(a);
        let b = self.dense(b);
        let acc = acc.map(|codes| {
            let reads = codes.iter().any(|&code| Fold(code).reads_operand());
            let c = reads.then(|| self.dense(c));
            let start = self.pool.len() as u32;
            self.pool.extend_from_slice(codes);
            Accum { c, codes: start }
        });
        // https://github.com/milanofthe/rsdag/issues/241
        let needs_scratch = |src: Src, len: usize| match src {
            Src::Slots(_) => 0,
            Src::Inputs(_) | Src::Pool(_) => len,
        };
        let c_need = acc
            .and_then(|f| f.c)
            .map_or(0, |c| needs_scratch(c, out_len));
        self.max_args = self
            .max_args
            .max(needs_scratch(a, a_len) + needs_scratch(b, b_len) + c_need);
        (a, b, acc)
    }
}

impl Program {
    // https://github.com/milanofthe/rsdag/issues/241
    pub(in crate::tape) fn schedule(&self) -> Vec<u32> {
        let m = self.insts.len();
        let held_by_kept_state =
            |i: usize| self.state.as_ref().is_some_and(|(at, _)| at[i] != u32::MAX);
        let constant: Vec<bool> = (0..m)
            .map(|i| matches!(self.insts[i].kind, Kind::Const(_)) && !held_by_kept_state(i))
            .collect();
        let pure_of: Vec<bool> = self.insts.iter().map(|inst| inst.pure).collect();
        let is_const = |i: usize| constant[i];
        let placed_before_first_consumer = is_const;
        let mut stamp: Vec<u32> = vec![u32::MAX; m];
        let mut dep_start: Vec<u32> = Vec::with_capacity(m + 1);
        let mut dep_list: Vec<u32> = Vec::with_capacity(self.pool.len());
        dep_start.push(0);
        for i in 0..m {
            for r in self.ins(i) {
                if let Ref::Value(j, _) = *r {
                    if stamp[j as usize] != i as u32 {
                        stamp[j as usize] = i as u32;
                        dep_list.push(j);
                    }
                }
            }
            dep_start.push(dep_list.len() as u32);
        }
        let deps = |i: usize| &dep_list[dep_start[i] as usize..dep_start[i + 1] as usize];
        let (users, user_start) = csr(m, |f| {
            for i in 0..m {
                for &x in deps(i) {
                    f(x, i as u32);
                }
            }
        });
        let mut pending = vec![0u32; m];
        for i in 0..m {
            pending[i] = (deps(i).iter())
                .filter(|&&x| !placed_before_first_consumer(x as usize))
                .count() as u32;
        }
        let mut remaining: Vec<u32> = (0..m).map(|i| user_start[i + 1] - user_start[i]).collect();
        let kills_of = |i: usize, remaining: &[u32]| -> u32 {
            deps(i)
                .iter()
                .filter(|&&d| remaining[d as usize] == 1)
                .count() as u32
        };
        let mut ready = Ready::default();
        for i in (0..m).rev() {
            if !is_const(i) && pending[i] == 0 {
                ready.push(pure_of[i], kills_of(i, &remaining), i as u32);
            }
        }
        let mut order: Vec<u32> = Vec::with_capacity(m);
        let mut placed = vec![false; m];
        let mut last: Option<usize> = None;
        while let Some((pure, kills, iu)) = ready.pop() {
            let mut i = iu as usize;
            if let (Some(lo), Some(iu2)) = (last, ready.peek_same(pure, kills)) {
                let i2 = iu2 as usize;
                // https://github.com/milanofthe/rsdag/issues/241
                let overlaps_independent_chain =
                    deps(i).contains(&(lo as u32)) && !deps(i2).contains(&(lo as u32));
                if overlaps_independent_chain {
                    ready.swap_top(pure, kills, iu);
                    i = i2;
                }
            }
            last = Some(i);
            for &d in deps(i) {
                let d = d as usize;
                if placed_before_first_consumer(d) && !placed[d] {
                    placed[d] = true;
                    order.push(d as u32);
                }
            }
            placed[i] = true;
            order.push(i as u32);
            for &d in deps(i) {
                remaining[d as usize] -= 1;
            }
            for k in user_start[i]..user_start[i + 1] {
                let u = users[k as usize] as usize;
                pending[u] -= 1;
                if pending[u] == 0 {
                    ready.push(pure_of[u], kills_of(u, &remaining), u as u32);
                }
            }
        }
        for i in 0..m {
            if !placed[i] {
                debug_assert!(is_const(i), "the list scheduler placed every instruction");
                order.push(i as u32);
            }
        }
        debug_assert_eq!(order.len(), m);
        debug_assert!(
            (order.iter())
                .filter(|&&i| !is_const(i as usize))
                .map(|&i| self.insts[i as usize].pure)
                .collect::<Vec<bool>>()
                .windows(2)
                .all(|w| w[0] || !w[1]),
            "every pure instruction precedes every impure one"
        );
        order
    }

    fn regions(&self, order: &[u32], prolog_ops: usize) -> (Vec<u32>, Vec<Region>) {
        use rsdag_graph::node::ReduceOp;
        let plain_of: Vec<bool> = (self.insts.iter())
            .map(|inst| match inst.kind {
                Kind::Call { .. }
                | Kind::CallProlog { .. }
                | Kind::Gemv { .. }
                | Kind::Gemm { .. }
                | Kind::Sums { .. }
                | Kind::Reduce(ReduceOp::Min | ReduceOp::Max) => false,
                _ => inst.n_out == 1,
            })
            .collect();
        let const_of: Vec<bool> = (self.insts.iter())
            .map(|inst| matches!(inst.kind, Kind::Const(_)))
            .collect();
        let plain = |i: u32| plain_of[i as usize];
        let is_const = |i: u32| const_of[i as usize];
        let mut out = Vec::with_capacity(order.len());
        let mut regions = Vec::new();
        let mut position_in_run = vec![u32::MAX; self.insts.len()];
        let mut parent: Vec<u32> = Vec::new();
        fn root(parent: &mut [u32], mut a: u32) -> u32 {
            while parent[a as usize] != a {
                parent[a as usize] = parent[parent[a as usize] as usize];
                a = parent[a as usize];
            }
            a
        }
        let mut k = 0;
        while k < order.len() {
            let end = if k < prolog_ops {
                prolog_ops
            } else {
                order.len()
            };
            let mut e = k;
            while e < end && plain(order[e]) {
                e += 1;
            }
            if e == k {
                out.push(order[k]);
                k += 1;
                continue;
            }
            let run = &order[k..e];
            k = e;
            let work = run.iter().filter(|&&i| !is_const(i)).count();
            if work < REGION_MIN_OPS {
                out.extend_from_slice(run);
                continue;
            }
            parent.clear();
            parent.extend(0..run.len() as u32);
            for (p, &i) in run.iter().enumerate() {
                position_in_run[i as usize] = p as u32;
            }
            for (p, &i) in run.iter().enumerate() {
                if is_const(i) {
                    continue;
                }
                for r in self.ins(i as usize) {
                    if let Ref::Value(j, _) = *r {
                        let q = position_in_run[j as usize];
                        if q != u32::MAX && !is_const(j) {
                            let (a, b) = (root(&mut parent, p as u32), root(&mut parent, q));
                            let first_op_stays_root = a.min(b);
                            parent[a.max(b) as usize] = first_op_stays_root;
                        }
                    }
                }
            }
            let mut members: Vec<Vec<u32>> = Vec::new();
            let mut part = vec![u32::MAX; run.len()];
            let at = out.len();
            for (p, &i) in run.iter().enumerate() {
                position_in_run[i as usize] = u32::MAX;
                if is_const(i) {
                    out.push(i);
                    continue;
                }
                let r = root(&mut parent, p as u32) as usize;
                if part[r] == u32::MAX {
                    part[r] = members.len() as u32;
                    members.push(Vec::new());
                }
                members[part[r] as usize].push(i);
            }
            let mut starts = Vec::new();
            let mut size = PIECE_OPS;
            for m in &members {
                if size >= PIECE_OPS {
                    starts.push(out.len() as u32);
                    size = 0;
                }
                out.extend_from_slice(m);
                size += m.len();
            }
            let pieces_run_alongside = starts.len() >= 2;
            if pieces_run_alongside {
                regions.push(Region {
                    starts,
                    hi: out.len() as u32,
                });
            } else {
                out.truncate(at);
                out.extend_from_slice(run);
            }
        }
        debug_assert_eq!(out.len(), order.len());
        (out, regions)
    }

    pub(in crate::tape) fn emit(&self, order: &[u32], split: bool) -> Tape {
        let m = self.insts.len();
        let prolog_ops = if split {
            order
                .iter()
                .position(|&i| !self.insts[i as usize].pure)
                .unwrap_or(m)
        } else {
            0
        };
        let (order, regions) = self.regions(order, prolog_ops);
        let order = &order[..];
        let mut pos = vec![0u32; m];
        for (k, &i) in order.iter().enumerate() {
            pos[i as usize] = k as u32;
        }
        debug_assert!(
            order.iter().enumerate().all(|(k, &i)| {
                self.ins(i as usize).iter().all(|r| match *r {
                    Ref::Value(j, _) => (pos[j as usize] as usize) < k,
                    Ref::Input(_) => true,
                })
            }),
            "the regions keep a topological order"
        );
        let mut last = vec![0u32; m];
        let mut pinned = vec![false; m];
        for i in 0..m {
            for r in self.ins(i) {
                if let Ref::Value(j, _) = *r {
                    last[j as usize] = last[j as usize].max(pos[i]);
                }
            }
        }
        for r in &self.roots {
            if let Ref::Value(j, _) = *r {
                pinned[j as usize] = true;
                last[j as usize] = u32::MAX;
            }
        }
        if split {
            for i in 0..m {
                if (pos[i] as usize) < prolog_ops
                    && last[i] as usize >= prolog_ops
                    && self.placeholder != Some(i as u32)
                {
                    pinned[i] = true;
                    last[i] = u32::MAX;
                }
            }
        }
        let mut state_base = vec![u32::MAX; m];
        let mut next: u32 = 0;
        match &self.state {
            Some((at, len)) => {
                for i in 0..m {
                    if at[i] != u32::MAX {
                        assert!(
                            (pos[i] as usize) < prolog_ops,
                            "a kept state value is the prolog's"
                        );
                        (state_base[i], pinned[i], last[i]) = (at[i], true, u32::MAX);
                    } else {
                        assert!(
                            !(pinned[i] && (pos[i] as usize) < prolog_ops && split),
                            "the main phase reads a value the kept state does not hold"
                        );
                    }
                }
                next = *len;
            }
            None => {
                for &i in &order[..prolog_ops] {
                    if pinned[i as usize] {
                        state_base[i as usize] = next;
                        next += self.insts[i as usize].n_out;
                    }
                }
            }
        }
        let state_len = next as usize;
        debug_assert!(
            (state_base.iter()).all(|&s| s == u32::MAX || s < state_len as u32),
            "the state is one block at the start of the work array"
        );
        let mut reserved_in_kernel_run = vec![u32::MAX; m];
        for &i in order {
            let inst = &self.insts[i as usize];
            let runs: Vec<usize> = match inst.kind {
                Kind::Gemv {
                    m: rows,
                    n,
                    ref acc,
                } => {
                    let mut r = vec![(rows * n) as usize, n as usize];
                    if acc.is_some() {
                        r.push(rows as usize);
                    }
                    r
                }
                Kind::Gemm {
                    m: rows,
                    k,
                    n,
                    ref acc,
                } => {
                    let mut r = vec![(rows * k) as usize, (n * k) as usize];
                    if acc.is_some() {
                        r.push((rows * n) as usize);
                    }
                    r
                }
                _ => continue,
            };
            let ins = self.ins(i as usize);
            let mut at = 0usize;
            for len in runs {
                let operand = &ins[at..at + len];
                at += len;
                let mut s = 0usize;
                while s < operand.len() {
                    let placeable = |r: &Ref| match *r {
                        Ref::Value(j, 0) => {
                            self.insts[j as usize].n_out == 1
                                && reserved_in_kernel_run[j as usize] == u32::MAX
                                && state_base[j as usize] == u32::MAX
                        }
                        _ => false,
                    };
                    if !placeable(&operand[s]) {
                        s += 1;
                        continue;
                    }
                    let mut e = s;
                    while e < operand.len() && placeable(&operand[e]) {
                        e += 1;
                    }
                    if e - s >= PLACE_MIN_RUN {
                        for r in &operand[s..e] {
                            if let Ref::Value(j, _) = *r {
                                reserved_in_kernel_run[j as usize] = next;
                                next += 1;
                            }
                        }
                    }
                    s = e;
                }
            }
        }
        let mut piece_of = vec![u32::MAX; m];
        for (p, k) in regions
            .iter()
            .flat_map(|r| (0..r.starts.len()).map(move |p| r.piece(p)))
            .enumerate()
            .flat_map(|(p, ks)| ks.map(move |k| (p, k)))
        {
            piece_of[order[k] as usize] = p as u32;
        }
        let mut alloc = SlotAlloc::new(next);
        let mut pool = PoolWriter::default();
        let mut base = vec![u32::MAX; m];
        let mut ops: Vec<Op> = Vec::with_capacity(m);
        let mut dst: Vec<u32> = Vec::with_capacity(m);
        let mut n_selects = 0usize;
        let slot_of = |r: Ref, base: &[u32]| -> u32 {
            match r {
                Ref::Value(j, k) => base[j as usize] + k,
                Ref::Input(k) => k | INPUT,
            }
        };
        let mut operand_slots_before_freeing: Vec<u32> = Vec::new();
        let mut dying: Vec<u32> = Vec::new();
        let n_out_of: Vec<u32> = self.insts.iter().map(|inst| inst.n_out).collect();
        for (k, &i) in order.iter().enumerate() {
            let inst = &self.insts[i as usize];
            let is_call = matches!(inst.kind, Kind::Call { .. } | Kind::CallProlog { .. });
            if !is_call {
                alloc.flush_call_blocks();
            }
            alloc.enter_piece(piece_of[i as usize]);
            let ins = self.ins(i as usize);
            operand_slots_before_freeing.clear();
            operand_slots_before_freeing.extend(ins.iter().map(|&r| slot_of(r, &base)));
            dying.clear();
            dying.extend(ins.iter().filter_map(|r| match *r {
                Ref::Value(j, _)
                    if last[j as usize] == k as u32
                        && !pinned[j as usize]
                        && reserved_in_kernel_run[j as usize] == u32::MAX =>
                {
                    Some(j)
                }
                _ => None,
            }));
            dying.sort_unstable();
            dying.dedup();
            if inst.n_out == 1 {
                alloc.free_dying(&dying, &base, &n_out_of, &piece_of, is_call);
            }
            let d = if state_base[i as usize] != u32::MAX {
                state_base[i as usize]
            } else if inst.n_out == 1 && reserved_in_kernel_run[i as usize] != u32::MAX {
                reserved_in_kernel_run[i as usize]
            } else if inst.n_out == 1 {
                alloc.alloc_scalar()
            } else {
                alloc.alloc_block(inst.n_out)
            };
            if inst.n_out != 1 {
                alloc.free_dying(&dying, &base, &n_out_of, &piece_of, is_call);
            }
            base[i as usize] = d;
            let o = &operand_slots_before_freeing;
            let op = match inst.kind {
                Kind::Const(v) => Op::Const(v),
                Kind::Add => Op::Add(o[0], o[1]),
                Kind::Mul => Op::Mul(o[0], o[1]),
                Kind::MulAdd => Op::MulAdd(o[0], o[1], o[2]),
                Kind::Sub => Op::Sub(o[0], o[1]),
                Kind::Div => Op::Div(o[0], o[1]),
                Kind::Neg => Op::Neg(o[0]),
                Kind::Powi(n) => Op::Powi(o[0], n),
                Kind::Unary(op) => Op::Unary(op, o[0]),
                Kind::Binary(op) => Op::Binary(op, o[0], o[1]),
                Kind::Cmp(op) => Op::Cmp(op, o[0], o[1]),
                Kind::Select => {
                    n_selects += 1;
                    Op::Select(o[0], o[1], o[2])
                }
                Kind::Reduce(op) => Op::Reduce(op, pool.gather(o), o.len() as u32),
                Kind::Dot(n) => Op::Dot(pool.gather(o), n),
                Kind::Call {
                    bundle,
                    n_groups,
                    n_args,
                    ref reads,
                    ref own,
                    stateful,
                    ..
                } => {
                    let (args, state) = split_state(o, stateful);
                    let start = pool.columns(own, args);
                    let (n_in, reads) = match reads {
                        None => (n_args, ALL_ARGS),
                        Some(r) => {
                            let at = pool.pool.len() as u32;
                            pool.pool.extend_from_slice(r);
                            (r.len() as u32, at)
                        }
                    };
                    Op::Call {
                        bundle,
                        start,
                        n_groups,
                        n_args,
                        n_in,
                        reads,
                        n_out: inst.n_out / n_groups,
                        state,
                    }
                }
                Kind::CallProlog {
                    bundle,
                    n_groups,
                    n_pure,
                    ref own,
                } => Op::CallProlog {
                    bundle,
                    start: pool.columns(own, o),
                    n_groups,
                    n_pure,
                },
                Kind::Gemv {
                    m: rows,
                    n,
                    ref acc,
                } => {
                    let (a, x, acc) = pool.product(
                        o,
                        (rows * n) as usize,
                        n as usize,
                        rows as usize,
                        acc.as_deref(),
                    );
                    Op::Gemv {
                        a,
                        x,
                        m: rows,
                        n,
                        acc,
                    }
                }
                Kind::Gemm {
                    m: rows,
                    k,
                    n,
                    ref acc,
                } => {
                    let (a, b, acc) = pool.product(
                        o,
                        (rows * k) as usize,
                        (n * k) as usize,
                        (rows * n) as usize,
                        acc.as_deref(),
                    );
                    Op::Gemm {
                        a,
                        b,
                        m: rows,
                        k,
                        n,
                        acc,
                    }
                }
                Kind::Sums { ref starts } => {
                    let start = pool.pool.len() as u32;
                    pool.pool.extend_from_slice(o);
                    let counts = pool.pool.len() as u32;
                    pool.pool.extend_from_slice(starts);
                    Op::Sums {
                        start,
                        counts,
                        n: inst.n_out,
                    }
                }
            };
            ops.push(op);
            dst.push(d);
        }
        let outputs: Vec<u32> = self.roots.iter().map(|&r| slot_of(r, &base)).collect();
        let lent = self.bundles.iter().map(|b| b.work_len()).max().unwrap_or(0);
        let stages = plan_stages(&ops, &dst, &pool.pool, &self.bundles, prolog_ops);
        let call_contiguous = compute_call_contiguous(&ops, &pool.pool);
        let effective_prolog_ops =
            effective_ops_slice(&ops[..prolog_ops], &pool.pool, &self.bundles);
        let effective_main_ops = effective_ops_slice(&ops[prolog_ops..], &pool.pool, &self.bundles);
        Tape {
            interp: Interp::new(
                &ops,
                &dst,
                &pool.pool,
                &outputs,
                alloc.next as usize,
                prolog_ops,
            ),
            stages,
            regions,
            call_contiguous,
            effective_prolog_ops,
            effective_main_ops,
            lent,
            ops,
            n_selects,
            arg_pool: pool.pool,
            outputs,
            n_work: alloc.next as usize,
            max_args: pool.max_args,
            bundles: self.bundles.clone(),
            prolog_ops,
            state_len,
            n_inputs: 0,
        }
    }
}

impl Tape {
    // https://github.com/milanofthe/rsdag/issues/241
    pub(in crate::tape) fn lift(&self) -> Program {
        let m = self.ops.len();
        let mut op_holding_slot = vec![u32::MAX; self.n_work];
        let value = |k: u32, op_holding_slot: &[u32]| -> Ref {
            match input_index(k) {
                Some(j) => Ref::Input(j),
                None => {
                    let j = op_holding_slot[k as usize];
                    Ref::Value(j, k - self.dst(j as usize))
                }
            }
        };
        let placeholder_after_stream = Ref::Value(m as u32, 0);
        let mut uses_placeholder = false;
        let mut insts: Vec<Inst> = Vec::with_capacity(m + 1);
        let mut pool: Vec<Ref> = Vec::with_capacity(self.arg_pool.len() + 2 * m);
        for i in 0..m {
            let start = pool.len();
            self.for_each_operand(i, |k| pool.push(value(k, &op_holding_slot)));
            let width = self.width(i);
            let codes = |acc: Option<Accum>| acc.map(|a| self.pool(a.codes, width).to_vec());
            let kind = match self.ops[i] {
                Op::Const(v) => Kind::Const(v),
                Op::Add(..) => Kind::Add,
                Op::Mul(..) => Kind::Mul,
                Op::MulAdd(..) => Kind::MulAdd,
                Op::Sub(..) => Kind::Sub,
                Op::Div(..) => Kind::Div,
                Op::Neg(_) => Kind::Neg,
                Op::Powi(_, n) => Kind::Powi(n),
                Op::Unary(op, _) => Kind::Unary(op),
                Op::Binary(op, ..) => Kind::Binary(op),
                Op::Cmp(op, ..) => Kind::Cmp(op),
                Op::Select(..) => Kind::Select,
                Op::Reduce(op, ..) => Kind::Reduce(op),
                Op::Dot(_, n) => Kind::Dot(n),
                Op::Call {
                    bundle,
                    start,
                    n_groups,
                    n_args,
                    n_in,
                    reads,
                    state,
                    ..
                } => Kind::Call {
                    bundle,
                    func: NO_FUNC,
                    n_groups,
                    n_args,
                    reads: (reads != ALL_ARGS).then(|| self.pool(reads, n_in).into()),
                    own: self.operands(start, n_groups, n_in).own.into(),
                    stateful: state != NO_STATE,
                },
                Op::CallProlog {
                    bundle,
                    start,
                    n_groups,
                    n_pure,
                    ..
                } => Kind::CallProlog {
                    bundle,
                    n_groups,
                    n_pure,
                    own: self.operands(start, n_groups, n_pure).own.into(),
                },
                Op::Gemv {
                    m: rows, n, acc, ..
                } => Kind::Gemv {
                    m: rows,
                    n,
                    acc: codes(acc),
                },
                Op::Gemm {
                    m: rows, k, n, acc, ..
                } => Kind::Gemm {
                    m: rows,
                    k,
                    n,
                    acc: codes(acc),
                },
                Op::Sums { counts, n, .. } => Kind::Sums {
                    starts: self.pool(counts, n + 1).into(),
                },
            };
            if let Op::Gemv { acc: Some(a), .. } | Op::Gemm { acc: Some(a), .. } = self.ops[i] {
                if a.c.is_none() {
                    pool.extend(std::iter::repeat_n(
                        placeholder_after_stream,
                        width as usize,
                    ));
                }
                let entries = pool.len() - width as usize;
                for (j, &code) in self.pool(a.codes, width).iter().enumerate() {
                    if !Fold(code).reads_operand() {
                        pool[entries + j] = placeholder_after_stream;
                        uses_placeholder = true;
                    }
                }
            }
            insts.push(Inst {
                kind,
                ins: (start as u32, (pool.len() - start) as u32),
                n_out: width,
                pure: i < self.prolog_ops,
            });
            let d = self.dst(i);
            op_holding_slot[d as usize..(d + width) as usize].fill(i as u32);
        }
        if uses_placeholder {
            insts.push(Inst {
                kind: Kind::Const(f64::NAN),
                ins: (pool.len() as u32, 0),
                n_out: 1,
                pure: true,
            });
        }
        Program {
            insts,
            pool,
            bundles: self.bundles.clone(),
            roots: self
                .outputs
                .iter()
                .map(|&k| value(k, &op_holding_slot))
                .collect(),
            placeholder: uses_placeholder.then_some(m as u32),
            state: None,
        }
    }
}

// https://github.com/milanofthe/rsdag/issues/241
#[derive(Default)]
struct Ready {
    buckets: [Vec<Vec<u32>>; 2],
    empty_above: [usize; 2],
    len: usize,
}

impl Ready {
    fn push(&mut self, pure: bool, kills: u32, i: u32) {
        let (p, k) = (pure as usize, kills as usize);
        let level = &mut self.buckets[p];
        if level.len() <= k {
            level.resize_with(k + 1, Vec::new);
        }
        level[k].push(i);
        self.empty_above[p] = self.empty_above[p].max(k);
        self.len += 1;
    }

    fn best(&mut self) -> Option<(usize, usize)> {
        if self.len == 0 {
            return None;
        }
        for p in [1, 0] {
            let level = &self.buckets[p];
            let hi = &mut self.empty_above[p];
            while *hi > 0 && level.get(*hi).is_none_or(Vec::is_empty) {
                *hi -= 1;
            }
            if level.get(*hi).is_some_and(|b| !b.is_empty()) {
                return Some((p, *hi));
            }
        }
        None
    }

    fn pop(&mut self) -> Option<(bool, u32, u32)> {
        let (p, k) = self.best()?;
        let i = self.buckets[p][k].pop()?;
        self.len -= 1;
        Some((p == 1, k as u32, i))
    }

    fn peek_same(&self, pure: bool, kills: u32) -> Option<u32> {
        self.buckets[pure as usize]
            .get(kills as usize)?
            .last()
            .copied()
    }

    fn swap_top(&mut self, pure: bool, kills: u32, i: u32) {
        let b = &mut self.buckets[pure as usize][kills as usize];
        let top = b.len() - 1;
        b[top] = i;
    }
}
