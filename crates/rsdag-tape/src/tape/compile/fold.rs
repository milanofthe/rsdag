//! Pass 3: fold single-use `Add`, `Sub`, and `Neg` consumers of product
//! kernels (`Gemv`, `Gemm`) into the kernel's accumulator codes.

use rustc_hash::FxHashMap as HashMap;

use super::{Kind, Program, Ref};
use crate::tape::topo::Topo;
use crate::tape::Fold;

fn through_folded_consumers(alias: &HashMap<u32, Ref>, mut r: Ref) -> Ref {
    while let Ref::Value(i, _) = r {
        match alias.get(&i) {
            Some(&to) => r = to,
            None => break,
        }
    }
    r
}

impl Program {
    fn fold_hints(&self, uses: &HashMap<(u32, u32), (u32, u32)>) -> Vec<(u32, u32)> {
        let mut hints: Vec<(u32, u32)> = Vec::new();
        for (&(k, c), &(count, j)) in uses {
            if count != 1 || j == u32::MAX {
                continue;
            }
            let this = Ref::Value(k, c);
            let ins = self.ins(j as usize);
            let other = match self.insts[j as usize].kind {
                Kind::Sub if ins[1] == this => ins[0],
                Kind::Add if ins[0] == this => ins[1],
                Kind::Add => ins[0],
                _ => continue,
            };
            if let Ref::Value(x, _) = other {
                let reads_kernel = |r: &Ref| matches!(*r, Ref::Value(y, _) if y == k);
                let is_or_reads_kernel_output =
                    x == k || self.ins(x as usize).iter().any(reads_kernel);
                if !is_or_reads_kernel_output {
                    hints.push((x, k));
                }
            }
        }
        hints.sort_unstable();
        hints.dedup();
        hints
    }

    pub(super) fn fuse_accumulators(&mut self, pure_inputs: Option<&[bool]>) {
        let m = self.insts.len();
        let kernels: Vec<usize> = (0..m)
            .filter(|&i| {
                matches!(
                    self.insts[i].kind,
                    Kind::Gemv { acc: None, .. } | Kind::Gemm { acc: None, .. }
                )
            })
            .collect();
        if kernels.is_empty() {
            return;
        }
        let mut is_kernel: Vec<bool> = (self.insts.iter())
            .map(|inst| matches!(inst.kind, Kind::Gemv { .. } | Kind::Gemm { .. }))
            .collect();
        let mut uses: HashMap<(u32, u32), (u32, u32)> = HashMap::default();
        for j in 0..m {
            for r in self.ins(j) {
                if let Ref::Value(i, c) = *r {
                    if is_kernel[i as usize] {
                        let e = uses.entry((i, c)).or_insert((0, j as u32));
                        e.0 += 1;
                        e.1 = j as u32;
                    }
                }
            }
        }
        for r in &self.roots {
            if let Ref::Value(i, c) = *r {
                uses.entry((i, c)).or_insert((0, u32::MAX)).0 += 2;
            }
        }
        let input_pure =
            |k: u32| pure_inputs.is_some_and(|p| p.get(k as usize).copied().unwrap_or(true));
        let mut alias: HashMap<u32, Ref> = HashMap::default();
        let mut dead = vec![false; m];
        let mut topo: Option<Topo> = None;
        let mut unread_placeholder: Option<Ref> = None;
        for &k in &kernels {
            let n_out = self.insts[k].n_out;
            let kernel_pure = self.insts[k].pure;
            let mut codes: Vec<u32> = vec![Fold::PLAIN.0; n_out as usize];
            let placeholder = *unread_placeholder.get_or_insert_with(|| {
                let idx = self.push(Kind::Const(f64::NAN), [], 1, true);
                dead.push(false);
                is_kernel.push(false);
                self.placeholder = Some(idx);
                Ref::Value(idx, 0)
            });
            let mut accs: Vec<Ref> = vec![placeholder; n_out as usize];
            let mut fused_output_consumer: Vec<(u32, u32)> = Vec::new();
            let mut taken_accumulators: Vec<u32> = Vec::new();
            let mut read_as_self_accumulator = vec![false; n_out as usize];
            for c in 0..n_out {
                let Some(&(count, j)) = uses.get(&(k as u32, c)) else {
                    continue;
                };
                let single_live_consumer = count == 1 && !dead[j as usize];
                if !single_live_consumer || read_as_self_accumulator[c as usize] {
                    continue;
                }
                let this = Ref::Value(k as u32, c);
                let ins = self.ins(j as usize);
                let (code, acc) = match self.insts[j as usize].kind {
                    Kind::Sub if ins[1] == this => (Fold::SUB.0, ins[0]),
                    Kind::Neg => (Fold::NEG.0, placeholder),
                    Kind::Add => (Fold::ADD.0, if ins[0] == this { ins[1] } else { ins[0] }),
                    _ => continue,
                };
                let acc = through_folded_consumers(&alias, acc);
                let (code, acc) = match acc {
                    Ref::Value(i, c2) if i as usize == k && code != Fold::NEG.0 => {
                        let other_output_stays_plain =
                            c2 != c && codes[c2 as usize] == Fold::PLAIN.0;
                        if !other_output_stays_plain {
                            continue;
                        }
                        read_as_self_accumulator[c2 as usize] = true;
                        (code | Fold::SELF | (c2 << Fold::SELF_SHIFT), placeholder)
                    }
                    Ref::Value(i, _) if code != Fold::NEG.0 => {
                        if kernel_pure && !self.insts[i as usize].pure {
                            continue;
                        }
                        let lowering_order_puts_acc_first = (i as usize) < k;
                        let acc_independent_of_kernel = match topo.as_mut() {
                            Some(t) => t.read(self, k as u32, i),
                            None if lowering_order_puts_acc_first => true,
                            None => {
                                let hints = self.fold_hints(&uses);
                                topo.insert(Topo::new(
                                    self,
                                    &is_kernel,
                                    &hints,
                                    k as u32,
                                    &taken_accumulators,
                                ))
                                .read(self, k as u32, i)
                            }
                        };
                        if !acc_independent_of_kernel {
                            continue;
                        }
                        taken_accumulators.push(i);
                        (code, acc)
                    }
                    Ref::Input(i) if code != Fold::NEG.0 => {
                        if kernel_pure && !input_pure(i) {
                            continue;
                        }
                        (code, acc)
                    }
                    _ => (code, placeholder),
                };
                codes[c as usize] = code;
                accs[c as usize] = acc;
                fused_output_consumer.push((c, j));
            }
            if fused_output_consumer.is_empty() {
                continue;
            }
            let start = self.pool.len() as u32;
            let old: Vec<Ref> = self.ins(k).to_vec();
            let len = old.len() as u32 + n_out;
            self.pool.extend(old);
            self.pool.extend(accs);
            let inst = &mut self.insts[k];
            inst.ins = (start, len);
            match &mut inst.kind {
                Kind::Gemv { acc, .. } | Kind::Gemm { acc, .. } => *acc = Some(codes),
                _ => unreachable!(),
            }
            for (c, j) in fused_output_consumer {
                dead[j as usize] = true;
                alias.insert(j, Ref::Value(k as u32, c));
            }
        }
        if alias.is_empty() {
            return;
        }
        self.compact(&dead, |r| through_folded_consumers(&alias, r));
    }
}
