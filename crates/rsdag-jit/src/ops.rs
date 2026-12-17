//! What the emitter asks of the tape's ops beyond what the tape states:
//! which of them the ISA runs inline and which call a host routine, and
//! when the value a slot holds dies.

use rsdag_graph::node::{ReduceOp, UnaryOp};
use rsdag_tape::tape::{input_index, Op};
use rsdag_tape::Tape;
use rustc_hash::FxHashMap;

use crate::constants::{HOST_PRODUCT_MIN_ROWS, INLINE_MINMAX_MAX_TERMS, POWI_INLINE_MAX_EXPONENT};
use crate::isa::Isa;

pub(crate) fn powi_inline(n: i32) -> Option<std::num::NonZeroU32> {
    std::num::NonZeroU32::new(n.unsigned_abs()).filter(|e| e.get() <= POWI_INLINE_MAX_EXPONENT)
}

pub(crate) fn inline_product(op: &Op) -> bool {
    matches!(*op, Op::Gemv { m, .. } | Op::Gemm { m, .. } if m < HOST_PRODUCT_MIN_ROWS)
}

pub(crate) fn minmax_inline<I: Isa>(op: &Op) -> bool {
    matches!(*op, Op::Reduce(ReduceOp::Min | ReduceOp::Max, _, len)
        if I::MINMAX && len > 0 && len as usize <= INLINE_MINMAX_MAX_TERMS)
}

pub(crate) fn routine<I: Isa>(op: &Op) -> Option<*const ()> {
    if minmax_inline::<I>(op) || inline_product(op) {
        return None;
    }
    Some(match *op {
        Op::Unary(op, _) => match op {
            UnaryOp::Sqrt | UnaryOp::Abs | UnaryOp::Sign => return None,
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Trunc if I::round_inline() => return None,
            UnaryOp::Exp | UnaryOp::Ln => return None,
            _ if I::LANES > 1 => crate::host::h_unary_lanes as *const (),
            _ => crate::host::unary_addr(op).0,
        },
        Op::Binary(..) if I::LANES > 1 => crate::host::h_binary_lanes as *const (),
        Op::Binary(..) => crate::host::h_binary as *const (),
        Op::Powi(_, n) if powi_inline(n).is_none() => {
            if I::LANES > 1 {
                crate::host::h_powi_lanes as *const ()
            } else {
                crate::host::h_powi as *const ()
            }
        }
        Op::Reduce(ReduceOp::Min | ReduceOp::Max, ..) if I::LANES > 1 => {
            crate::host::h_reduce_lanes as *const ()
        }
        Op::Reduce(ReduceOp::Min | ReduceOp::Max, ..) => crate::host::h_reduce as *const (),
        Op::Call { .. } | Op::CallProlog { .. } => crate::host::h_call as *const (),
        Op::Gemv { .. } | Op::Gemm { .. } => crate::host::h_kernel as *const (),
        Op::Sums { .. } => crate::host::h_sums as *const (),
        _ => return None,
    })
}

#[derive(Clone, Copy)]
pub(crate) enum Trig {
    Pair(usize),
    Saved(usize),
}

pub(crate) struct Liveness {
    pub(crate) trig: FxHashMap<u32, Trig>,
    reads: Vec<u32>,
    read_start: Vec<u32>,
    writes: Vec<u32>,
    write_start: Vec<u32>,
    stores: Vec<u32>,
    store_start: Vec<u32>,
}

impl Liveness {
    pub(crate) fn new(
        tape: &Tape,
        live: &[u32],
        n_out: usize,
    ) -> (Liveness, Vec<std::ops::Range<usize>>) {
        let n_work = tape.n_slots();
        let csr = |len: usize, each: &dyn Fn(&mut dyn FnMut(u32, u32))| -> (Vec<u32>, Vec<u32>) {
            let (at, start) = rsdag_tape::tape::csr(len, each);
            debug_assert!(
                (0..len).all(|s| at[start[s] as usize..start[s + 1] as usize].is_sorted()),
                "positions per slot in tape order"
            );
            (at, start)
        };
        let (writes, write_start) = csr(n_work, &|f| {
            for i in 0..tape.n_ops() {
                let d = tape.dst(i);
                (d..d + tape.width(i)).for_each(|s| f(s, i as u32));
            }
        });

        let final_register_write = |slot: u32| {
            if input_index(slot).is_some() {
                return None;
            }
            let s = slot as usize;
            let defs = &writes[write_start[s] as usize..write_start[s + 1] as usize];
            let &i = defs.last()?;
            if (i as usize) < tape.prolog_len() {
                return None;
            }
            match tape.ops()[i as usize] {
                Op::Call { .. }
                | Op::CallProlog { .. }
                | Op::Gemv { .. }
                | Op::Gemm { .. }
                | Op::Sums { .. } => None,
                _ => Some(i),
            }
        };
        let mut direct = Vec::with_capacity(n_out);
        let mut deferred: Vec<std::ops::Range<usize>> = Vec::new();
        let mut kept = live.to_vec();
        kept.extend_from_slice(&tape.outputs()[n_out..]);
        for (k, &slot) in tape.outputs()[..n_out].iter().enumerate() {
            if let Some(i) = final_register_write(slot) {
                direct.push((i, u32::try_from(k).expect("output index")));
                continue;
            }
            kept.push(slot);
            match deferred.last_mut() {
                Some(span) if span.end == k => span.end += 1,
                _ => deferred.push(k..k + 1),
            }
        }
        let (stores, store_start) = csr(tape.n_ops(), &|f| {
            for &(i, k) in &direct {
                f(i, k);
            }
        });
        let (reads, read_start) = csr(n_work, &|f| {
            for i in 0..tape.n_ops() {
                tape.for_each_operand(i, |k| {
                    if input_index(k).is_none() {
                        f(k, i as u32)
                    }
                });
            }
            for &s in &kept {
                if input_index(s).is_some() {
                    continue;
                }
                f(s, u32::MAX);
            }
        });
        (
            Liveness {
                trig: FxHashMap::default(),
                reads,
                read_start,
                writes,
                write_start,
                stores,
                store_start,
            },
            deferred,
        )
    }

    pub(crate) fn pair_trig(&mut self, tape: &Tape, cuts: &[usize], next: &mut usize) {
        let mut pending = FxHashMap::default();
        for (i, &op) in tape.ops().iter().enumerate() {
            let Op::Unary(kind @ (UnaryOp::Sin | UnaryOp::Cos), arg) = op else {
                continue;
            };
            let pos = i as u32;
            if let Some((j, other)) = pending.remove(&arg) {
                let same_phase = (j < tape.prolog_len()) == (i < tape.prolog_len());
                let same_piece =
                    cuts.partition_point(|&c| c <= j) == cuts.partition_point(|&c| c <= i);
                if kind != other
                    && same_phase
                    && same_piece
                    && (input_index(arg).is_some() || self.death(arg, j as u32, false) >= pos)
                {
                    self.trig.insert(j as u32, Trig::Pair(*next));
                    self.trig.insert(pos, Trig::Saved(*next));
                    *next += 1;
                    continue;
                }
            }
            pending.insert(arg, (i, kind));
        }
    }

    pub(crate) fn stores(&self, pos: u32) -> &[u32] {
        let i = pos as usize;
        &self.stores[self.store_start[i] as usize..self.store_start[i + 1] as usize]
    }

    pub(crate) fn next_read(&self, s: u32, pos: u32) -> u32 {
        let s = s as usize;
        let reads = &self.reads[self.read_start[s] as usize..self.read_start[s + 1] as usize];
        reads
            .get(reads.partition_point(|&r| r < pos))
            .copied()
            .unwrap_or(u32::MAX)
    }

    pub(crate) fn death(&self, s: u32, pos: u32, def: bool) -> u32 {
        let s = s as usize;
        let reads = &self.reads[self.read_start[s] as usize..self.read_start[s + 1] as usize];
        let writes = &self.writes[self.write_start[s] as usize..self.write_start[s + 1] as usize];
        let first_read = if def { pos + 1 } else { pos };
        let overwriting_op_reads_first = writes
            .get(writes.partition_point(|&w| w < first_read))
            .copied()
            .unwrap_or(u32::MAX);
        let from = reads.partition_point(|&r| r < first_read);
        let to = reads.partition_point(|&r| r <= overwriting_op_reads_first);
        if to > from {
            reads[to - 1]
        } else {
            pos
        }
    }
}
