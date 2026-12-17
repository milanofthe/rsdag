//! Calls as every executor runs them: the tape interpreter and the native
//! code's host routine hand a call's description to [`run_call`], and a
//! stage of independent calls to [`run_stage`], so gathering, phases,
//! batches and stages have one implementation.
//!
//! A call works in the slots of its program's work buffer (its operands,
//! outputs and instance states) and in the scratch its bundle works in.
//! Its arguments are gathered group-major, a block of instances at a time
//! into scratch of the thread that runs the block
//! ([`CALL_BLOCK_VALUES`]), so a
//! call of many instances keeps no argument row per instance. Native code
//! that gathers the arguments of a small call itself puts them in the
//! gather area of the work buffer, at an offset of its own choice.
//!
//! A stateful call's states are a block of the slots ([`state_block`]): a
//! row per instance, then the row each instance reads. Instances whose pure
//! arguments are the same, bit for bit, read one row: the prolog computes
//! it once and the main phases share it, so a circuit of many instances of
//! one model card and geometry keeps one state per kind of device in its
//! caches instead of one per instance. The results are those of every
//! instance on its own row: a prolog is a function of the pure arguments.
//! Where every instance reads one operand (a model card bound to all of
//! them) the values are the same by construction: a call names such an
//! operand once ([`Operands`]), the rows are found on the other arguments
//! alone, and only an instance that computes its row gathers its
//! arguments.

use std::hash::Hasher;

use rustc_hash::{FxHashMap as HashMap, FxHasher};

use super::body::{Bundle, Instances, Rows, RuntimeBundle};
use super::input_index;
use crate::constants::CALL_BLOCK_VALUES;
use rsdag_graph::extern_fn::ExternBundle;

/// Which entry of its bundle a call runs, in the order a body's phases
/// run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// The instances' states from their pure arguments.
    Prolog,
    /// The main phase over the instances' states.
    Main,
    /// Everything, per instance.
    Whole,
}

/// Slots of the state block of a stateful call over `n_groups` instances of
/// `state_len` state values: a row per instance, then each instance's row
/// (see the module docs).
pub fn state_block(n_groups: u32, state_len: u32) -> u32 {
    n_groups * (state_len + 1)
}

/// The operands of the instances of a call, `n_in` each, in columns: a
/// column in `own` (ascending) has an operand per instance, instance-major
/// in `rows`, and every other column has one operand that all instances
/// read, in `shared` in column order.
#[derive(Clone, Copy, Debug)]
pub struct Operands<'a, T = u32> {
    pub own: &'a [u32],
    pub shared: &'a [T],
    pub rows: &'a [T],
}

impl<'a, T: Copy + PartialEq> Operands<'a, T> {
    /// Operands per instance.
    pub fn n_in(&self) -> usize {
        self.own.len() + self.shared.len()
    }

    /// The operand of instance `g` at column `j`.
    pub fn at(&self, g: usize, j: usize) -> T {
        match self.own.binary_search(&(j as u32)) {
            Ok(k) => self.rows[g * self.own.len() + k],
            Err(own_before) => self.shared[j - own_before],
        }
    }

    /// The operands of instance `g` at the columns in `own`.
    pub fn own_row(&self, g: usize) -> &'a [T] {
        let n = self.own.len();
        &self.rows[g * n..(g + 1) * n]
    }

    /// The operands of instance `g` in column order.
    pub fn row(self, g: usize) -> impl Iterator<Item = T> + 'a
    where
        T: 'a,
    {
        (0..self.n_in()).map(move |j| self.at(g, j))
    }

    /// The columns that are not in `own`, ascending, each with its operand.
    pub fn shared_columns(&self) -> impl Iterator<Item = (u32, T)> + 'a {
        let mut own = self.own.iter().copied().peekable();
        let columns = (0..self.n_in() as u32).filter(move |&j| own.next_if_eq(&j).is_none());
        columns.zip(self.shared.iter().copied())
    }

    /// The columns of `n_groups` instances of `n_in` operands, instance
    /// `g` reading `at(g, j)` at column `j`: the columns in which an
    /// instance differs from the first, then the operands as `shared`
    /// followed by `rows`.
    pub fn split(
        n_groups: usize,
        n_in: usize,
        at: impl Fn(usize, usize) -> T,
    ) -> (Vec<u32>, Vec<T>) {
        assert!(n_groups > 0, "a call has an instance");
        let differs = |j: &usize| (1..n_groups).any(|g| at(g, *j) != at(0, *j));
        let own: Vec<u32> = (0..n_in).filter(differs).map(|j| j as u32).collect();
        let mut operands = Vec::with_capacity(n_in - own.len() + n_groups * own.len());
        let mut next_own = own.iter().copied().peekable();
        let shared = (0..n_in as u32).filter(|j| next_own.next_if_eq(j).is_none());
        operands.extend(shared.map(|j| at(0, j as usize)));
        for g in 0..n_groups {
            operands.extend(own.iter().map(|&j| at(g, j as usize)));
        }
        (own, operands)
    }

    /// `operands` as [`split`](Self::split) gave them with `own`.
    pub fn of(own: &'a [u32], operands: &'a [T], n_groups: usize) -> Self {
        let (shared, rows) = operands.split_at(operands.len() - n_groups * own.len());
        Operands { own, shared, rows }
    }
}

/// Where a call's arguments already lie contiguously, requiring no gather.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contiguous {
    /// `inputs[base .. base + n_groups * n_args]`.
    Inputs(usize),
    /// `slots[base .. base + n_groups * n_args]`.
    Slots(usize),
    /// `gather[base .. base + n_groups * n_args]` (pre-gathered by native code).
    Gather(usize),
}

impl<'a> Operands<'a, u32> {
    /// If every instance's operands map 1-to-1 to arguments `0..n_args` and
    /// form one contiguous run of inputs or slots, return that run.
    pub fn contiguous(
        &self,
        n_groups: usize,
        n_args: usize,
        places: Option<&[u32]>,
    ) -> Option<Contiguous> {
        if places.is_some() {
            return None;
        }
        if n_groups == 0 || n_args == 0 {
            return Some(Contiguous::Inputs(0));
        }
        let flat = if n_groups == 1 && self.own.is_empty() && self.shared.len() == n_args {
            self.shared
        } else if self.shared.is_empty() && self.own.len() == n_args {
            self.rows
        } else {
            return None;
        };
        let first = flat[0];
        match input_index(first) {
            Some(base) => flat
                .iter()
                .enumerate()
                .all(|(k, &o)| input_index(o) == Some(base + k as u32))
                .then_some(Contiguous::Inputs(base as usize)),
            None => flat
                .iter()
                .enumerate()
                .all(|(k, &o)| input_index(o).is_none() && o == first + k as u32)
                .then_some(Contiguous::Slots(first as usize)),
        }
    }
}

/// A call over `n_groups` instances of `bundle`.
#[derive(Clone, Copy)]
pub struct Call<'a> {
    pub bundle: &'a Bundle,
    pub phase: Phase,
    pub n_groups: usize,
    /// Arguments per instance: the bundle's, or a prolog's pure ones.
    pub n_args: usize,
    /// Outputs per instance: the bundle's, or a prolog's state block.
    pub n_out: usize,
    /// The operands (a slot, or a tagged input). The instances of a
    /// prolog can differ in the arguments at its own columns only.
    pub operands: Operands<'a>,
    /// Where the arguments already lie contiguously (in inputs, slots or the
    /// gather area), when no gather copy is needed; `None` when the call
    /// gathers its operands from `operands`.
    pub contiguous: Option<Contiguous>,
    /// The argument each of an instance's `n_in` operands is, when an
    /// instance gathers only some (see [`Op::Call`](super::Op::Call));
    /// `None` for all, in order.
    pub places: Option<&'a [u32]>,
    /// Where the outputs and (a main phase) the states are among the slots.
    pub out: usize,
    pub state: usize,
    /// Ops it carries: its instances times its body's.
    pub ops: u64,
}

/// A region of the work buffer the pieces of work of a stage share.
#[derive(Clone, Copy)]
pub struct Shared(*mut f64, usize);

// SAFETY: the pieces of work of a stage access disjoint parts of a region,
// or read the same ones; see `plan_stages`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    pub fn new(region: &mut [f64]) -> Self {
        Shared(region.as_mut_ptr(), region.len())
    }

    /// # Safety
    /// `ptr` holds `len` values, and nothing else accesses them in a way
    /// the calls run over it do not allow (see [`run_call`]).
    pub unsafe fn from_raw(ptr: *mut f64, len: usize) -> Self {
        Shared(ptr, len)
    }

    pub(super) fn ptr(self) -> *mut f64 {
        self.0
    }

    pub(super) fn len(self) -> usize {
        self.1
    }

    #[inline(always)]
    // SAFETY: the caller ensures that `k < self.len()` and no piece of work
    // writes slot `k` while this runs.
    pub(super) unsafe fn get(self, k: usize) -> f64 {
        debug_assert!(k < self.1);
        unsafe { *self.0.add(k) }
    }

    #[inline(always)]
    // SAFETY: the caller ensures that `k < self.len()` and no piece of work
    // writes `k` while another reads it.
    pub(super) unsafe fn set(self, k: usize, v: f64) {
        debug_assert!(k < self.1);
        unsafe { *self.0.add(k) = v }
    }

    // SAFETY: the caller ensures that no piece of work writes `at..at + n` while the
    // slice lives.
    unsafe fn slice<'a>(self, at: usize, n: usize) -> &'a [f64] {
        assert!(at + n <= self.1);
        unsafe { std::slice::from_raw_parts(self.0.add(at), n) }
    }

    #[allow(clippy::mut_from_ref)]
    // SAFETY: the caller ensures that no other piece of work reads or writes
    // `at..at + n` while the slice lives.
    pub(super) unsafe fn slice_mut<'a>(self, at: usize, n: usize) -> &'a mut [f64] {
        assert!(at + n <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), n) }
    }
}

/// Instances `groups` of `c`: their operands gathered into their arguments,
/// then its bundle's phase over them, batched for two or more. `scratch`
/// holds the bundle's [`work_len`](ExternBundle::work_len). A prolog over
/// all its instances first finds the rows they share ([`share_rows`]); a
/// part of one runs on the rows found before.
///
/// # Safety
/// `slots` and `gather` are the program's regions; nothing else accesses
/// the instances' arguments, outputs and states while this runs, and
/// nothing writes what they read.
pub unsafe fn run_call(
    c: &Call,
    slots: Shared,
    gather: Shared,
    inputs: &[f64],
    groups: std::ops::Range<usize>,
    scratch: &mut [f64],
) {
    if c.phase == Phase::Prolog && groups == (0..c.n_groups) {
        unsafe { share_rows(c, slots, gather, inputs) };
    }
    unsafe { run_part(c, slots, gather, inputs, groups, scratch) }
}

/// The row of every instance of the prolog `c`, after its rows: the first
/// instance with its pure arguments, bit for bit (see the module docs),
/// told apart by the arguments it owns; with none, every instance reads
/// the first row.
///
/// # Safety
/// As [`run_call`]; the pure arguments are the operands, or gathered
/// already where the call says so.
pub unsafe fn share_rows(c: &Call, slots: Shared, gather: Shared, inputs: &[f64]) {
    let (n, na) = (c.n_groups, c.n_args);
    let at = c.out + n * c.n_out;
    let rows_out = unsafe { slots.slice_mut(at, n) };
    let own = c.operands.own;
    let n_own = own.len();
    if own.is_empty() {
        rows_out.fill(0.0);
        return;
    }
    let gather_slice = match c.contiguous {
        Some(Contiguous::Gather(base)) => Some(unsafe { gather.slice(base, n * na) }),
        Some(Contiguous::Slots(base)) => Some(unsafe { slots.slice(base, n * na) }),
        _ => None,
    };
    let value = |o: u32| match input_index(o) {
        Some(i) => inputs.get(i as usize).copied().unwrap_or(f64::NAN),
        None => unsafe { slots.get(o as usize) },
    };
    let bits = |g: usize, k: usize| {
        let v = match (c.contiguous, gather_slice) {
            (Some(Contiguous::Gather(_) | Contiguous::Slots(_)), Some(s)) => {
                s[g * na + own[k] as usize]
            }
            (Some(Contiguous::Inputs(base)), _) => inputs
                .get(base + g * na + own[k] as usize)
                .copied()
                .unwrap_or(f64::NAN),
            _ => value(c.operands.rows[g * n_own + k]),
        };
        v.to_bits()
    };
    let hash = |g: usize| {
        let mut h = FxHasher::default();
        (0..n_own).for_each(|k| h.write_u64(bits(g, k)));
        Some(h.finish())
    };
    let same = |a: usize, b: usize| (0..n_own).all(|k| bits(a, k) == bits(b, k));
    find_rows(n, hash, same, |g, row| rows_out[g] = row as f64);
}

pub(crate) fn find_rows(
    n: usize,
    key_hash_or_own_row: impl Fn(usize) -> Option<u64>,
    same_key: impl Fn(usize, usize) -> bool,
    mut set_row: impl FnMut(usize, usize),
) {
    rsdag_graph::scratch::with(|first_with_hash: &mut HashMap<u64, usize>| {
        first_with_hash.clear();
        for g in 0..n {
            let row = match key_hash_or_own_row(g) {
                Some(h) => match first_with_hash.entry(h) {
                    std::collections::hash_map::Entry::Occupied(e) if same_key(*e.get(), g) => {
                        *e.get()
                    }
                    std::collections::hash_map::Entry::Occupied(_) => g,
                    std::collections::hash_map::Entry::Vacant(e) => *e.insert(g),
                },
                None => g,
            };
            set_row(g, row);
        }
    })
}

// SAFETY: the caller upholds the contract of `run_call`, and `share_rows` has
// already run for a prolog.
unsafe fn run_part(
    c: &Call,
    slots: Shared,
    gather: Shared,
    inputs: &[f64],
    groups: std::ops::Range<usize>,
    scratch: &mut [f64],
) {
    let (na, b) = (c.n_args, c.bundle);
    let shape = match c.phase {
        Phase::Prolog => b.state_len(),
        _ => b.n_outputs(),
    };
    assert_eq!(shape, c.n_out, "bundle changed since compile");
    match c.contiguous {
        Some(Contiguous::Gather(at)) => {
            let args = unsafe { gather.slice(at + groups.start * na, groups.len() * na) };
            return unsafe { run_gathered(c, slots, args, groups, scratch) };
        }
        Some(Contiguous::Inputs(at)) if at + groups.end * na <= inputs.len() => {
            let args = &inputs[at + groups.start * na..at + groups.end * na];
            return unsafe { run_gathered(c, slots, args, groups, scratch) };
        }
        Some(Contiguous::Slots(at)) => {
            let args = unsafe { slots.slice(at + groups.start * na, groups.len() * na) };
            return unsafe { run_gathered(c, slots, args, groups, scratch) };
        }
        _ => {}
    }
    let lanes = b.batch_lanes().max(1);
    let block = (CALL_BLOCK_VALUES / (na * lanes).max(1)).max(1) * lanes;
    rsdag_graph::scratch::with_len(block.min(groups.len()) * na, 0.0, |args| {
        for first in groups.clone().step_by(block) {
            let block = first..(first + block).min(groups.end);
            let args = &mut args[..block.len() * na];
            unsafe { gather_block(c, slots, inputs, block.clone(), args) };
            unsafe { run_gathered(c, slots, args, block, scratch) };
        }
    })
}

// SAFETY: the caller upholds the contract of `run_call`.
unsafe fn gather_block(
    c: &Call,
    slots: Shared,
    inputs: &[f64],
    block: std::ops::Range<usize>,
    args: &mut [f64],
) {
    let (na, ops) = (c.n_args, c.operands);
    let value = |k: u32| match input_index(k) {
        Some(i) => inputs.get(i as usize).copied().unwrap_or(f64::NAN),
        None => unsafe { slots.get(k as usize) },
    };
    let place = |j: u32| c.places.map_or(j, |p| p[j as usize]) as usize;
    let prolog_rows = (c.phase == Phase::Prolog)
        .then(|| unsafe { slots.slice(c.out + c.n_groups * c.n_out, c.n_groups) });
    if ops.shared.is_empty() && c.places.is_none() && ops.own.len() == na {
        for g in block.clone() {
            if prolog_rows.is_some_and(|rows| rows[g] as usize != g) {
                continue;
            }
            let dst = &mut args[(g - block.start) * na..][..na];
            for (d, &k) in dst.iter_mut().zip(ops.own_row(g)) {
                *d = value(k);
            }
        }
        return;
    }
    rsdag_graph::scratch::with(|shared_vals: &mut Vec<(usize, f64)>| {
        shared_vals.clear();
        shared_vals.extend(ops.shared_columns().map(|(j, k)| (place(j), value(k))));
        for g in block.clone() {
            if prolog_rows.is_some_and(|rows| rows[g] as usize != g) {
                continue;
            }
            let dst = &mut args[(g - block.start) * na..][..na];
            for &(p, v) in shared_vals.iter() {
                dst[p] = v;
            }
            for (&j, &k) in ops.own.iter().zip(ops.own_row(g)) {
                dst[place(j)] = value(k);
            }
        }
    });
}

// SAFETY: the caller upholds the contract of `run_call`, and `args` holds the
// arguments of the instances `groups`.
unsafe fn run_gathered(
    c: &Call,
    slots: Shared,
    args: &[f64],
    groups: std::ops::Range<usize>,
    scratch: &mut [f64],
) {
    let (na, no, b) = (c.n_args, c.n_out, c.bundle);
    let (g0, ng) = (groups.start, groups.len());
    let out = unsafe { slots.slice_mut(c.out + g0 * no, ng * no) };
    match c.phase {
        Phase::Whole if ng >= 2 => b.call_batch(args, ng, na, out),
        Phase::Whole => b.call_into(args, scratch, out),
        Phase::Main => {
            let (n, sl) = (c.n_groups, b.state_len());
            let states = unsafe { slots.slice(c.state, n * sl) };
            let rows = unsafe { slots.slice(c.state + n * sl + g0, ng) };
            if ng >= 2 {
                let at = Instances::first(ng, na, sl).with_rows(Rows::At(rows));
                b.main_batch(args, states, out, &at);
            } else if ng == 1 {
                let r = rows[0] as usize;
                b.main_into(args, &states[r * sl..(r + 1) * sl], scratch, out);
            }
        }
        Phase::Prolog => {
            let rows = unsafe { slots.slice(c.out + c.n_groups * no + g0, ng) };
            rsdag_graph::scratch::with(|own_row_instances: &mut Vec<u32>| {
                own_row_instances.clear();
                own_row_instances.extend(
                    (0..ng)
                        .filter(|&k| rows[k] as usize == g0 + k)
                        .map(|k| k as u32),
                );
                if ng >= 2 {
                    let at = Instances::first(ng, na, b.state_len());
                    match own_row_instances.len() == ng {
                        true => b.prolog_batch(args, out, &at),
                        false => b.prolog_batch(args, out, &at.listed(own_row_instances)),
                    }
                } else if ng == 1 && !own_row_instances.is_empty() {
                    b.prolog_into(args, scratch, out);
                }
            })
        }
    }
}

/// A stage of `n` independent calls, the `k`th of them `call(k)`: on as
/// many threads of the installed pool as its work is worth
/// ([`rspool::ranges`]; each call's ops at its bundle's
/// [`rate`](RuntimeBundle::rate)), every range of instances a thread claims
/// over scratch of its thread's, else one call after the other. Either way the results are
/// the serial ones, and nothing is allocated.
///
/// # Safety
/// As [`run_call`], for every call; and the calls of the stage read nothing
/// another one writes, their arguments apart in the gather area.
pub unsafe fn run_stage<'a>(
    n: usize,
    call: impl Fn(usize) -> Call<'a> + Sync,
    slots: Shared,
    gather: Shared,
    inputs: &[f64],
) {
    let work_of = |c: &Call| c.ops as f64 * c.bundle.rate().ns_per_op();
    let work: f64 = (0..n).map(|k| work_of(&call(k))).sum();
    for k in 0..n {
        let c = call(k);
        if c.phase == Phase::Prolog {
            unsafe { share_rows(&c, slots, gather, inputs) };
        }
    }
    let run_groups = |c: &Call, groups: std::ops::Range<usize>| {
        rsdag_graph::scratch::with_len(c.bundle.work_len(), 0.0, |s| unsafe {
            run_part(c, slots, gather, inputs, groups, s)
        })
    };
    // https://github.com/milanofthe/rsdag/issues/241
    let lanes = |c: &Call| c.bundle.batch_lanes().max(1);
    let n_lane_groups: usize = (0..n)
        .map(|k| {
            let c = call(k);
            c.n_groups.div_ceil(lanes(&c))
        })
        .sum();
    rspool::ranges(n_lane_groups, rspool::Work::ns(work), |r| {
        let mut first_lane_group_of_call = 0;
        for k in 0..n {
            let c = call(k);
            let l = lanes(&c);
            let lane_groups_of_call = c.n_groups.div_ceil(l);
            let i0 = first_lane_group_of_call;
            let (a, b) = (r.start.max(i0), r.end.min(i0 + lane_groups_of_call));
            if a < b {
                run_groups(&c, (a - i0) * l..((b - i0) * l).min(c.n_groups));
            }
            first_lane_group_of_call += lane_groups_of_call;
            if first_lane_group_of_call >= r.end {
                break;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{find_rows, Operands};
    use std::hash::Hasher;

    #[test]
    fn split_operands_read_as_the_rows_they_were_split_from() {
        let rows = [[7, 1, 9, 4], [7, 2, 9, 5], [7, 1, 9, 6]];
        let (own, operands) = Operands::split(rows.len(), 4, |g, j| rows[g][j]);
        assert_eq!(own, [1, 3]);
        assert_eq!(operands, [7, 9, 1, 4, 2, 5, 1, 6]);
        let o = Operands::of(&own, &operands, rows.len());
        for (g, row) in rows.iter().enumerate() {
            assert_eq!(o.row(g).collect::<Vec<u32>>(), row);
            assert_eq!(o.own_row(g), [row[1], row[3]]);
        }
        assert_eq!(o.shared_columns().collect::<Vec<_>>(), [(0, 7), (2, 9)]);
        let (none, of_one) = Operands::split(1, 4, |_, j| rows[0][j]);
        assert!(none.is_empty());
        assert_eq!(of_one, rows[0]);
    }

    fn rows(keys: &[[f64; 3]], on: &[usize], hash: impl Fn(&[u64]) -> u64) -> Vec<usize> {
        let bits = |g: usize| {
            on.iter()
                .map(|&j| keys[g][j].to_bits())
                .collect::<Vec<u64>>()
        };
        let mut out = vec![usize::MAX; keys.len()];
        find_rows(
            keys.len(),
            |g| Some(hash(&bits(g))),
            |a, b| bits(a) == bits(b),
            |g, r| out[g] = r,
        );
        out
    }

    #[test]
    fn rows_on_the_owned_arguments_are_the_rows_on_all() {
        let owned = [0.2, 0.3, 0.2, 0.2, 0.0, -0.0, 0.3, 0.7, 0.2, 0.0];
        let keys: Vec<[f64; 3]> = owned.iter().map(|&q| [1.5, q, -2.0]).collect();
        let fx = |b: &[u64]| {
            let mut h = rustc_hash::FxHasher::default();
            b.iter().for_each(|&x| h.write_u64(x));
            h.finish()
        };
        let every_key_collides = |_: &[u64]| 7u64;
        let real = rows(&keys, &[0, 1, 2], fx);
        assert_eq!(real, [0, 1, 0, 0, 4, 5, 1, 7, 0, 4]);
        assert_eq!(rows(&keys, &[1], fx), real);
        let colliding = rows(&keys, &[0, 1, 2], every_key_collides);
        assert_eq!(colliding, [0, 1, 0, 0, 4, 5, 6, 7, 0, 9]);
        assert_eq!(rows(&keys, &[1], every_key_collides), colliding);
    }
}
