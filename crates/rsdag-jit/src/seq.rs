//! The replay of a recorded op ([`rsdag_graph::prim::Seq`]) in a target's
//! instructions: the values of the sequence get registers from the scratch
//! registers the caller hands over, each freed at its last use, and every
//! step is one call of the target's [`Prim`] table.

use rsdag_graph::node::CmpOp;
use rsdag_graph::prim::{FOp, IOp, Seq, Step, Table};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Opd {
    R(u8),
    K(f64),
    KI(u64),
}

/// What a target provides for each primitive at its width. A result
/// register is never an operand register, except where a method says that
/// it may alias one; the alias is always the operand that dies there.
pub(crate) trait Prim {
    /// The registers of integer values, where they are not the float
    /// registers (then [`p_bits`](Self::p_bits) and
    /// [`p_float`](Self::p_float) move between the two).
    const INT_REGS: &'static [u8] = &[];
    /// Whether [`p_sar_f64`](Self::p_sar_f64) is available; without it the
    /// replay takes the exact form over the other primitives.
    const SAR_F64: bool = false;
    /// `d = a op b`; `d` may alias `a`.
    fn p_f(&mut self, op: FOp, d: u8, a: Opd, b: Opd);
    /// `d = a b + c`, the machine's multiply-add; `d` may alias `c`.
    fn p_fma(&mut self, d: u8, a: u8, b: Opd, c: Opd);
    /// `d = a op b` on the 64 bits; `d` may alias `a`.
    fn p_i(&mut self, op: IOp, d: u8, a: u8, b: Opd);
    fn p_shl(&mut self, d: u8, a: u8, n: u32);
    fn p_field(&mut self, d: u8, a: u8, lsb: u32, width: u32);
    fn p_sar_f64(&mut self, _d: u8, _a: u8, _n: u32) {
        unreachable!("no arithmetic shift to a float")
    }
    fn p_bits(&mut self, _d: u8, _a: u8) {
        unreachable!("integers in the float registers")
    }
    fn p_float(&mut self, _d: u8, _a: u8) {
        unreachable!("integers in the float registers")
    }
    /// The row `row` of `t` into `d`; `row` may be one of `d`.
    fn p_rows(&mut self, t: Table, row: u8, d: &[u8]);
    /// `d = (a op b) ? t : e`; `d` may alias `e`.
    fn p_sel(&mut self, op: CmpOp, d: u8, a: Opd, b: Opd, t: Opd, e: Opd);
}

/// The scratch registers [`emit`] needs besides `d` on the target `T`: the
/// replay's own count, by a replay that emits nothing.
/// The scratch registers [`emit`] needs besides `d` on the target `T`.
pub(crate) fn temps<T: Prim + 'static>(seq: &Seq) -> usize {
    planned::<T>(seq).temps
}

/// Replay `seq` with its arguments in `args` and its result into `d`,
/// `temps` its scratch registers (as many as [`temps`] says): the calls of
/// the target's table that the replay planned once for `T`, with the
/// planned registers renamed.
pub(crate) fn emit<T: Prim + 'static>(t: &mut T, seq: &Seq, args: &[u8], d: u8, temps: &[u8]) {
    let plan = planned::<T>(seq);
    let mut name = [0u8; 256];
    for (k, n) in name.iter_mut().enumerate() {
        *n = k as u8;
    }
    for (k, &r) in temps.iter().enumerate() {
        name[TEMP0 as usize + k] = r;
    }
    for (k, &r) in args.iter().enumerate() {
        name[ARG0 as usize + k] = r;
    }
    name[OUT as usize] = d;
    let r = |x: u8| name[x as usize];
    let o = |v: Opd| match v {
        Opd::R(x) => Opd::R(name[x as usize]),
        other => other,
    };
    let mut rows = [0u8; 4];
    for c in plan.calls.iter() {
        match *c {
            Call::F(op, dd, a, b) => t.p_f(op, r(dd), o(a), o(b)),
            Call::Fma(dd, a, b, cc) => t.p_fma(r(dd), r(a), o(b), o(cc)),
            Call::I(op, dd, a, b) => t.p_i(op, r(dd), r(a), o(b)),
            Call::Shl(dd, a, n) => t.p_shl(r(dd), r(a), n),
            Call::Field(dd, a, lsb, w) => t.p_field(r(dd), r(a), lsb, w),
            Call::SarF64(dd, a, n) => t.p_sar_f64(r(dd), r(a), n),
            Call::Bits(dd, a) => t.p_bits(r(dd), r(a)),
            Call::Float(dd, a) => t.p_float(r(dd), r(a)),
            Call::Rows(tab, row, ds, n) => {
                for k in 0..n as usize {
                    rows[k] = r(ds[k]);
                }
                t.p_rows(tab, r(row), &rows[..n as usize]);
            }
            Call::Sel(op, dd, a, b, tt, e) => t.p_sel(op, r(dd), o(a), o(b), o(tt), o(e)),
        }
    }
}

const TEMP0: u8 = 64;
const ARG0: u8 = 192;
const OUT: u8 = u8::MAX;

#[derive(Clone, Copy)]
enum Call {
    F(FOp, u8, Opd, Opd),
    Fma(u8, u8, Opd, Opd),
    I(IOp, u8, u8, Opd),
    Shl(u8, u8, u32),
    Field(u8, u8, u32, u32),
    SarF64(u8, u8, u32),
    Bits(u8, u8),
    Float(u8, u8),
    Rows(Table, u8, [u8; 4], u8),
    Sel(CmpOp, u8, Opd, Opd, Opd, Opd),
}

struct Planned {
    temps: usize,
    calls: Vec<Call>,
}

/// The replay of `seq` for `T` on placeholder registers, once per thread.
fn planned<T: Prim + 'static>(seq: &Seq) -> std::rc::Rc<Planned> {
    type Known = Vec<(usize, std::any::TypeId, std::rc::Rc<Planned>)>;
    std::thread_local! {
        static KNOWN: std::cell::RefCell<Known> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = (seq as *const Seq as usize, std::any::TypeId::of::<T>());
    if let Some(p) = KNOWN.with(|k| {
        (k.borrow().iter())
            .find(|e| (e.0, e.1) == key)
            .map(|e| e.2.clone())
    }) {
        return p;
    }
    let n_args = seq.steps.iter().filter(|s| matches!(s, Step::Arg(_))).count();
    let args: Vec<u8> = (0..n_args as u8).map(|k| ARG0 + k).collect();
    let all: Vec<u8> = (TEMP0..ARG0).collect();
    let mut rec = Plan::<T>(Vec::new(), std::marker::PhantomData);
    let low = replay(&mut rec, seq, &args, OUT, &all);
    let p = std::rc::Rc::new(Planned {
        temps: all.len() - low,
        calls: rec.0,
    });
    KNOWN.with(|k| k.borrow_mut().push((key.0, key.1, p.clone())));
    p
}

struct Plan<T>(Vec<Call>, std::marker::PhantomData<T>);
impl<T: Prim> Prim for Plan<T> {
    const INT_REGS: &'static [u8] = T::INT_REGS;
    const SAR_F64: bool = T::SAR_F64;
    fn p_f(&mut self, op: FOp, d: u8, a: Opd, b: Opd) {
        self.0.push(Call::F(op, d, a, b));
    }
    fn p_fma(&mut self, d: u8, a: u8, b: Opd, c: Opd) {
        self.0.push(Call::Fma(d, a, b, c));
    }
    fn p_i(&mut self, op: IOp, d: u8, a: u8, b: Opd) {
        self.0.push(Call::I(op, d, a, b));
    }
    fn p_shl(&mut self, d: u8, a: u8, n: u32) {
        self.0.push(Call::Shl(d, a, n));
    }
    fn p_field(&mut self, d: u8, a: u8, lsb: u32, width: u32) {
        self.0.push(Call::Field(d, a, lsb, width));
    }
    fn p_sar_f64(&mut self, d: u8, a: u8, n: u32) {
        self.0.push(Call::SarF64(d, a, n));
    }
    fn p_bits(&mut self, d: u8, a: u8) {
        self.0.push(Call::Bits(d, a));
    }
    fn p_float(&mut self, d: u8, a: u8) {
        self.0.push(Call::Float(d, a));
    }
    fn p_rows(&mut self, t: Table, row: u8, d: &[u8]) {
        let mut ds = [0u8; 4];
        ds[..d.len()].copy_from_slice(d);
        self.0.push(Call::Rows(t, row, ds, d.len() as u8));
    }
    fn p_sel(&mut self, op: CmpOp, d: u8, a: Opd, b: Opd, t: Opd, e: Opd) {
        self.0.push(Call::Sel(op, d, a, b, t, e));
    }
}

const FLOAT: usize = 0;
const INT: usize = 1;

struct Alloc<'s> {
    seq: &'s Seq,
    shared: bool,
    free: [Vec<u8>; 2],
    owners: [[u8; 256]; 2],
    val: Vec<Opd>,
    owned: Vec<bool>,
}

impl Alloc<'_> {
    fn class(&self, v: u16) -> usize {
        if !self.shared && self.seq.steps[v as usize].is_int() {
            INT
        } else {
            FLOAT
        }
    }
    fn reg(&self, v: u16) -> u8 {
        match self.val[v as usize] {
            Opd::R(r) => r,
            other => unreachable!("a register operand, not {other:?}"),
        }
    }
    fn release(&mut self, a: u16, last: usize) {
        if !self.owned[a as usize] || self.seq.last_use[a as usize] as usize > last {
            return;
        }
        self.owned[a as usize] = false;
        let (c, x) = (self.class(a), self.reg(a) as usize);
        self.owners[c][x] -= 1;
        if self.owners[c][x] == 0 {
            self.free[c].push(x as u8);
        }
    }
    fn own(&mut self, v: usize, x: u8, d: u8) {
        self.val[v] = Opd::R(x);
        self.owned[v] = x != d;
        if x != d {
            let c = self.class(v as u16);
            self.owners[c][x as usize] += 1;
        }
    }
}

/// The replay; returns the fewest float scratch registers that were free
/// at any step.
fn replay<T: Prim>(t: &mut T, seq: &Seq, args: &[u8], d: u8, temps: &[u8]) -> usize {
    let shared = T::INT_REGS.is_empty();
    let n = seq.steps.len();
    let mut s = Alloc {
        seq,
        shared,
        free: [
            temps.iter().rev().copied().collect(),
            T::INT_REGS.iter().rev().copied().collect(),
        ],
        owners: [[0; 256]; 2],
        val: vec![Opd::KI(0); n],
        owned: vec![false; n],
    };
    let mut low = s.free[FLOAT].len();
    let mut i = 0;
    while i < n {
        let step = seq.steps[i];
        let width = match step {
            Step::Row(tab, _, 0) => tab.cols(),
            _ => 1,
        };
        let last = i + width - 1;
        let mut distinct = [u16::MAX; 4];
        for (k, a) in step.operands().enumerate() {
            if !distinct[..k].contains(&a) {
                distinct[k] = a;
            }
        }
        let class = |s: &Alloc, st: &Step| if !s.shared && st.is_int() { INT } else { FLOAT };
        // The operand whose register the result takes over, if it dies here.
        let into = match step {
            Step::F(_, a, _) | Step::I(_, a, _) | Step::Shl(a, _) | Step::Field(a, ..) => Some(a),
            Step::Fma(_, _, c) => Some(c),
            Step::Sel(_, _, _, _, e) => Some(e),
            _ => None,
        }
        .filter(|&a| {
            s.owned[a as usize]
                && seq.last_use[a as usize] as usize <= last
                && s.class(a) == class(&s, &step)
                && s.owners[s.class(a)][s.reg(a) as usize] == 1
                && step.operands().filter(|&o| o == a).count() == 1
        })
        .filter(|_| i as u16 != seq.out);
        let v = |s: &Alloc, a: u16| s.val[a as usize];
        match step {
            Step::Arg(k) => s.val[i] = Opd::R(args[k as usize]),
            Step::K(c) => s.val[i] = Opd::K(c),
            Step::KI(c) => s.val[i] = Opd::KI(c),
            Step::Bits(a) | Step::Float(a) if shared => {
                s.val[i] = v(&s, a);
                s.owned[i] = s.owned[a as usize];
                if s.owned[i] {
                    let x = s.reg(a) as usize;
                    s.owners[FLOAT][x] += 1;
                }
            }
            Step::Row(tab, row, 0) => {
                let rr = s.reg(row);
                s.release(row, last);
                let ds: Vec<u8> = (0..width)
                    .map(|k| match (i + k) as u16 == seq.out {
                        true => d,
                        false => s.free[FLOAT].pop().expect("registers for a row"),
                    })
                    .collect();
                low = low.min(s.free[FLOAT].len());
                t.p_rows(tab, rr, &ds);
                for (k, &x) in ds.iter().enumerate() {
                    s.own(i + k, x, d);
                }
                i += width;
                continue;
            }
            Step::Row(..) => unreachable!("the columns of a row follow its first"),
            _ => {
                let o = match into {
                    _ if i as u16 == seq.out => d,
                    Some(a) => s.reg(a),
                    None => {
                        let c = class(&s, &step);
                        s.free[c].pop().expect("the scratch registers `temps` counts")
                    }
                };
                low = low.min(s.free[FLOAT].len());
                match step {
                    Step::F(op, a, b) => t.p_f(op, o, v(&s, a), v(&s, b)),
                    Step::Fma(a, b, c) => t.p_fma(o, s.reg(a), v(&s, b), v(&s, c)),
                    Step::I(op, a, b) => t.p_i(op, o, s.reg(a), v(&s, b)),
                    Step::Shl(a, n) => t.p_shl(o, s.reg(a), n),
                    Step::Field(a, lsb, w) => t.p_field(o, s.reg(a), lsb, w),
                    Step::SarF64(a, n) if T::SAR_F64 => t.p_sar_f64(o, s.reg(a), n),
                    Step::SarF64(a, n) => {
                        debug_assert!(shared, "the exact form keeps integers in float registers");
                        sar_f64_exact(t, o, s.reg(a), n)
                    }
                    Step::Bits(a) => t.p_bits(o, s.reg(a)),
                    Step::Float(a) => t.p_float(o, s.reg(a)),
                    Step::Sel(op, a, b, tt, e) => {
                        t.p_sel(op, o, v(&s, a), v(&s, b), v(&s, tt), v(&s, e))
                    }
                    _ => unreachable!(),
                }
                if let Some(a) = into {
                    s.owned[a as usize] = false;
                    let c = s.class(a);
                    s.owners[c][o as usize] = 0;
                }
                s.own(i, o, d);
            }
        }
        for &a in distinct.iter().filter(|&&a| a != u16::MAX) {
            s.release(a, last);
        }
        i += 1;
    }
    low
}

/// `((a as i64) >> n) as f64` without an arithmetic shift or an integer
/// conversion: the field above `n` with its sign bit flipped, added to the
/// bits of [`MAGIC`](rsdag_graph::constants::MAGIC), less the same in
/// floating point. Exact for `n >= 12`, in place in `d`.
fn sar_f64_exact<T: Prim>(t: &mut T, d: u8, a: u8, n: u32) {
    use rsdag_graph::constants::MAGIC;
    debug_assert!(n >= 12);
    let offset = 1u64 << (u64::BITS - 1 - n);
    t.p_field(d, a, n, u64::BITS - n);
    t.p_i(IOp::Xor, d, d, Opd::KI(offset));
    t.p_i(IOp::Add, d, d, Opd::KI(MAGIC.to_bits()));
    t.p_f(FOp::Sub, d, Opd::R(d), Opd::K(MAGIC + offset as f64));
}

#[cfg(test)]
mod tests {
    //! The replay into simulated registers against the reference: every
    //! recorded op, on both register layouts, its register contract checked
    //! at every step.
    use super::*;
    use rsdag_graph::prim::{self, Eval, Prims};
    use rsdag_graph::semantics::{cmp_bool, Fused, MulAdd, Split};
    use std::marker::PhantomData;

    struct Sim<const SHARED: bool, M> {
        f: [u64; 64],
        i: [u64; 64],
        _m: PhantomData<M>,
    }

    impl<const SHARED: bool, M> Sim<SHARED, M> {
        fn new() -> Self {
            Sim {
                f: [0; 64],
                i: [0; 64],
                _m: PhantomData,
            }
        }
        fn fv(&self, v: Opd) -> f64 {
            match v {
                Opd::R(r) => f64::from_bits(self.f[r as usize]),
                Opd::K(c) => c,
                Opd::KI(b) => f64::from_bits(b),
            }
        }
        fn iv(&self, v: Opd) -> u64 {
            match v {
                Opd::R(r) if SHARED => self.f[r as usize],
                Opd::R(r) => self.i[r as usize],
                Opd::K(c) => c.to_bits(),
                Opd::KI(b) => b,
            }
        }
        fn set_i(&mut self, d: u8, x: u64) {
            match SHARED {
                true => self.f[d as usize] = x,
                false => self.i[d as usize] = x,
            }
        }
    }

    fn not_reg(v: Opd, d: u8) -> bool {
        !matches!(v, Opd::R(r) if r == d)
    }

    impl<const SHARED: bool, M: MulAdd> Prim for Sim<SHARED, M> {
        const INT_REGS: &'static [u8] = if SHARED { &[] } else { &[0, 1, 2, 3, 4, 5] };
        const SAR_F64: bool = !SHARED;
        fn p_f(&mut self, op: FOp, d: u8, a: Opd, b: Opd) {
            assert!(not_reg(b, d) || !not_reg(a, d), "only the first operand aliases");
            let e = Eval::<M>::new();
            self.f[d as usize] = e.f(op, self.fv(a), self.fv(b)).to_bits();
        }
        fn p_fma(&mut self, d: u8, a: u8, b: Opd, c: Opd) {
            assert!(a != d && not_reg(b, d), "only the addend aliases");
            let v = M::mul_add(self.fv(Opd::R(a)), self.fv(b), self.fv(c));
            self.f[d as usize] = v.to_bits();
        }
        fn p_i(&mut self, op: IOp, d: u8, a: u8, b: Opd) {
            assert!(not_reg(b, d) || a == d, "only the first operand aliases");
            let v = Eval::<M>::new().i(op, self.iv(Opd::R(a)), self.iv(b));
            self.set_i(d, v);
        }
        fn p_shl(&mut self, d: u8, a: u8, n: u32) {
            let v = self.iv(Opd::R(a)) << n;
            self.set_i(d, v);
        }
        fn p_field(&mut self, d: u8, a: u8, lsb: u32, width: u32) {
            let v = Eval::<M>::new().field(self.iv(Opd::R(a)), lsb, width);
            self.set_i(d, v);
        }
        fn p_sar_f64(&mut self, d: u8, a: u8, n: u32) {
            self.f[d as usize] = (((self.iv(Opd::R(a)) as i64) >> n) as f64).to_bits();
        }
        fn p_bits(&mut self, d: u8, a: u8) {
            self.i[d as usize] = self.f[a as usize];
        }
        fn p_float(&mut self, d: u8, a: u8) {
            self.f[d as usize] = self.i[a as usize];
        }
        fn p_rows(&mut self, t: Table, row: u8, d: &[u8]) {
            let r = self.iv(Opd::R(row)) as usize;
            for (c, &x) in d.iter().enumerate() {
                self.f[x as usize] = t.bits(r, c);
            }
        }
        fn p_sel(&mut self, op: CmpOp, d: u8, a: Opd, b: Opd, t: Opd, e: Opd) {
            assert!(not_reg(a, d) && not_reg(b, d) && not_reg(t, d), "only `e` aliases");
            let pick = if cmp_bool(op, self.fv(a), self.fv(b)) { t } else { e };
            self.f[d as usize] = self.fv(pick).to_bits();
        }
    }

    fn values() -> Vec<f64> {
        let mut v = vec![
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            -745.2,
            664.0,
            1e-30,
            1.0,
            -1.0,
        ];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for k in 0..60_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            v.push(match k % 3 {
                0 => -800.0 + 900.0 * u,
                1 => f64::from_bits(s),
                _ => 0.5 + 1.5 * u,
            });
        }
        v
    }

    fn check<const SHARED: bool, M: MulAdd + 'static>(
        name: &str,
        seq: &Seq,
        want: impl Fn(&[f64]) -> f64,
    ) {
        let n_args = seq.steps.iter().filter(|s| matches!(s, Step::Arg(_))).count();
        let t = temps::<Sim<SHARED, M>>(seq);
        let temps: Vec<u8> = (8..8 + t as u8).collect();
        let args: Vec<u8> = (40..40 + n_args as u8).collect();
        let vs = values();
        for (k, w) in vs.windows(3).enumerate() {
            let mut sim = Sim::<SHARED, M>::new();
            for (j, &a) in args.iter().enumerate() {
                sim.f[a as usize] = w[j].to_bits();
            }
            emit(&mut sim, seq, &args, 60, &temps);
            for (j, &a) in args.iter().enumerate() {
                assert_eq!(sim.f[a as usize], w[j].to_bits(), "{name}: an argument written");
            }
            let (got, want) = (sim.f[60], want(&w[..n_args]).to_bits());
            assert_eq!(got, want, "{name} {k}: {:?} gives {got:#x}, the reference {want:#x}", &w[..n_args]);
        }
    }

    fn every_op<const SHARED: bool, M: MulAdd + 'static>() {
        let e = Eval::<M>::new();
        check::<SHARED, M>("exp", prim::exp_seq(), |a| prim::exp(&e, a[0]));
        check::<SHARED, M>("ln", prim::ln_seq(), |a| prim::ln(&e, a[0]));
        check::<SHARED, M>("sign", prim::sign_seq(), |a| prim::sign(&e, a[0]));
        check::<SHARED, M>("select", prim::select_seq(), |a| prim::select(&e, a[0], a[1], a[2]));
        for op in [CmpOp::Gt, CmpOp::Ge, CmpOp::Lt, CmpOp::Le, CmpOp::Eq, CmpOp::Ne] {
            check::<SHARED, M>("cmp", prim::cmp_seq(op), |a| prim::cmp(&e, op, a[0], a[1]));
        }
    }

    #[test]
    fn the_replay_is_the_reference_on_both_register_layouts() {
        every_op::<true, Split>();
        every_op::<false, Split>();
        every_op::<true, Fused>();
        every_op::<false, Fused>();
    }

    #[test]
    fn scratch_registers_of_the_recorded_ops() {
        for (name, seq) in [("exp", prim::exp_seq()), ("ln", prim::ln_seq())] {
            eprintln!(
                "{name}: {} steps, temps shared {} separate {}",
                seq.steps.len(),
                temps::<Sim<true, Split>>(seq),
                temps::<Sim<false, Split>>(seq)
            );
        }
    }
}
