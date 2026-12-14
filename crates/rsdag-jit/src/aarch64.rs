//! AArch64 encodings (AAPCS64, which Windows on ARM shares).
//!
//! `x19` work, `x20` inputs, `x21` layout; `x9` holds the current 32 KB
//! window of the work array, `x10` is scratch, `x16` the call target, and
//! `x22` to `x27` hold the chunk's frequent host routines; `d0` and `d1`
//! carry call arguments and `d0` the result. The cache is `d8` to `d15`,
//! callee-saved and so kept across host calls, then `d16` to `d31`.
//!
//! The exponential and the logarithm are instructions too (rsdag's own
//! algorithm, its multiply-adds `fmadd`, as `rsdag_graph::semantics::fused` has
//! them here): `x11` to `x15` and `d0` to `d7`, outside the cache, are
//! their scratch, their constants and tables read from statics.
//!
//! The scaled 12-bit offset of `ldr` reaches 32 KB; beyond that the window
//! base in `x9` is moved only when an access leaves the current window, so
//! an access is one instruction almost always instead of four.

use crate::constants::{PREFETCH_AHEAD_BYTES, PREFETCH_EVERY_BYTES};
use crate::isa::*;
use crate::seq::{Opd, Prim};
use rsdag_graph::prim::{IOp, Table};
use rsdag_graph::node::{CmpOp, ReduceOp};

const WORK: u32 = 19;
const INPUTS: u32 = 20;
const LAYOUT: u32 = 21;
const WINDOW_X9: u32 = 9;
const SCRATCH_X10: u32 = 10;
const CALL_TARGET_X16: u32 = 16;
const XZR: u32 = 31;
const FIRST_HOT_REG: u32 = 22;
const HOT_REGS: usize = 6;

const D0: u32 = 0;
const D1: u32 = 1;
const D2: u32 = 2;
const D3: u32 = 3;
const D4: u32 = 4;
const D5: u32 = 5;
const D6: u32 = 6;
const D7: u32 = 7;

// https://github.com/milanofthe/rsdag/issues/240
const COND_EQ: u32 = 0x0;
const COND_NE_TRUE_ON_NAN: u32 = 0x1;
const COND_MI_LT: u32 = 0x4;
const COND_PL_NOT_LT: u32 = 0x5;
const COND_VS_UNORDERED: u32 = 0x6;
const COND_LS_LE: u32 = 0x9;
const COND_GE: u32 = 0xA;
const COND_GT: u32 = 0xC;

const INSN_BYTES: usize = 4;
const IMM12_REACH: usize = 4096;
const ADD_IMM12_LSL12_REACH: usize = 1 << 24;
const WINDOW_BYTES: usize = IMM12_REACH * F64_BYTES;

const PRFM_LITERAL: u32 = 0xD800_0000;
const PLIL2KEEP: u32 = 0b01010;
const MOVZ_X: u32 = 0xD280_0000;
const MOVK_X: u32 = 0xF280_0000;
const ADD_X_IMM12: u32 = 0x9100_0000;
const ADD_X_IMM12_LSL12: u32 = 0x9140_0000;
const SUB_X_REG: u32 = 0xCB00_0000;
const MOV_X_REG: u32 = 0xAA00_03E0;
const SBFM_X: u32 = 0x9340_0000;
const UBFM_X: u32 = 0xD340_0000;
const SCVTF_D_FROM_X: u32 = 0x9E62_0000;
const FMOV_D: u32 = 0x1E60_4000;
const LDR_D_IMM: u32 = 0xFD40_0000;
const LDP_D: u32 = 0x6D40_0000;
const FADD_D: u32 = 0x1E60_2800;
const FSUB_D: u32 = 0x1E60_3800;
const FMUL_D: u32 = 0x1E60_0800;
const FDIV_D: u32 = 0x1E60_1800;
const FMINNM_D: u32 = 0x1E60_7800;
const FMAXNM_D: u32 = 0x1E60_6800;
const FRINTM_D: u32 = 0x1E65_4000;
const FRINTP_D: u32 = 0x1E64_C000;
const FRINTZ_D: u32 = 0x1E65_C000;
const FCMP_D: u32 = 0x1E60_2000;
const FCMP_D_ZERO: u32 = 0x1E60_2008;
const FCSEL_D: u32 = 0x1E60_0C00;
const BLR: u32 = 0xD63F_0000;

const STP_X29_X30_PRE: u32 = 0xA9BF_7BFD;
const MOV_X29_SP: u32 = 0x9100_03FD;
const STP_X19_X20_PRE: u32 = 0xA9BF_53F3;
const STP_X21_X22_PRE: u32 = 0xA9BF_5BF5;
const STP_X23_X24_PRE: u32 = 0xA9BF_63F7;
const STP_X25_X26_PRE: u32 = 0xA9BF_6BF9;
const STP_X27_X28_PRE: u32 = 0xA9BF_73FB;
const STP_D8_D9_PRE: u32 = 0x6DBF_27E8;
const STP_D10_D11_PRE: u32 = 0x6DBF_2FEA;
const STP_D12_D13_PRE: u32 = 0x6DBF_37EC;
const STP_D14_D15_PRE: u32 = 0x6DBF_3FEE;
const MOV_X19_X0: u32 = 0xAA00_03F3;
const MOV_X20_X1: u32 = 0xAA01_03F4;
const MOV_X21_X2: u32 = 0xAA02_03F5;
const LDP_D14_D15_POST: u32 = 0x6CC1_3FEE;
const LDP_D12_D13_POST: u32 = 0x6CC1_37EC;
const LDP_D10_D11_POST: u32 = 0x6CC1_2FEA;
const LDP_D8_D9_POST: u32 = 0x6CC1_27E8;
const LDP_X27_X28_POST: u32 = 0xA8C1_73FB;
const LDP_X25_X26_POST: u32 = 0xA8C1_6BF9;
const LDP_X23_X24_POST: u32 = 0xA8C1_63F7;
const LDP_X21_X22_POST: u32 = 0xA8C1_5BF5;
const LDP_X19_X20_POST: u32 = 0xA8C1_53F3;
const LDP_X29_X30_POST: u32 = 0xA8C1_7BFD;
const RET: u32 = 0xD65F_03C0;

pub(crate) struct A64 {
    code: Vec<u32>,
    window_base_in_caller_saved_x9: Option<usize>,
    hot: Vec<*const ()>,
    k_held: [Option<u64>; K_REGS],
    k_next: usize,
    pool: Vec<u64>,
    fixups: Vec<(usize, usize)>,
}

impl A64 {
    fn w(&mut self, word: u32) {
        self.code.push(word);
        if self
            .code
            .len()
            .is_multiple_of(PREFETCH_EVERY_BYTES / INSN_BYTES)
        {
            let imm19 = (PREFETCH_AHEAD_BYTES / INSN_BYTES) as u32;
            self.code.push(PRFM_LITERAL | (imm19 << 5) | PLIL2KEEP);
        }
    }
    fn mov_imm(&mut self, xd: u32, v: u64) {
        let mut first = true;
        for hw in 0..4u32 {
            let part = ((v >> (16 * hw)) & 0xFFFF) as u32;
            if part == 0 && !(first && hw == 3) {
                continue;
            }
            let op = if first { MOVZ_X } else { MOVK_X };
            self.w(op | (hw << 21) | (part << 5) | xd);
            first = false;
        }
        if first {
            self.w(MOVZ_X | xd);
        }
    }
    fn mem(&mut self, opc_imm: u32, opc_reg: u32, dt: u32, xn: u32, off: usize) {
        if off / F64_BYTES < IMM12_REACH {
            self.w(opc_imm | (((off / F64_BYTES) as u32) << 10) | (xn << 5) | dt);
        } else if xn == WORK {
            let base = off - off % WINDOW_BYTES;
            if self.window_base_in_caller_saved_x9 != Some(base) {
                if base < ADD_IMM12_LSL12_REACH {
                    self.w(ADD_X_IMM12_LSL12
                        | (((base >> 12) as u32) << 10)
                        | (WORK << 5)
                        | WINDOW_X9);
                } else {
                    self.mov_imm(SCRATCH_X10, base as u64);
                    self.add_lsl(WINDOW_X9, WORK, SCRATCH_X10, 0);
                }
                self.window_base_in_caller_saved_x9 = Some(base);
            }
            self.w(opc_imm | ((((off - base) / F64_BYTES) as u32) << 10) | (WINDOW_X9 << 5) | dt);
        } else {
            self.mov_imm(SCRATCH_X10, off as u64);
            self.w(opc_reg | (SCRATCH_X10 << 16) | (xn << 5) | dt);
        }
    }
    fn load_or_store(&mut self, store: bool, r: u8, base: Base, off: usize) {
        let (opc_imm, opc_reg) = if store {
            (0xFD00_0000, 0xFC20_6800)
        } else {
            (LDR_D_IMM, 0xFC60_6800)
        };
        self.mem(opc_imm, opc_reg, r as u32, base.register(WORK, INPUTS), off);
    }
    fn fbin(&mut self, opc: u32, dd: u32, dn: u32, dm: u32) {
        self.w(opc | (dm << 16) | (dn << 5) | dd);
    }
    fn fcmp(&mut self, dn: u32, dm: u32) {
        self.w(FCMP_D | (dm << 16) | (dn << 5));
    }
    fn fcsel(&mut self, dd: u32, dn: u32, dm: u32, cond: u32) {
        self.w(FCSEL_D | (dm << 16) | (cond << 12) | (dn << 5) | dd);
    }
    fn fmadd(&mut self, dd: u32, dn: u32, dm: u32, da: u32) {
        self.w(0x1F40_0000 | (dm << 16) | (da << 10) | (dn << 5) | dd);
    }
    fn fop(&mut self, op: Arith, dd: u32, dn: u32, dm: u32) {
        self.arith(op, dd as u8, dn as u8, dm as u8);
    }
    fn ldp(&mut self, t1: u32, t2: u32, xn: u32, off: usize) {
        self.w(LDP_D | (((off / F64_BYTES) as u32) << 15) | (t2 << 10) | (xn << 5) | t1);
    }
    fn ldr(&mut self, t: u32, xn: u32, off: usize) {
        self.w(LDR_D_IMM | (((off / F64_BYTES) as u32) << 10) | (xn << 5) | t);
    }
    fn bits_of(&mut self, xd: u32, dn: u32) {
        self.w(0x9E66_0000 | (dn << 5) | xd);
    }
    fn float_of(&mut self, dd: u32, xn: u32) {
        self.w(0x9E67_0000 | (xn << 5) | dd);
    }
    fn add_lsl(&mut self, xd: u32, xn: u32, xm: u32, s: u32) {
        self.w(0x8B00_0000 | (xm << 16) | (s << 10) | (xn << 5) | xd);
    }
    fn sub_x(&mut self, xd: u32, xn: u32, xm: u32) {
        self.w(SUB_X_REG | (xm << 16) | (xn << 5) | xd);
    }
    fn bfm(&mut self, signed: bool, xd: u32, xn: u32, immr: u32, imms: u32) {
        let op = if signed { SBFM_X } else { UBFM_X };
        self.w(op | (immr << 16) | (imms << 10) | (xn << 5) | xd);
    }
    fn ubfx(&mut self, xd: u32, xn: u32, lsb: u32, width: u32) {
        self.bfm(false, xd, xn, lsb, lsb + width - 1);
    }
    fn lsl(&mut self, xd: u32, xn: u32, s: u32) {
        self.bfm(
            false,
            xd,
            xn,
            (u64::BITS - s) % u64::BITS,
            u64::BITS - 1 - s,
        );
    }

    /// A float constant in one of the scratch registers `d0` to `d7`: kept
    /// from an earlier load where it still is, else `fmov` of its 8-bit
    /// immediate or of zero, else a load from the chunk's literal pool.
    fn konst(&mut self, v: f64, busy: &mut u8) -> u32 {
        let bits = v.to_bits();
        if let Some(r) = (0..K_REGS).find(|&r| self.k_held[r] == Some(bits)) {
            *busy |= 1 << r;
            return r as u32;
        }
        let r = (0..K_REGS)
            .map(|k| (self.k_next + k) % K_REGS)
            .find(|&r| *busy & (1 << r) == 0)
            .expect("a free constant register");
        self.k_next = (r + 1) % K_REGS;
        *busy |= 1 << r;
        self.k_held[r] = Some(bits);
        let rd = r as u32;
        if bits == 0 {
            self.float_of(rd, XZR);
        } else if let Some(imm8) = fmov_imm8(v) {
            self.w(FMOV_D_IMM | (imm8 << 13) | rd);
        } else {
            let k = match self.pool.iter().position(|&c| c == bits) {
                Some(k) => k,
                None => {
                    self.pool.push(bits);
                    self.pool.len() - 1
                }
            };
            self.fixups.push((self.code.len(), k));
            self.w(LDR_D_LITERAL | rd);
        }
        rd
    }
    fn fopd(&mut self, v: Opd, busy: &mut u8) -> u32 {
        match v {
            Opd::R(r) => r as u32,
            Opd::K(c) => self.konst(c, busy),
            Opd::KI(b) => self.konst(f64::from_bits(b), busy),
        }
    }
}

const K_REGS: usize = 8;
const FMOV_D_IMM: u32 = 0x1E60_1000;
const LDR_D_LITERAL: u32 = 0x5C00_0000;
const NOP: u32 = 0xD503_201F;
const AND_X_REG: u32 = 0x8A00_0000;
const EOR_X_REG: u32 = 0xCA00_0000;

/// The 8-bit immediate of `fmov` that stands for `v`, if there is one:
/// the sign, then bits 54 to 48, where the low 48 bits are zero, bits 61 to
/// 54 are equal and bit 62 is their complement (`VFPExpandImm`).
fn fmov_imm8(v: f64) -> Option<u32> {
    const LOW_ZERO_BITS: u32 = 48;
    const REPLICATED: u32 = 8;
    let bits = v.to_bits();
    let low_zero = bits & ((1 << LOW_ZERO_BITS) - 1) == 0;
    let b = (bits >> 54) & 1;
    let replicated = (bits >> 54) & ((1 << REPLICATED) - 1);
    let replicated_ok = replicated == if b == 1 { (1 << REPLICATED) - 1 } else { 0 };
    let bit62_ok = (bits >> 62) & 1 == 1 - b;
    (low_zero && replicated_ok && bit62_ok)
        .then(|| (((bits >> 56) & 0x80) | ((bits >> LOW_ZERO_BITS) & 0x7F)) as u32)
}

impl Prim for A64 {
    const INT_REGS: &'static [u8] = &[G0 as u8, G1 as u8, G2 as u8, G3 as u8];
    const SAR_F64: bool = true;
    fn p_f(&mut self, op: Arith, d: u8, a: Opd, b: Opd) {
        let mut busy = 0;
        let (a, b) = (self.fopd(a, &mut busy), self.fopd(b, &mut busy));
        self.arith(op, d, a as u8, b as u8);
    }
    fn p_fma(&mut self, d: u8, a: u8, b: Opd, c: Opd) {
        let mut busy = 0;
        let (b, c) = (self.fopd(b, &mut busy), self.fopd(c, &mut busy));
        self.fmadd(d as u32, a as u32, b, c);
    }
    fn p_i(&mut self, op: IOp, d: u8, a: u8, b: Opd) {
        let b = match b {
            Opd::R(b) => b as u32,
            Opd::KI(c) => {
                self.mov_imm(SCRATCH_X10, c);
                SCRATCH_X10
            }
            Opd::K(c) => {
                self.mov_imm(SCRATCH_X10, c.to_bits());
                SCRATCH_X10
            }
        };
        let (d, a) = (d as u32, a as u32);
        match op {
            IOp::Add => self.add_lsl(d, a, b, 0),
            IOp::Sub => self.sub_x(d, a, b),
            IOp::And => self.w(AND_X_REG | (b << 16) | (a << 5) | d),
            IOp::Xor => self.w(EOR_X_REG | (b << 16) | (a << 5) | d),
        }
    }
    fn p_shl(&mut self, d: u8, a: u8, n: u32) {
        self.lsl(d as u32, a as u32, n);
    }
    fn p_field(&mut self, d: u8, a: u8, lsb: u32, width: u32) {
        self.ubfx(d as u32, a as u32, lsb, width);
    }
    fn p_sar_f64(&mut self, d: u8, a: u8, n: u32) {
        self.bfm(true, SCRATCH_X10, a as u32, n, u64::BITS - 1);
        self.w(SCVTF_D_FROM_X | (SCRATCH_X10 << 5) | d as u32);
    }
    fn p_bits(&mut self, d: u8, a: u8) {
        self.bits_of(d as u32, a as u32);
    }
    fn p_float(&mut self, d: u8, a: u8) {
        self.float_of(d as u32, a as u32);
    }
    fn p_rows(&mut self, t: Table, row: u8, d: &[u8]) {
        let row_shift = (t.cols() * F64_BYTES).trailing_zeros();
        self.mov_imm(SCRATCH_X10, t.addr() as u64);
        self.add_lsl(SCRATCH_X10, SCRATCH_X10, row as u32, row_shift);
        for (p, pair) in d.chunks(2).enumerate() {
            self.ldp(pair[0] as u32, pair[1] as u32, SCRATCH_X10, 2 * p * F64_BYTES);
        }
    }
    fn p_sel(&mut self, op: CmpOp, d: u8, a: Opd, b: Opd, t: Opd, e: Opd) {
        let mut busy = 0;
        let a = self.fopd(a, &mut busy);
        match b {
            Opd::K(c) if c.to_bits() == 0 => self.w(FCMP_D_ZERO | (a << 5)),
            _ => {
                let b = self.fopd(b, &mut busy);
                self.fcmp(a, b);
            }
        }
        let (t, e) = (self.fopd(t, &mut busy), self.fopd(e, &mut busy));
        self.fcsel(d as u32, t, e, cond_of(op));
    }
}

fn cond_of(op: CmpOp) -> u32 {
    match op {
        CmpOp::Gt => COND_GT,
        CmpOp::Ge => COND_GE,
        CmpOp::Lt => COND_MI_LT,
        CmpOp::Le => COND_LS_LE,
        CmpOp::Eq => COND_EQ,
        CmpOp::Ne => COND_NE_TRUE_ON_NAN,
    }
}

const G0: u32 = 12;
const G1: u32 = 13;
const G2: u32 = 14;
const G3: u32 = 15;
const F64_BYTES: usize = std::mem::size_of::<f64>();

impl Isa for A64 {
    const LANES: usize = 1;
    const CACHE: &'static [u8] = &[
        8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        31,
    ];
    const SAVED: usize = 8;
    const RESULT: u8 = D0 as u8;

    fn new(hot: &[*const ()]) -> A64 {
        A64 {
            code: Vec::with_capacity(4096),
            window_base_in_caller_saved_x9: None,
            hot: hot.iter().copied().take(HOT_REGS).collect(),
            k_held: [None; K_REGS],
            k_next: 0,
            pool: Vec::new(),
            fixups: Vec::new(),
        }
    }
    fn finish(mut self) -> Result<Vec<u8>, crate::JitError> {
        if !self.pool.is_empty() {
            if self.code.len() % 2 == 1 {
                self.code.push(NOP);
            }
            let base = self.code.len();
            for c in &self.pool {
                self.code.extend([*c as u32, (*c >> 32) as u32]);
            }
            for &(at, k) in &self.fixups {
                let words = (base + 2 * k - at) as u32;
                debug_assert!(words < 1 << 18, "a literal within 1 MB");
                self.code[at] |= words << 5;
            }
        }
        Ok(self.code.iter().flat_map(|w| w.to_le_bytes()).collect())
    }

    fn prologue(&mut self) {
        for word in [
            STP_X29_X30_PRE,
            MOV_X29_SP,
            STP_X19_X20_PRE,
            STP_X21_X22_PRE,
            STP_X23_X24_PRE,
            STP_X25_X26_PRE,
            STP_X27_X28_PRE,
            STP_D8_D9_PRE,
            STP_D10_D11_PRE,
            STP_D12_D13_PRE,
            STP_D14_D15_PRE,
            MOV_X19_X0,
            MOV_X20_X1,
            MOV_X21_X2,
        ] {
            self.w(word);
        }
        for k in 0..self.hot.len() {
            let a = self.hot[k] as usize as u64;
            self.mov_imm(FIRST_HOT_REG + k as u32, a);
        }
    }
    fn epilogue(&mut self) {
        for word in [
            LDP_D14_D15_POST,
            LDP_D12_D13_POST,
            LDP_D10_D11_POST,
            LDP_D8_D9_POST,
            LDP_X27_X28_POST,
            LDP_X25_X26_POST,
            LDP_X23_X24_POST,
            LDP_X21_X22_POST,
            LDP_X19_X20_POST,
            LDP_X29_X30_POST,
            RET,
        ] {
            self.w(word);
        }
    }

    fn load(&mut self, r: u8, base: Base, off: usize) {
        self.load_or_store(false, r, base, off);
    }
    fn store(&mut self, r: u8, base: Base, off: usize) {
        self.load_or_store(true, r, base, off);
    }
    fn load_lane(&mut self, r: u8, base: Base, off: usize) {
        self.load(r, base, off);
    }
    fn store_lane(&mut self, r: u8, base: Base, off: usize) {
        self.store(r, base, off);
    }
    fn fconst(&mut self, r: u8, v: f64) {
        if v.to_bits() == 0 {
            self.float_of(r as u32, XZR);
        } else {
            self.mov_imm(SCRATCH_X10, v.to_bits());
            self.float_of(r as u32, SCRATCH_X10);
        }
    }
    fn mov(&mut self, d: u8, a: u8) {
        if d != a {
            self.w(FMOV_D | ((a as u32) << 5) | d as u32);
        }
    }

    fn arith(&mut self, op: Arith, d: u8, a: u8, b: u8) {
        let opc = match op {
            Arith::Add => FADD_D,
            Arith::Sub => FSUB_D,
            Arith::Mul => FMUL_D,
            Arith::Div => FDIV_D,
        };
        self.fbin(opc, d as u32, a as u32, b as u32);
    }
    fn neg(&mut self, d: u8, a: u8) {
        self.w(0x1E61_4000 | ((a as u32) << 5) | d as u32);
    }
    const MINMAX: bool = true;
    // https://github.com/milanofthe/rsdag/issues/240
    fn minmax(&mut self, op: ReduceOp, d: u8, a: u8, b: u8) {
        let opc = match op {
            ReduceOp::Min => FMINNM_D,
            _ => FMAXNM_D,
        };
        self.fbin(opc, d as u32, a as u32, b as u32);
    }
    fn abs(&mut self, d: u8, a: u8) {
        self.w(0x1E60_C000 | ((a as u32) << 5) | d as u32);
    }
    fn sqrt(&mut self, d: u8, a: u8) {
        self.w(0x1E61_C000 | ((a as u32) << 5) | d as u32);
    }
    fn round_inline() -> bool {
        true
    }
    fn round(&mut self, mode: Round, d: u8, a: u8) {
        let opc = match mode {
            Round::Floor => FRINTM_D,
            Round::Ceil => FRINTP_D,
            Round::Trunc => FRINTZ_D,
        };
        self.w(opc | ((a as u32) << 5) | d as u32);
    }

    fn cmp_select(&mut self, op: CmpOp, a: u8, b: u8, t: u8, e: u8, d: u8) {
        self.fcmp(a as u32, b as u32);
        let cond = match op {
            CmpOp::Gt => COND_GT,
            CmpOp::Ge => COND_GE,
            CmpOp::Lt => COND_MI_LT,
            CmpOp::Le => COND_LS_LE,
            CmpOp::Eq => COND_EQ,
            CmpOp::Ne => COND_NE_TRUE_ON_NAN,
        };
        self.fcsel(d as u32, t as u32, e as u32, cond);
    }
    fn call(&mut self, addr: *const (), args: &[Arg]) {
        let (mut next_float_reg, mut next_int_reg) = (0u8, 0u32);
        for arg in args {
            match *arg {
                Arg::F(r) => {
                    self.mov(next_float_reg, r);
                    next_float_reg += 1;
                }
                Arg::I(iarg) => {
                    let xk = next_int_reg;
                    next_int_reg += 1;
                    match iarg {
                        IArg::Imm(v) => self.mov_imm(xk, v),
                        IArg::WorkAddr(off) if off < IMM12_REACH => {
                            self.w(ADD_X_IMM12 | ((off as u32) << 10) | (WORK << 5) | xk);
                        }
                        IArg::WorkAddr(off) => {
                            self.mov_imm(SCRATCH_X10, off as u64);
                            self.add_lsl(xk, WORK, SCRATCH_X10, 0);
                        }
                        IArg::InputAddr(off) if off < IMM12_REACH => {
                            self.w(ADD_X_IMM12 | ((off as u32) << 10) | (INPUTS << 5) | xk);
                        }
                        IArg::InputAddr(off) => {
                            self.mov_imm(SCRATCH_X10, off as u64);
                            self.add_lsl(xk, INPUTS, SCRATCH_X10, 0);
                        }
                        IArg::Layout => self.w(MOV_X_REG | (LAYOUT << 16) | xk),
                    }
                }
            }
        }
        match self.hot.iter().position(|&h| h == addr) {
            Some(k) => self.w(BLR | ((FIRST_HOT_REG + k as u32) << 5)),
            None => {
                self.mov_imm(CALL_TARGET_X16, addr as usize as u64);
                self.w(BLR | (CALL_TARGET_X16 << 5));
            }
        }
        self.window_base_in_caller_saved_x9 = None;
        self.k_held = [None; K_REGS];
    }
}
