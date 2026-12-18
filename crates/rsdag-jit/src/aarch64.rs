//! AArch64 encodings (AAPCS64, which Windows on ARM shares).
//!
//! `x19` work, `x20` inputs, `x21` layout, `x28` output. `x9` holds the current
//! window of the work array, `x10` is scratch, `x16` the call target, and
//! `x22` to `x27` hold the chunk's frequent host routines; `d0` and `d1`
//! carry call arguments and `d0` the result. For scalar code (`L = 1`), the
//! cache is `d8` to `d15` (callee-saved, kept across host calls) then `d16`
//! to `d31`. For two-lane NEON code (`L = 2`), AAPCS64 only preserves the low
//! 64 bits of `v8` to `v15`, so the cache uses the caller-saved registers
//! `v16` to `v31` and `v4` to `v7` (`SAVED = 0`, no vector saves in the
//! prologue) with `v0` to `v3` as scratch.
//!
//! The exponential and the logarithm are instructions too (rsdag's own
//! algorithm, its multiply-adds `fmadd`/`fmla`, as
//! `rsdag_graph::semantics::fused` has them here): `x12` to `x15` and `v0` to
//! `v3`, outside the cache, are their scratch, their constants and tables read
//! from statics.
//!
//! The scaled 12-bit offset of `ldr` reaches 32 KB (64 KB for 128-bit `q`);
//! beyond that the window base in `x9` is moved only when an access leaves the
//! current window, so an access is one instruction almost always instead of
//! four.

use crate::constants::{PREFETCH_AHEAD_BYTES, PREFETCH_EVERY_BYTES};
use crate::isa::*;
use rsdag_graph::node::{CmpOp, ReduceOp};
use rsdag_graph::semantics::exp_ln::*;

const WORK: u32 = 19;
const INPUTS: u32 = 20;
const LAYOUT: u32 = 21;
const OUTPUT: u32 = 28;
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
const MAX_IMM19: usize = (1 << 18) - 1;

const NOP: u32 = 0xD503_201F;
const PRFM_LITERAL: u32 = 0xD800_0000;
const PLIL2KEEP: u32 = 0b01010;
const LDR_D_LITERAL: u32 = 0x5C00_0000;
const LDR_Q_LITERAL: u32 = 0x9C00_0000;
const MOVZ_X: u32 = 0xD280_0000;
const MOVK_X: u32 = 0xF280_0000;
const ADD_X_IMM12: u32 = 0x9100_0000;
const ADD_X_IMM12_LSL12: u32 = 0x9140_0000;
const SUB_X_REG: u32 = 0xCB00_0000;
const MOV_X_REG: u32 = 0xAA00_03E0;
const SBFM_X: u32 = 0x9340_0000;
const UBFM_X: u32 = 0xD340_0000;
const SCVTF_D_FROM_X: u32 = 0x9E62_0000;
const SCVTF_2D: u32 = 0x4E61_D800;
const FMOV_D: u32 = 0x1E60_4000;
const ORR_16B: u32 = 0x4EA0_1C00;
const AND_16B: u32 = 0x4E20_1C00;
const BIC_16B: u32 = 0x4E60_1C00;
const BSL_16B: u32 = 0x6E60_1C00;
const NOT_16B: u32 = 0x6E20_5800;
const MOVI_2D_ZERO: u32 = 0x6F00_E400;
const DUP_2D_GPR: u32 = 0x4E08_0C00;
const INS_D_GPR: u32 = 0x4E08_1C00;
const UMOV_GPR_D: u32 = 0x4E08_3C00;
const LDR_D_IMM: u32 = 0xFD40_0000;
const STR_D_IMM: u32 = 0xFD00_0000;
const LDR_D_REG: u32 = 0xFC60_6800;
const STR_D_REG: u32 = 0xFC20_6800;
const LDR_Q_IMM: u32 = 0x3DC0_0000;
const STR_Q_IMM: u32 = 0x3D80_0000;
const LDR_Q_REG: u32 = 0x3CE0_6800;
const STR_Q_REG: u32 = 0x3CA0_6800;
const LDP_D: u32 = 0x6D40_0000;
const FADD_D: u32 = 0x1E60_2800;
const FSUB_D: u32 = 0x1E60_3800;
const FMUL_D: u32 = 0x1E60_0800;
const FDIV_D: u32 = 0x1E60_1800;
const FADD_2D: u32 = 0x4E60_D400;
const FSUB_2D: u32 = 0x4EE0_D400;
const FMUL_2D: u32 = 0x6E60_DC00;
const FDIV_2D: u32 = 0x6E60_FC00;
const FMLA_2D: u32 = 0x4E60_CC00;
const FMINNM_D: u32 = 0x1E60_7800;
const FMAXNM_D: u32 = 0x1E60_6800;
const FMINNM_2D: u32 = 0x4EE0_C400;
const FMAXNM_2D: u32 = 0x4E60_C400;
const FNEG_D: u32 = 0x1E61_4000;
const FABS_D: u32 = 0x1E60_C000;
const FSQRT_D: u32 = 0x1E61_C000;
const FNEG_2D: u32 = 0x6EE0_F800;
const FABS_2D: u32 = 0x4EE0_F800;
const FSQRT_2D: u32 = 0x6EE1_F800;
const FRINTM_D: u32 = 0x1E65_4000;
const FRINTP_D: u32 = 0x1E64_C000;
const FRINTZ_D: u32 = 0x1E65_C000;
const FRINTM_2D: u32 = 0x4E61_9800;
const FRINTP_2D: u32 = 0x4EE1_8800;
const FRINTZ_2D: u32 = 0x4EE1_9800;
const FCMP_D: u32 = 0x1E60_2000;
const FCMP_D_ZERO: u32 = 0x1E60_2008;
const FCSEL_D: u32 = 0x1E60_0C00;
const FCMEQ_2D: u32 = 0x4E60_E400;
const FCMGT_2D: u32 = 0x6EE0_E400;
const FCMGE_2D: u32 = 0x6E60_E400;
const FCMEQ_2D_ZERO: u32 = 0x4EE0_D800;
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
const MOV_X28_X3: u32 = 0xAA03_03FC;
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
const LDR_X_IMM: u32 = 0xF940_0000;
const STR_X_IMM: u32 = 0xF900_0000;
const SUB_SP_IMM12: u32 = 0xD100_03FF;
const ADD_SP_IMM12: u32 = 0x9100_03FF;
const SUBS_X_IMM1: u32 = 0xF100_0400;
const B_NE: u32 = 0x5400_0001;
const SP_REG: u32 = 31;
const BATCH_STACK_BYTES: u32 = 32;

const BATCH_WORK_OFF: usize = 0;
const BATCH_INPUTS_OFF: usize = 8;
const BATCH_LAYOUT_OFF: usize = 16;
const BATCH_OUTPUT_OFF: usize = 24;
const BATCH_COUNT_OFF: usize = 32;
const BATCH_IN_STRIDE_OFF: usize = 40;
const BATCH_OUT_STRIDE_OFF: usize = 48;

struct LiteralFixup {
    insn_at: usize,
    constant: usize,
    rd: u32,
}

pub(crate) struct A64<const L: usize> {
    code: Vec<u32>,
    pool: Vec<u64>,
    fixups: Vec<LiteralFixup>,
    window_base_in_caller_saved_x9: Option<usize>,
    hot: Vec<*const ()>,
    used_gpr: u32,
    used_d: u32,
    has_calls: bool,
}

impl<const L: usize> A64<L> {
    const UNIT_BYTES: usize = F64_BYTES * L;
    const WINDOW_BYTES: usize = IMM12_REACH * Self::UNIT_BYTES;
    const POOL_WORDS: usize = 2 * L;
    const LDR_LITERAL: u32 = if L == 1 { LDR_D_LITERAL } else { LDR_Q_LITERAL };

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
        let unit = Self::UNIT_BYTES;
        if off.is_multiple_of(unit) && off / unit < IMM12_REACH {
            self.w(opc_imm | (((off / unit) as u32) << 10) | (xn << 5) | dt);
        } else if xn == WORK && off.is_multiple_of(unit) {
            let base = off - off % Self::WINDOW_BYTES;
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
            self.w(opc_imm | ((((off - base) / unit) as u32) << 10) | (WINDOW_X9 << 5) | dt);
        } else {
            self.mov_imm(SCRATCH_X10, off as u64);
            self.w(opc_reg | (SCRATCH_X10 << 16) | (xn << 5) | dt);
        }
    }
    fn touch_gpr(&mut self, r: u32) {
        self.used_gpr |= 1u32 << r;
    }
    fn touch_d(&mut self, r: u8) {
        self.used_d |= 1u32 << r;
    }
    fn load_or_store(&mut self, store: bool, r: u8, base: Base, off: usize) {
        if !store {
            self.touch_d(r);
        }
        let xn = base.register(WORK, INPUTS, OUTPUT);
        self.touch_gpr(xn);
        let (opc_imm, opc_reg) = match (L == 1, store) {
            (true, true) => (STR_D_IMM, STR_D_REG),
            (true, false) => (LDR_D_IMM, LDR_D_REG),
            (false, true) => (STR_Q_IMM, STR_Q_REG),
            (false, false) => (LDR_Q_IMM, LDR_Q_REG),
        };
        self.mem(opc_imm, opc_reg, r as u32, xn, off);
    }
    fn fbin(&mut self, opc: u32, dd: u32, dn: u32, dm: u32) {
        self.w(opc | (dm << 16) | (dn << 5) | dd);
    }
    fn funary(&mut self, opc: u32, dd: u32, dn: u32) {
        self.w(opc | (dn << 5) | dd);
    }
    fn emit_unary(&mut self, d: u8, a: u8, scalar: u32, vec: u32) {
        self.touch_d(d);
        self.funary(if L == 1 { scalar } else { vec }, d as u32, a as u32);
    }
    fn fcmp(&mut self, dn: u32, dm: u32) {
        self.w(FCMP_D | (dm << 16) | (dn << 5));
    }
    fn fcsel(&mut self, dd: u32, dn: u32, dm: u32, cond: u32) {
        self.w(FCSEL_D | (dm << 16) | (cond << 12) | (dn << 5) | dd);
    }
    fn cmp_mask_2d(&mut self, op: CmpOp, a: u32, b: u32, dst: u32) {
        match op {
            CmpOp::Gt => self.fbin(FCMGT_2D, dst, a, b),
            CmpOp::Ge => self.fbin(FCMGE_2D, dst, a, b),
            CmpOp::Lt => self.fbin(FCMGT_2D, dst, b, a),
            CmpOp::Le => self.fbin(FCMGE_2D, dst, b, a),
            CmpOp::Eq => self.fbin(FCMEQ_2D, dst, a, b),
            CmpOp::Ne => {
                self.fbin(FCMEQ_2D, dst, a, b);
                self.funary(NOT_16B, dst, dst);
            }
        }
    }
    fn emit_fmadd(&mut self, dd: u32, dn: u32, dm: u32, da: u32) {
        if L == 1 {
            self.w(0x1F40_0000 | (dm << 16) | (da << 10) | (dn << 5) | dd);
        } else if dd == da {
            self.fbin(FMLA_2D, dd, dn, dm);
        } else if dd != dn && dd != dm {
            self.mov(dd as u8, da as u8);
            self.fbin(FMLA_2D, dd, dn, dm);
        } else {
            let tmp = [D0, D1, D2, D3]
                .into_iter()
                .find(|&r| r != dn && r != dm && r != da)
                .expect("scratch vector for fmla alias");
            self.mov(tmp as u8, da as u8);
            self.fbin(FMLA_2D, tmp, dn, dm);
            self.mov(dd as u8, tmp as u8);
        }
    }
    fn dup_2d_gpr(&mut self, vd: u32, xn: u32) {
        self.w(DUP_2D_GPR | (xn << 5) | vd);
    }
    fn ins_lane_gpr(&mut self, vd: u32, lane: u32, xn: u32) {
        self.w(INS_D_GPR | (lane << 20) | (xn << 5) | vd);
    }
    fn umov_lane_gpr(&mut self, xd: u32, vn: u32, lane: u32) {
        self.w(UMOV_GPR_D | (lane << 20) | (vn << 5) | xd);
    }
    fn ldp(&mut self, t1: u32, t2: u32, xn: u32, off: usize) {
        self.w(LDP_D | (((off / F64_BYTES) as u32) << 15) | (t2 << 10) | (xn << 5) | t1);
    }
    fn ldst_imm(&mut self, opc: u32, rt: u32, rn: u32, off: usize) {
        self.w(opc | (((off / F64_BYTES) as u32) << 10) | (rn << 5) | rt);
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

    fn add_base_off(&mut self, xd: u32, base: u32, off: usize) {
        self.touch_gpr(base);
        if off < IMM12_REACH {
            self.w(ADD_X_IMM12 | ((off as u32) << 10) | (base << 5) | xd);
        } else {
            self.mov_imm(SCRATCH_X10, off as u64);
            self.add_lsl(xd, base, SCRATCH_X10, 0);
        }
    }

    fn wrap(&self, batch: bool) -> Result<Vec<u32>, crate::JitError> {
        let used = |r: u32| (self.used_gpr & (1u32 << r)) != 0;
        let gpr_pairs = [
            (used(19) || used(20), STP_X19_X20_PRE, LDP_X19_X20_POST),
            (used(21) || used(22), STP_X21_X22_PRE, LDP_X21_X22_POST),
            (used(23) || used(24), STP_X23_X24_PRE, LDP_X23_X24_POST),
            (used(25) || used(26), STP_X25_X26_PRE, LDP_X25_X26_POST),
            (used(27) || used(28), STP_X27_X28_PRE, LDP_X27_X28_POST),
        ];
        let d_pairs = [
            (
                (self.used_d & (3u32 << 8)) != 0,
                STP_D8_D9_PRE,
                LDP_D8_D9_POST,
            ),
            (
                (self.used_d & (3u32 << 10)) != 0,
                STP_D10_D11_PRE,
                LDP_D10_D11_POST,
            ),
            (
                (self.used_d & (3u32 << 12)) != 0,
                STP_D12_D13_PRE,
                LDP_D12_D13_POST,
            ),
            (
                (self.used_d & (3u32 << 14)) != 0,
                STP_D14_D15_PRE,
                LDP_D14_D15_POST,
            ),
        ];
        let mut pro = A64::<L>::new(&[]);
        if self.has_calls {
            pro.w(STP_X29_X30_PRE);
            pro.w(MOV_X29_SP);
        }
        for &(save, stp, _) in &gpr_pairs {
            if save {
                pro.w(stp);
            }
        }
        for &(save, stp, _) in &d_pairs {
            if save {
                pro.w(stp);
            }
        }
        if batch {
            pro.w(SUB_SP_IMM12 | (BATCH_STACK_BYTES << 10));
            pro.ldst_imm(LDR_X_IMM, SCRATCH_X10, 0, BATCH_COUNT_OFF);
            pro.ldst_imm(STR_X_IMM, SCRATCH_X10, SP_REG, 0);
            if used(INPUTS) {
                pro.ldst_imm(LDR_X_IMM, SCRATCH_X10, 0, BATCH_IN_STRIDE_OFF);
                pro.ldst_imm(STR_X_IMM, SCRATCH_X10, SP_REG, 8);
            }
            if used(OUTPUT) {
                pro.ldst_imm(LDR_X_IMM, SCRATCH_X10, 0, BATCH_OUT_STRIDE_OFF);
                pro.ldst_imm(STR_X_IMM, SCRATCH_X10, SP_REG, 16);
            }
            if used(WORK) {
                pro.ldst_imm(LDR_X_IMM, WORK, 0, BATCH_WORK_OFF);
            }
            if used(INPUTS) {
                pro.ldst_imm(LDR_X_IMM, INPUTS, 0, BATCH_INPUTS_OFF);
            }
            if used(LAYOUT) {
                pro.ldst_imm(LDR_X_IMM, LAYOUT, 0, BATCH_LAYOUT_OFF);
            }
            if used(OUTPUT) {
                pro.ldst_imm(LDR_X_IMM, OUTPUT, 0, BATCH_OUTPUT_OFF);
            }
        } else {
            if used(WORK) {
                pro.w(MOV_X19_X0);
            }
            if used(INPUTS) {
                pro.w(MOV_X20_X1);
            }
            if used(LAYOUT) {
                pro.w(MOV_X21_X2);
            }
            if used(OUTPUT) {
                pro.w(MOV_X28_X3);
            }
        }
        for k in 0..self.hot.len() {
            let a = self.hot[k] as usize as u64;
            pro.mov_imm(FIRST_HOT_REG + k as u32, a);
        }
        let emit_epi = |out: &mut Vec<u32>, loop_top: usize| -> Result<(), crate::JitError> {
            let mut epi = A64::<L>::new(&[]);
            if batch {
                if used(INPUTS) {
                    epi.ldst_imm(LDR_X_IMM, SCRATCH_X10, SP_REG, 8);
                    epi.add_lsl(INPUTS, INPUTS, SCRATCH_X10, 0);
                }
                if used(OUTPUT) {
                    epi.ldst_imm(LDR_X_IMM, SCRATCH_X10, SP_REG, 16);
                    epi.add_lsl(OUTPUT, OUTPUT, SCRATCH_X10, 0);
                }
                epi.ldst_imm(LDR_X_IMM, SCRATCH_X10, SP_REG, 0);
                epi.w(SUBS_X_IMM1 | (SCRATCH_X10 << 5) | SCRATCH_X10);
                epi.ldst_imm(STR_X_IMM, SCRATCH_X10, SP_REG, 0);
                let branch_at = out.len() + epi.code.len();
                let rel = loop_top as isize - branch_at as isize;
                if rel.unsigned_abs() > MAX_IMM19 {
                    return Err(crate::JitError::Codegen(
                        "batch loop exceeds a 19-bit branch".into(),
                    ));
                }
                epi.w(B_NE | (((rel as i32 as u32) & 0x7_FFFF) << 5));
                epi.w(ADD_SP_IMM12 | (BATCH_STACK_BYTES << 10));
            }
            for &(save, _, ldp) in d_pairs.iter().rev() {
                if save {
                    epi.w(ldp);
                }
            }
            for &(save, _, ldp) in gpr_pairs.iter().rev() {
                if save {
                    epi.w(ldp);
                }
            }
            if self.has_calls {
                epi.w(LDP_X29_X30_POST);
            }
            epi.w(RET);
            out.extend_from_slice(&epi.code);
            Ok(())
        };
        let mut out = pro.code.clone();
        let body_start = out.len();
        out.extend_from_slice(&self.code);
        emit_epi(&mut out, body_start)?;
        if self.pool.is_empty() {
            return Ok(out);
        }
        while !out.len().is_multiple_of(Self::POOL_WORDS) {
            out.push(NOP);
        }
        let pool_start = out.len();
        let all_fit = self.fixups.iter().all(|fix| {
            (pool_start + Self::POOL_WORDS * fix.constant) - (body_start + fix.insn_at) <= MAX_IMM19
        });
        if all_fit {
            for &c in &self.pool {
                for _ in 0..L {
                    out.push(c as u32);
                    out.push((c >> 32) as u32);
                }
            }
            for fix in &self.fixups {
                let rel =
                    (pool_start + Self::POOL_WORDS * fix.constant) - (body_start + fix.insn_at);
                out[body_start + fix.insn_at] |= ((rel as u32) & 0x7_FFFF) << 5;
            }
            return Ok(out);
        }
        out.truncate(body_start);
        let mut cursor = 0usize;
        let mut mat = A64::<L>::new(&[]);
        for fix in &self.fixups {
            out.extend_from_slice(&self.code[cursor..fix.insn_at]);
            mat.code.clear();
            mat.mov_imm(SCRATCH_X10, self.pool[fix.constant]);
            if L == 1 {
                mat.float_of(fix.rd, SCRATCH_X10);
            } else {
                mat.dup_2d_gpr(fix.rd, SCRATCH_X10);
            }
            out.extend_from_slice(&mat.code);
            cursor = fix.insn_at + 1;
        }
        out.extend_from_slice(&self.code[cursor..]);
        emit_epi(&mut out, body_start)?;
        Ok(out)
    }
}

impl<const L: usize> ExpLnBackend for A64<L> {
    type Val = u8;
    type Reg = u8;
    type GuardSkip = ();

    fn bin(&mut self, op: ExpLnOp, d: u8, a: u8, b: ExpLnArg<u8>) -> u8 {
        let op = match op {
            ExpLnOp::Add => Arith::Add,
            ExpLnOp::Sub => Arith::Sub,
            ExpLnOp::Mul => Arith::Mul,
        };
        let b = match b {
            ExpLnArg::V(r) => r,
            ExpLnArg::C(c) => {
                self.fconst(D0 as u8, c);
                D0 as u8
            }
        };
        self.arith(op, d, a, b);
        d
    }
    fn madd(&mut self, d: u8, a: u8, b: ExpLnArg<u8>, c: ExpLnArg<u8>) -> u8 {
        let b = match b {
            ExpLnArg::V(r) => r as u32,
            ExpLnArg::C(v) => {
                self.fconst(D0 as u8, v);
                D0
            }
        };
        let c = match c {
            ExpLnArg::V(r) => r as u32,
            ExpLnArg::C(v) => {
                self.fconst(D1 as u8, v);
                D1
            }
        };
        self.emit_fmadd(d as u32, a as u32, b, c);
        d
    }
    fn exp_table_scale(&mut self, t: u8, tail: u8, scale: u8, _tmp1: u8, _tmp2: u8) -> (u8, u8) {
        if L == 1 {
            let ki = G0;
            self.bits_of(ki, t as u32);
            let row = G1;
            self.ubfx(row, ki, 0, EXP_TABLE_BITS);
            self.mov_imm(G2, EXP_TABLE.as_ptr() as u64);
            self.add_lsl(row, G2, row, EXP_ROW_SHIFT);
            self.ldp(tail as u32, scale as u32, row, 0);
            self.lsl(ki, ki, EXP_SHIFT);
            self.bits_of(G2, scale as u32);
            self.add_lsl(G2, G2, ki, 0);
            self.float_of(scale as u32, G2);
        } else {
            self.mov_imm(G3, EXP_TABLE.as_ptr() as u64);
            for lane in 0..L as u32 {
                let ki = G0;
                self.umov_lane_gpr(ki, t as u32, lane);
                let row = G1;
                self.ubfx(row, ki, 0, EXP_TABLE_BITS);
                self.add_lsl(row, G3, row, EXP_ROW_SHIFT);
                self.ldst_imm(LDR_X_IMM, G2, row, 0);
                self.ins_lane_gpr(tail as u32, lane, G2);
                self.ldst_imm(LDR_X_IMM, G2, row, F64_BYTES);
                self.lsl(ki, ki, EXP_SHIFT);
                self.add_lsl(G2, G2, ki, 0);
                self.ins_lane_gpr(scale as u32, lane, G2);
            }
        }
        (tail, scale)
    }
    fn ln_table_reduce(
        &mut self,
        x: u8,
        [kd, z, invc, c_row, logc_hi, logc_lo]: [u8; 6],
    ) -> [u8; 6] {
        if L == 1 {
            let ix = G0;
            self.bits_of(ix, x as u32);
            let tmp = G1;
            self.mov_imm(tmp, LN_OFF);
            self.sub_x(tmp, ix, tmp);
            let k_int = G2;
            self.bfm(true, k_int, tmp, F64_FRAC_BITS, u64::BITS - 1);
            self.w(SCVTF_D_FROM_X | (k_int << 5) | kd as u32);
            self.lsl(G2, k_int, F64_FRAC_BITS);
            self.sub_x(G2, ix, G2);
            self.float_of(z as u32, G2);
            let row = G2;
            self.ubfx(row, tmp, LN_SHIFT, LN_TABLE_BITS);
            self.mov_imm(G3, LN_TABLE.as_ptr() as u64);
            self.add_lsl(row, G3, row, LN_ROW_SHIFT);
            self.ldp(invc as u32, c_row as u32, row, 0);
            self.ldp(logc_hi as u32, logc_lo as u32, row, 2 * F64_BYTES);
        } else {
            self.mov_imm(G3, LN_TABLE.as_ptr() as u64);
            for lane in 0..L as u32 {
                let ix = G0;
                self.umov_lane_gpr(ix, x as u32, lane);
                let tmp = G1;
                self.mov_imm(tmp, LN_OFF);
                self.sub_x(tmp, ix, tmp);
                let k_int = G2;
                self.bfm(true, k_int, tmp, F64_FRAC_BITS, u64::BITS - 1);
                self.ins_lane_gpr(kd as u32, lane, k_int);
                self.lsl(G2, k_int, F64_FRAC_BITS);
                self.sub_x(G2, ix, G2);
                self.ins_lane_gpr(z as u32, lane, G2);
                let row = G2;
                self.ubfx(row, tmp, LN_SHIFT, LN_TABLE_BITS);
                self.add_lsl(row, G3, row, LN_ROW_SHIFT);
                for (k, reg) in [invc, c_row, logc_hi, logc_lo].into_iter().enumerate() {
                    self.ldst_imm(LDR_X_IMM, G0, row, k * F64_BYTES);
                    self.ins_lane_gpr(reg as u32, lane, G0);
                }
            }
            self.funary(SCVTF_2D, kd as u32, kd as u32);
        }
        [kd, z, invc, c_row, logc_hi, logc_lo]
    }
    fn begin_exp_guards(&mut self, _x: u8) {}
    fn end_exp_guards(&mut self, (): ()) {}
    fn guard(&mut self, d: u8, v: u8, x: u8, g: ExpLnGuard<u8>) -> u8 {
        if L == 1 {
            match g {
                ExpLnGuard::ZeroIfLt(c) => {
                    self.fconst(D0 as u8, c);
                    self.float_of(D1, XZR);
                    self.fcmp(x as u32, D0);
                    self.fcsel(d as u32, D1, v as u32, COND_MI_LT);
                }
                ExpLnGuard::XIfNan => {
                    self.fcmp(x as u32, x as u32);
                    self.fcsel(d as u32, x as u32, v as u32, COND_VS_UNORDERED);
                }
                ExpLnGuard::IfGt(c, t) => {
                    self.fconst(D0 as u8, c);
                    self.fcmp(x as u32, D0);
                    self.fcsel(d as u32, t as u32, v as u32, COND_GT);
                }
                ExpLnGuard::XIfNlt(c) => {
                    self.fconst(D0 as u8, c);
                    self.fcmp(x as u32, D0);
                    self.fcsel(d as u32, x as u32, v as u32, COND_PL_NOT_LT);
                }
                ExpLnGuard::CIfLe(c, repl) => {
                    self.fconst(D0 as u8, c);
                    self.fconst(D1 as u8, repl);
                    self.fcmp(x as u32, D0);
                    self.fcsel(d as u32, D1, v as u32, COND_LS_LE);
                }
            }
        } else {
            match g {
                ExpLnGuard::ZeroIfLt(c) => {
                    self.fconst(D0 as u8, c);
                    self.fbin(FCMGT_2D, D0, D0, x as u32);
                    self.fbin(BIC_16B, d as u32, v as u32, D0);
                }
                ExpLnGuard::XIfNan => {
                    self.fbin(FCMEQ_2D, D0, x as u32, x as u32);
                    self.fbin(BSL_16B, D0, v as u32, x as u32);
                    self.mov(d, D0 as u8);
                }
                ExpLnGuard::IfGt(c, t) => {
                    self.fconst(D0 as u8, c);
                    self.fbin(FCMGT_2D, D0, x as u32, D0);
                    self.fbin(BSL_16B, D0, t as u32, v as u32);
                    self.mov(d, D0 as u8);
                }
                ExpLnGuard::XIfNlt(c) => {
                    self.fconst(D0 as u8, c);
                    self.fbin(FCMGT_2D, D0, D0, x as u32);
                    self.fbin(BSL_16B, D0, v as u32, x as u32);
                    self.mov(d, D0 as u8);
                }
                ExpLnGuard::CIfLe(c, repl) => {
                    self.fconst(D0 as u8, c);
                    self.fconst(D1 as u8, repl);
                    self.fbin(FCMGE_2D, D0, D0, x as u32);
                    self.fbin(BSL_16B, D0, D1, v as u32);
                    self.mov(d, D0 as u8);
                }
            }
        }
        d
    }
}

const G0: u32 = 12;
const G1: u32 = 13;
const G2: u32 = 14;
const G3: u32 = 15;
const F64_BYTES: usize = std::mem::size_of::<f64>();
const EXP_ROW_VALUES: usize = 2;
const LN_ROW_VALUES: usize = 4;
const EXP_ROW_SHIFT: u32 = (EXP_ROW_VALUES * F64_BYTES).trailing_zeros();
const LN_ROW_SHIFT: u32 = (LN_ROW_VALUES * F64_BYTES).trailing_zeros();

impl<const L: usize> Isa for A64<L> {
    const LANES: usize = L;
    const CACHE: &'static [u8] = if L == 1 {
        &[
            8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
            30, 31,
        ]
    } else {
        &[
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 4, 5, 6, 7,
        ]
    };
    const SAVED: usize = if L == 1 { 8 } else { 0 };
    const RESULT: u8 = D0 as u8;

    fn new(hot: &[*const ()]) -> A64<L> {
        assert!(matches!(L, 1 | 2), "one or two lanes on AArch64");
        let hot: Vec<*const ()> = hot.iter().copied().take(HOT_REGS).collect();
        let mut used_gpr = 0u32;
        for k in 0..hot.len() {
            used_gpr |= 1u32 << (FIRST_HOT_REG + k as u32);
        }
        A64 {
            code: Vec::with_capacity(4096),
            pool: Vec::new(),
            fixups: Vec::new(),
            window_base_in_caller_saved_x9: None,
            hot,
            used_gpr,
            used_d: 0,
            has_calls: false,
        }
    }
    fn finish(self, with_batch: bool) -> Result<(Vec<u8>, Option<usize>), crate::JitError> {
        let mut words = self.wrap(false)?;
        if !with_batch {
            return Ok((words.iter().flat_map(|w| w.to_le_bytes()).collect(), None));
        }
        while !words.len().is_multiple_of(Self::POOL_WORDS) {
            words.push(NOP);
        }
        let batch_off = words.len() * INSN_BYTES;
        words.extend_from_slice(&self.wrap(true)?);
        Ok((
            words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            Some(batch_off),
        ))
    }

    fn load(&mut self, r: u8, base: Base, off: usize) {
        self.load_or_store(false, r, base, off);
    }
    fn store(&mut self, r: u8, base: Base, off: usize) {
        self.load_or_store(true, r, base, off);
    }
    fn fconst(&mut self, r: u8, v: f64) {
        self.touch_d(r);
        let bits = v.to_bits();
        if bits == 0 {
            if L == 1 {
                self.float_of(r as u32, XZR);
            } else {
                self.w(MOVI_2D_ZERO | r as u32);
            }
            return;
        }
        let k = match self.pool.iter().position(|&c| c == bits) {
            Some(k) => k,
            None => {
                self.pool.push(bits);
                self.pool.len() - 1
            }
        };
        let insn_at = self.code.len();
        self.w(Self::LDR_LITERAL | r as u32);
        self.fixups.push(LiteralFixup {
            insn_at,
            constant: k,
            rd: r as u32,
        });
    }
    fn mov(&mut self, d: u8, a: u8) {
        if d != a {
            self.touch_d(d);
            if L == 1 {
                self.funary(FMOV_D, d as u32, a as u32);
            } else {
                self.fbin(ORR_16B, d as u32, a as u32, a as u32);
            }
        }
    }

    fn arith(&mut self, op: Arith, d: u8, a: u8, b: u8) {
        self.touch_d(d);
        let opc = match (L == 1, op) {
            (true, Arith::Add) => FADD_D,
            (true, Arith::Sub) => FSUB_D,
            (true, Arith::Mul) => FMUL_D,
            (true, Arith::Div) => FDIV_D,
            (false, Arith::Add) => FADD_2D,
            (false, Arith::Sub) => FSUB_2D,
            (false, Arith::Mul) => FMUL_2D,
            (false, Arith::Div) => FDIV_2D,
        };
        self.fbin(opc, d as u32, a as u32, b as u32);
    }
    fn has_fma(&self) -> bool {
        true
    }
    fn fmadd(&mut self, dst: u8, a: u8, b: u8, c: u8) {
        self.touch_d(dst);
        self.emit_fmadd(dst as u32, a as u32, b as u32, c as u32);
    }
    fn neg(&mut self, d: u8, a: u8) {
        self.emit_unary(d, a, FNEG_D, FNEG_2D)
    }
    const MINMAX: bool = true;
    // https://github.com/milanofthe/rsdag/issues/240
    fn minmax(&mut self, op: ReduceOp, d: u8, a: u8, b: u8) {
        self.touch_d(d);
        let opc = match (L == 1, op) {
            (true, ReduceOp::Min) => FMINNM_D,
            (true, _) => FMAXNM_D,
            (false, ReduceOp::Min) => FMINNM_2D,
            (false, _) => FMAXNM_2D,
        };
        self.fbin(opc, d as u32, a as u32, b as u32);
    }
    fn abs(&mut self, d: u8, a: u8) {
        self.emit_unary(d, a, FABS_D, FABS_2D)
    }
    fn sqrt(&mut self, d: u8, a: u8) {
        self.emit_unary(d, a, FSQRT_D, FSQRT_2D)
    }
    fn round_inline() -> bool {
        true
    }
    fn round(&mut self, mode: Round, d: u8, a: u8) {
        self.touch_d(d);
        let opc = match (L == 1, mode) {
            (true, Round::Floor) => FRINTM_D,
            (true, Round::Ceil) => FRINTP_D,
            (true, Round::Trunc) => FRINTZ_D,
            (false, Round::Floor) => FRINTM_2D,
            (false, Round::Ceil) => FRINTP_2D,
            (false, Round::Trunc) => FRINTZ_2D,
        };
        self.funary(opc, d as u32, a as u32);
    }

    fn cmp_select(&mut self, op: CmpOp, a: u8, b: u8, t: u8, e: u8, d: u8) {
        self.touch_d(d);
        if L == 1 {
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
        } else if d != t && d != e {
            self.cmp_mask_2d(op, a as u32, b as u32, d as u32);
            self.fbin(BSL_16B, d as u32, t as u32, e as u32);
        } else {
            self.cmp_mask_2d(op, a as u32, b as u32, D0);
            self.fbin(BSL_16B, D0, t as u32, e as u32);
            self.mov(d, D0 as u8);
        }
    }
    fn cmp_flag(&mut self, op: CmpOp, a: u8, b: u8, d: u8) {
        self.touch_d(d);
        if L == 1 {
            self.fconst(D0 as u8, 1.0);
            self.float_of(D1, XZR);
            self.cmp_select(op, a, b, D0 as u8, D1 as u8, d);
        } else {
            self.cmp_mask_2d(op, a as u32, b as u32, D0);
            self.fconst(D1 as u8, 1.0);
            self.fbin(AND_16B, d as u32, D0, D1);
        }
    }
    fn select_nz(&mut self, c: u8, t: u8, e: u8, d: u8) {
        self.touch_d(d);
        if L == 1 {
            self.w(FCMP_D_ZERO | ((c as u32) << 5));
            self.fcsel(d as u32, t as u32, e as u32, COND_NE_TRUE_ON_NAN);
        } else if d != t && d != e {
            self.funary(FCMEQ_2D_ZERO, d as u32, c as u32);
            self.fbin(BSL_16B, d as u32, e as u32, t as u32);
        } else {
            self.funary(FCMEQ_2D_ZERO, D0, c as u32);
            self.fbin(BSL_16B, D0, e as u32, t as u32);
            self.mov(d, D0 as u8);
        }
    }
    fn exp_ln(&mut self, ln: bool, d: u8, x: u8, t: [u8; 5]) {
        self.touch_d(d);
        t.into_iter().for_each(|r| self.touch_d(r));
        emit_exp_ln::<_, true>(self, ln, x, d, t, D2 as u8);
    }

    fn call(&mut self, addr: *const (), args: &[Arg]) {
        self.has_calls = true;
        let (mut next_float_reg, mut next_int_reg) = (0u8, 0u32);
        for arg in args {
            match *arg {
                Arg::F(r) => {
                    assert!(L == 1, "lane host calls pass pointers, not float registers");
                    self.mov(next_float_reg, r);
                    next_float_reg += 1;
                }
                Arg::I(iarg) => {
                    let xk = next_int_reg;
                    next_int_reg += 1;
                    match iarg {
                        IArg::Imm(v) => self.mov_imm(xk, v),
                        IArg::WorkAddr(off) => self.add_base_off(xk, WORK, off),
                        IArg::InputAddr(off) => self.add_base_off(xk, INPUTS, off),
                        IArg::Layout => {
                            self.touch_gpr(LAYOUT);
                            self.w(MOV_X_REG | (LAYOUT << 16) | xk);
                        }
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fconst_uses_pc_relative_literal_pool_and_deduplicates() {
        let mut a = A64::<1>::new(&[]);
        a.fconst(8, 1.5);
        a.fconst(9, 1.5);
        a.fconst(10, -2.25);
        assert_eq!(a.pool.len(), 2);
        assert_eq!(a.fixups.len(), 3);
        let words = a.wrap(false).expect("wrap");
        assert!(words.len().is_multiple_of(2), "pool is 8-byte aligned");
        let pool_start = words.len() - 2 * a.pool.len();
        let read_pool = |idx: usize| -> u64 {
            let lo = u64::from(words[pool_start + 2 * idx]);
            let hi = u64::from(words[pool_start + 2 * idx + 1]);
            lo | (hi << 32)
        };
        assert_eq!(read_pool(0), 1.5f64.to_bits());
        assert_eq!(read_pool(1), (-2.25f64).to_bits());
        let ldr_indices: Vec<usize> = words[..pool_start]
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| ((w & 0xFF00_0000) == LDR_D_LITERAL).then_some(i))
            .collect();
        assert_eq!(ldr_indices.len(), 3);
        let expected_targets = [pool_start, pool_start, pool_start + 2];
        for (&at, &target) in ldr_indices.iter().zip(&expected_targets) {
            let imm19 = ((words[at] >> 5) & 0x7_FFFF) as usize;
            assert_eq!(at + imm19, target);
        }
    }

    #[test]
    fn fconst_falls_back_when_chunk_exceeds_literal_range() {
        let mut a = A64::<1>::new(&[]);
        a.fconst(8, 3.25);
        a.code.resize(MAX_IMM19 + 8, NOP);
        let words = a.wrap(false).expect("wrap");
        assert!(
            words.iter().all(|&w| (w & 0xFF00_0000) != LDR_D_LITERAL),
            "fallback emits movz/movk + fmov instead of LDR literal"
        );
    }

    #[test]
    fn neon_two_lane_pool_is_sixteen_byte_aligned_and_replicated() {
        let mut a = A64::<2>::new(&[]);
        a.fconst(16, 1.5);
        a.fconst(17, -2.25);
        let words = a.wrap(false).expect("wrap");
        assert!(words.len().is_multiple_of(4), "pool is 16-byte aligned");
        let pool_start = words.len() - 4 * a.pool.len();
        let read_lane = |entry: usize, lane: usize| -> u64 {
            let base = pool_start + 4 * entry + 2 * lane;
            u64::from(words[base]) | (u64::from(words[base + 1]) << 32)
        };
        assert_eq!(read_lane(0, 0), 1.5f64.to_bits());
        assert_eq!(read_lane(0, 1), 1.5f64.to_bits());
        assert_eq!(read_lane(1, 0), (-2.25f64).to_bits());
        assert_eq!(read_lane(1, 1), (-2.25f64).to_bits());
        assert_eq!(A64::<2>::SAVED, 0);
    }
}
