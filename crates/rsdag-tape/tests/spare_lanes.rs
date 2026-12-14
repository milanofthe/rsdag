//! A block that is not full leaves its spare lanes as the thread's scratch
//! held them: whatever they hold, the instances' outputs are the same.

mod common;
use common::{circuit, exp_ln_device, same};

use rsdag_graph::Instances;
use rsdag_synth::{cases, inputs, Spec, Vocabulary};
use rsdag_tape::{Cache, Program, Tape};

const POISONS: [f64; 6] = [
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE / 1024.0,
    1e308,
    -1e308,
];

fn fill_this_threads_scratch(len: usize, v: f64) {
    rsdag_graph::scratch::with_len(len, v, |b| b.fill(v));
}

fn fill_the_threads_scratch_buffers(depth: usize, len: usize, v: f64) {
    if depth > 0 {
        rsdag_graph::scratch::with_len(len, v, |b| {
            b.fill(v);
            fill_the_threads_scratch_buffers(depth - 1, len, v);
        });
    }
}

#[test]
fn spare_lanes_holding_any_value_leave_the_instances_bit_for_bit() {
    assert!(POISONS[3] != 0.0 && POISONS[3].is_subnormal());
    for case in cases(0..10, |seed| {
        Spec::new(seed)
            .steps(30 + 7 * seed as usize)
            .params(3)
            .outputs(2)
            .vocab(Vocabulary::Full)
    }) {
        let tape = &case.tape;
        assert!(tape.batch_lanes() > 1, "seed {}: blocks", case.seed);
        let stride = case.rows[0].len();
        let n_out = tape.out_len();
        let mut rng = case.spec.rng();
        let rows: Vec<f64> = (0..15).flat_map(|_| inputs(&mut rng, stride)).collect();
        let scratch_len = 64 * (tape.work_len() + stride);
        for n in [3, 5, 7, 9, 12, 15] {
            let flat = &rows[..n * stride];
            let at = Instances::first(n, stride, 0);
            let mut clean = vec![0.0; n * n_out];
            fill_this_threads_scratch(scratch_len, 0.0);
            tape.eval_batch(flat, &mut clean, n_out, &at);
            let mut one = vec![0.0; n_out];
            let mut work = vec![0.0; tape.work_len()];
            for (k, ins) in flat.chunks_exact(stride).enumerate() {
                tape.eval_into(ins, &mut work, &mut one);
                let got = &clean[k * n_out..(k + 1) * n_out];
                assert!(same(got, &one), "seed {} n {n}: instance {k}", case.seed);
            }
            for v in POISONS {
                let mut out = vec![0.0; n * n_out];
                fill_this_threads_scratch(scratch_len, v);
                tape.eval_batch(flat, &mut out, n_out, &at);
                let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&out),
                    bits(&clean),
                    "seed {} n {n}: spare lanes {v:e}",
                    case.seed
                );
            }
        }
    }
}

#[test]
fn spare_lanes_of_a_body_batch_leave_its_main_phase_bit_for_bit() {
    for n in [3, 5, 9, 12] {
        let c = circuit(n, |g| exp_ln_device(g, 2), &["p"]);
        let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &Cache::new());
        let x: Vec<f64> = (0..c.syms.len()).map(|k| 0.3 + 0.07 * k as f64).collect();
        let (mut work, mut clean, mut out) = (Vec::new(), Vec::new(), Vec::new());
        tape.eval_prolog(&x, &mut work);
        fill_the_threads_scratch_buffers(4, 1 << 16, 0.0);
        tape.eval_main(&x, &mut work, &mut clean);
        let mut whole = Vec::new();
        tape.eval(&x, &mut Vec::new(), &mut whole);
        assert!(same(&clean, &whole), "n {n}: main phase as the whole");
        for v in POISONS {
            fill_the_threads_scratch_buffers(4, 1 << 16, v);
            tape.eval_main(&x, &mut work, &mut out);
            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out), bits(&clean), "n {n}: spare lanes {v:e}");
        }
    }
}
