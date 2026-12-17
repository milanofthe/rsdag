//! The dense kernels hold their contracts on every shape (chunked, with
//! tails, with remainder rows and columns, on values whose rounding differs
//! between folds), on whichever vector path the machine takes (`RSDAG_SSE2`
//! selects the two-lane one on x86-64): the dot is the reduction's fold
//! over the products and a matrix product is its entries as dots.

mod common;
use common::identical;

use rsdag_graph::semantics::{dot_slice, gemm, gemv, reduce_slice};
use rsdag_graph::ReduceOp;
use rsdag_synth::Spec;

fn values(rng: &mut rsdag_synth::Rng, len: usize) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let v = rng.val() - 0.5;
            let scale = 10f64.powi((rng.val() * 8.0) as i32 - 4);
            v * scale
        })
        .collect()
}

#[test]
fn the_dot_is_the_sum_fold_of_the_products() {
    let mut rng = Spec::new(3).rng();
    for n in 0..70 {
        let a = values(&mut rng, n);
        let b = values(&mut rng, n);
        let products: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        assert_eq!(
            dot_slice(&a, &b).to_bits(),
            reduce_slice(ReduceOp::Sum, &products).to_bits(),
            "n {n}"
        );
    }
}

#[test]
fn gemv_rows_are_dots() {
    let mut rng = Spec::new(4).rng();
    for (m, n) in (0..11)
        .flat_map(|m| (0..13).map(move |n| (m, n)))
        .chain([(37, 129), (100, 100)])
    {
        let a = values(&mut rng, m * n);
        let x = values(&mut rng, n);
        let mut y = vec![0.0; m];
        gemv(&a, &x, m, n, &mut y);
        let rows: Vec<f64> = (0..m).map(|i| dot_slice(&a[i * n..][..n], &x)).collect();
        assert!(identical(&y, &rows), "m {m} n {n}");
    }
}

#[test]
fn gemm_entries_are_dots() {
    let mut rng = Spec::new(5).rng();
    let shapes = (0..7)
        .flat_map(|m| (0..18).flat_map(move |k| (0..10).map(move |n| (m, k, n))))
        .chain([
            (9, 33, 7),
            (16, 64, 16),
            (33, 17, 6),
            (5, 16, 64),
            (3, 8, 128),
        ]);
    for (m, k, n) in shapes {
        let a = values(&mut rng, m * k);
        let b = values(&mut rng, n * k);
        let mut c = vec![0.0; m * n];
        gemm(&a, &b, m, k, n, &mut c);
        let entries: Vec<f64> = (0..m * n)
            .map(|e| dot_slice(&a[e / n * k..][..k], &b[e % n * k..][..k]))
            .collect();
        assert!(identical(&c, &entries), "m {m} k {k} n {n}");
    }
}
