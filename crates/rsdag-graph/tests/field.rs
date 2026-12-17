use num_rational::BigRational;
use num_traits::{One, Zero};
use rsdag_graph::*;

#[test]
fn rational_powi_matches_repeated_multiplication() {
    let b = BigRational::from_ratio(3, 2);
    let mut acc = <BigRational as One>::one();
    for _ in 0..7 {
        acc = acc.mul(&b);
    }
    assert_eq!(b.powi(7), Some(acc.clone()));
    assert_eq!(b.powi(-7), Some(acc.recip()));
    assert_eq!(<BigRational as Zero>::zero().powi(-1), None);
}

#[test]
fn f64_field_canonicalizes_zero_and_nan() {
    assert_eq!(F64::new(-0.0), F64::new(0.0));
    assert!(F64::new(-0.0).is_zero());
    assert_eq!(F64::new(f64::NAN), F64::new(-f64::NAN));
    assert_ne!(F64::new(1.0), F64::new(1.0 + f64::EPSILON));
    assert_eq!(
        F64::from_f64(f64::INFINITY).map(|v| v.get()),
        Some(f64::INFINITY)
    );
}

#[cfg(feature = "serde")]
#[test]
fn f64_deserialize_canonicalizes_zero_and_nan() {
    use serde::de::value::{Error, U64Deserializer};
    use serde::Deserialize;

    let neg_zero = F64::deserialize(U64Deserializer::<Error>::new((-0.0_f64).to_bits())).unwrap();
    assert_eq!(neg_zero, F64::new(0.0));
    assert_eq!(neg_zero.get().to_bits(), 0.0_f64.to_bits());

    for raw_nan in [0x7ff8_0000_0000_1234_u64, 0xfff8_0000_0000_5678_u64] {
        let nan = F64::deserialize(U64Deserializer::<Error>::new(raw_nan)).unwrap();
        assert_eq!(nan, F64::new(f64::NAN));
        assert_eq!(nan.get().to_bits(), F64::new(f64::NAN).get().to_bits());
    }
}
