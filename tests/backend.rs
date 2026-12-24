//! Fail-closed backend tier verification for forced-tier and Intel SDE coverage
//! runs. When `AG_CODES_REQUIRE_TIER` is set, asserts that `fgf` actually
//! resolved the requested tier for the field presentations this crate's codecs
//! run over, rather than silently downgrading.

#![forbid(unsafe_code)]

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::binary::{AES, Polynomial as BinaryPoly, RS, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::Goldilocks;
    use fgf::{Backend, FiniteField};

    type Gf8Rs = FiniteField<2, 8, BinaryPoly<RS>>;
    type Gf8Aes = FiniteField<2, 8, BinaryPoly<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    let Ok(requested) = std::env::var("AG_CODES_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown AG_CODES_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8Rs>(),
        tier,
        "Gf8Rs resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8Rs>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8Aes>(),
        tier,
        "Gf8Aes resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8Aes>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );
    let expected_prime = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Goldilocks>(),
        expected_prime,
        "Goldilocks resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Goldilocks>().name(),
        expected_prime.name()
    );
}
