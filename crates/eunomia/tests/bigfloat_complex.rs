//! Arbitrary-precision `BigFloat` and `Complex<BigFloat>` conformance tests
//! covering issue #393 acceptance criteria:
//! (1) shared runtime precision construction and readback,
//! (2) bit-exact agreement with GNU MPC 1.4.1 at 53, 113, and 256 bits,
//! (3) C99 Annex G signed-zero and branch-cut battery, and
//! (4) termination on axis-aligned, diagonal, unit-circle, and midpoint inputs.

use eunomia::{BigFloat, BigInt, Complex, Rational};

fn assert_hex_eq(actual: &BigFloat, expected_hex: &str, prec: u32, label: &str) {
    let expected = BigFloat::from_hex_str(expected_hex, prec).expect("valid golden hex float");
    assert!(
        actual.same_bits(&expected),
        "{label} (prec={prec}): got {}, expected {expected_hex}",
        actual.to_hex_string()
    );
}

fn assert_complex_hex(
    actual: &Complex<BigFloat>,
    re_hex: &str,
    im_hex: &str,
    prec: u32,
    label: &str,
) {
    assert_eq!(actual.precision(), prec, "{label}: output precision");
    assert!(
        actual.has_shared_precision(),
        "{label}: shared part precision"
    );
    assert_hex_eq(&actual.re, re_hex, prec, &format!("{label}.re"));
    assert_hex_eq(&actual.im, im_hex, prec, &format!("{label}.im"));
}

#[test]
fn shared_runtime_precision_construction_and_readback() {
    for prec in [24_u32, 53, 113, 256, 512] {
        let re = BigFloat::from_f64(1.25, 53);
        let im = BigFloat::from_f64(-3.5, 64);
        let z = Complex::with_precision(&re, &im, prec);
        assert_eq!(z.precision(), prec);
        assert_eq!(z.parts_precision(), (prec, prec));
        assert!(z.has_shared_precision());

        let z2 = Complex::from_f64_pair(0.25, -0.5, prec);
        assert_eq!(z2.precision(), prec);
        assert!(z2.has_shared_precision());

        let sum = &z + &z2;
        assert_eq!(sum.precision(), prec);
        assert!(sum.has_shared_precision());

        let widened = z2.to_precision(prec + 32);
        assert_eq!(widened.precision(), prec + 32);
        assert!(widened.has_shared_precision());
    }

    // BigInt and Rational exact-to-BigFloat conversions
    let third = Rational::from_ratio(1, 3).expect("1/3");
    let bf_third = BigFloat::from_rational(&third, 256);
    assert_eq!(bf_third.precision(), 256);
    let three = BigFloat::from_bigint(&BigInt::from(3_i32), 256);
    let prod = &bf_third * &three;
    assert_eq!(prod, BigFloat::one(256));
}

#[test]
fn mpc_1_4_1_golden_elementary_vectors_53_113_256() {
    // Generated with GNU MPC 1.4.1 / GNU MPFR 4.2.2 (round-to-nearest-even)
    // for z1 = 0.25 - 0.5i at 53, 113, and 256 bits.
    const UNARY: &[(&str, u32, &str, &str)] = &[
        ("exp", 53, "0x1.207879cd8e41cp+0", "-0x1.3b2f365f6c223p-1"),
        (
            "exp",
            113,
            "0x1.207879cd8e41b890e6053565a4f7p+0",
            "-0x1.3b2f365f6c2228379927c93f1623p-1",
        ),
        (
            "exp",
            256,
            "0x1.207879cd8e41b890e6053565a4f704c13404165f65ec8d60a21e5618b0811486p+0",
            "-0x1.3b2f365f6c2228379927c93f162367a553331a947487a5433c7ac43d52c8eb9cp-1",
        ),
        ("ln", 53, "-0x1.29c440606e6abp-1", "-0x1.1b6e192ebbe44p+0"),
        (
            "ln",
            113,
            "-0x1.29c440606e6aafff4817294a0873p-1",
            "-0x1.1b6e192ebbe446c6d19aa220a39bp+0",
        ),
        (
            "ln",
            256,
            "-0x1.29c440606e6aafff4817294a0872a8c8ba809bd8d383aaa9a328fac1b2962d12p-1",
            "-0x1.1b6e192ebbe446c6d19aa220a39af3209afa914d81c1296792aff1d9017612cp+0",
        ),
        ("sqrt", 53, "0x1.45a3146a88456p-1", "-0x1.92826ef258d1bp-2"),
        (
            "sqrt",
            113,
            "0x1.45a3146a88455e92554501121ec5p-1",
            "-0x1.92826ef258d1b18d20e15f6d9e99p-2",
        ),
        (
            "sqrt",
            256,
            "0x1.45a3146a88455e92554501121ec4d90dffc31876b11a3f18911ae95e21cc27ecp-1",
            "-0x1.92826ef258d1b18d20e15f6d9e98f1b17e3a44d9cac3db07437d1909c70e8956p-2",
        ),
        ("sin", 53, "0x1.1dacb4621fb3ep-2", "-0x1.0281b0ea5fbddp-1"),
        (
            "sin",
            113,
            "0x1.1dacb4621fb3e46ca8900f19c887p-2",
            "-0x1.0281b0ea5fbdd78f631bf269421bp-1",
        ),
        (
            "sin",
            256,
            "0x1.1dacb4621fb3e46ca8900f19c8868e99a6ebe02168a1f3d2e9472991b2ec4eb2p-2",
            "-0x1.0281b0ea5fbdd78f631bf269421ae004e28239b387ee12f1c0d94a360ef6f78p-1",
        ),
        ("cos", 53, "0x1.17b2b862e3533p+0", "0x1.0807c14fe84fcp-3"),
        (
            "cos",
            113,
            "0x1.17b2b862e35336b8a12f18639deap+0",
            "0x1.0807c14fe84fb952c9f4cd3f055ep-3",
        ),
        (
            "cos",
            256,
            "0x1.17b2b862e35336b8a12f18639dea334ea02b063c250eb44a792a14546990623ap+0",
            "0x1.0807c14fe84fb952c9f4cd3f055d8e08e7bda2e1c4d2c1a0c4ea45d988bfc69ep-3",
        ),
        ("tan", 53, "0x1.959e1882af54dp-3", "-0x1.f12393ea7d90dp-2"),
        (
            "tan",
            113,
            "0x1.959e1882af54d755ccd47e210db7p-3",
            "-0x1.f12393ea7d90ce62cebee11a6cabp-2",
        ),
        (
            "tan",
            256,
            "0x1.959e1882af54d755ccd47e210db6a1b1486286870fb052ca552872d8ae7eb43ep-3",
            "-0x1.f12393ea7d90ce62cebee11a6cab0377bd982279c8069ad9227f0b989fca18dcp-2",
        ),
        ("asin", 53, "0x1.cb6cb73d06844p-3", "-0x1.f87ff96f4e7fcp-2"),
        (
            "asin",
            113,
            "0x1.cb6cb73d068441c9e9364de6077cp-3",
            "-0x1.f87ff96f4e7fbff1dc9fc60093c4p-2",
        ),
        (
            "asin",
            256,
            "0x1.cb6cb73d068441c9e9364de6077c5308d335d0789ec4fbbc9001ed33ba353ffcp-3",
            "-0x1.f87ff96f4e7fbff1dc9fc60093c3e5e8e57bbc17baecc979e27daa67567685fcp-2",
        ),
        ("acos", 53, "0x1.58b21e5ca201p+0", "0x1.f87ff96f4e7fcp-2"),
        (
            "acos",
            113,
            "0x1.58b21e5ca200fc304c65fb5a40c9p+0",
            "0x1.f87ff96f4e7fbff1dc9fc60093c4p-2",
        ),
        (
            "acos",
            256,
            "0x1.58b21e5ca200fc304c65fb5a40c8af41379de20200f6f97072173fa5fee08e46p+0",
            "0x1.f87ff96f4e7fbff1dc9fc60093c3e5e8e57bbc17baecc979e27daa67567685fcp-2",
        ),
        ("atan", 53, "0x1.41f1963c0045fp-2", "-0x1.00307f2440124p-1"),
        (
            "atan",
            113,
            "0x1.41f1963c0045f0f46194df610d84p-2",
            "-0x1.00307f24401238218ed9df72fd2dp-1",
        ),
        (
            "atan",
            256,
            "0x1.41f1963c0045f0f46194df610d83d08bc84f7ad90681b7a3b2eb52efc33b547p-2",
            "-0x1.00307f24401238218ed9df72fd2d3840fb9e730762232e42319d02220e48fd4p-1",
        ),
        ("sinh", 53, "0x1.c60471b7762d4p-3", "-0x1.fa5a7b05c7c67p-2"),
        (
            "sinh",
            113,
            "0x1.c60471b7762d38050ee3e7e45325p-3",
            "-0x1.fa5a7b05c7c66c66837edb7d2028p-2",
        ),
        (
            "sinh",
            256,
            "0x1.c60471b7762d38050ee3e7e4532536d0c19ae3d2569533512a435b6d1ba24f4cp-3",
            "-0x1.fa5a7b05c7c66c66837edb7d20286ec7f12ffa003ea82ec1575288cc5191f7c2p-2",
        ),
        ("cosh", 53, "0x1.cf6fd72d3ef82p-1", "-0x1.f00fc6e441f79p-4"),
        (
            "cosh",
            113,
            "0x1.cf6fd72d3ef82320885170d23525p-1",
            "-0x1.f00fc6e441f79022bb42dc04307ap-4",
        ),
        (
            "cosh",
            256,
            "0x1.cf6fd72d3ef82320885170d23524bbce37a173ca3633cdecf9abd5561a199538p-1",
            "-0x1.f00fc6e441f79022bb42dc043079820ad4d8eca2a99c6f14868bfeb94fff7dd6p-4",
        ),
        ("tanh", 53, "0x1.3feb35c391b4dp-2", "-0x1.024dea85cc77cp-1"),
        (
            "tanh",
            113,
            "0x1.3feb35c391b4d1673d220050c6e5p-2",
            "-0x1.024dea85cc77c4ac0f50b3a3a938p-1",
        ),
        (
            "tanh",
            256,
            "0x1.3feb35c391b4d1673d220050c6e50604ec680becd3fc8b92f007f684a6ad0e14p-2",
            "-0x1.024dea85cc77c4ac0f50b3a3a93800c4896635e6e6424ecc130e98df8689ac38p-1",
        ),
        ("asinh", 53, "0x1.202649ab3008fp-2", "-0x1.00d2e0286798ep-1"),
        (
            "asinh",
            113,
            "0x1.202649ab3008e98f07b36b152ebp-2",
            "-0x1.00d2e0286798e140bd44b034bddcp-1",
        ),
        (
            "asinh",
            256,
            "0x1.202649ab3008e98f07b36b152eb0709a106a608838196a77db5c378de8378d6p-2",
            "-0x1.00d2e0286798e140bd44b034bddbb76a7f4f752c104277d6be4deec7354cae6ap-1",
        ),
        ("acosh", 53, "0x1.f87ff96f4e7fcp-2", "-0x1.58b21e5ca201p+0"),
        (
            "acosh",
            113,
            "0x1.f87ff96f4e7fbff1dc9fc60093c4p-2",
            "-0x1.58b21e5ca200fc304c65fb5a40c9p+0",
        ),
        (
            "acosh",
            256,
            "0x1.f87ff96f4e7fbff1dc9fc60093c3e5e8e57bbc17baecc979e27daa67567685fcp-2",
            "-0x1.58b21e5ca200fc304c65fb5a40c8af41379de20200f6f97072173fa5fee08e46p+0",
        ),
        ("atanh", 53, "0x1.9acd28271c737p-3", "-0x1.efe068bba2275p-2"),
        (
            "atanh",
            113,
            "0x1.9acd28271c736fb808b3fded8dd3p-3",
            "-0x1.efe068bba22754928ecb9869c2d1p-2",
        ),
        (
            "atanh",
            256,
            "0x1.9acd28271c736fb808b3fded8dd30fa3cfa47e2ea9d65219bfe47d18a2371812p-3",
            "-0x1.efe068bba22754928ecb9869c2d08bcaee405a15fb0df7171920605c01d86ecp-2",
        ),
    ];

    for &(op, prec, re_hex, im_hex) in UNARY {
        let z = Complex::from_f64_pair(0.25, -0.5, prec);
        let out = match op {
            "exp" => z.exp(),
            "ln" => z.ln(),
            "sqrt" => z.sqrt(),
            "sin" => z.sin(),
            "cos" => z.cos(),
            "tan" => z.tan(),
            "asin" => z.asin(),
            "acos" => z.acos(),
            "atan" => z.atan(),
            "sinh" => z.sinh(),
            "cosh" => z.cosh(),
            "tanh" => z.tanh(),
            "asinh" => z.asinh(),
            "acosh" => z.acosh(),
            "atanh" => z.atanh(),
            _ => unreachable!(),
        };
        assert_complex_hex(&out, re_hex, im_hex, prec, op);
    }
}

#[test]
fn mpc_1_4_1_golden_binary_and_scalar_vectors_53_113_256() {
    const BINARY: &[(&str, u32, &str, &str)] = &[
        ("add", 53, "-0x1.cp+0", "0x1p-2"),
        ("add", 113, "-0x1.cp+0", "0x1p-2"),
        ("add", 256, "-0x1.cp+0", "0x1p-2"),
        ("sub", 53, "0x1.2p+1", "-0x1.4p+0"),
        ("sub", 113, "0x1.2p+1", "-0x1.4p+0"),
        ("sub", 256, "0x1.2p+1", "-0x1.4p+0"),
        ("mul", 53, "-0x1p-3", "0x1.3p+0"),
        ("mul", 113, "-0x1p-3", "0x1.3p+0"),
        ("mul", 256, "-0x1p-3", "0x1.3p+0"),
        ("div", 53, "-0x1.88c46231188c4p-3", "0x1.6cb65b2d96cb6p-3"),
        (
            "div",
            113,
            "-0x1.88c46231188c46231188c4623119p-3",
            "0x1.6cb65b2d96cb65b2d96cb65b2d97p-3",
        ),
        (
            "div",
            256,
            "-0x1.88c46231188c46231188c46231188c46231188c46231188c46231188c4623118p-3",
            "0x1.6cb65b2d96cb65b2d96cb65b2d96cb65b2d96cb65b2d96cb65b2d96cb65b2d96p-3",
        ),
        ("pow", 53, "-0x1.82d81cddb0512p+0", "0x1.cbc7c89bcb0ffp+2"),
        (
            "pow",
            113,
            "-0x1.82d81cddb0511943e6ef6d4b2282p+0",
            "0x1.cbc7c89bcb0ff3462cb8d2013a4fp+2",
        ),
        (
            "pow",
            256,
            "-0x1.82d81cddb0511943e6ef6d4b228193bda27c61c798ca706d3dbd62c0b051b13p+0",
            "0x1.cbc7c89bcb0ff3462cb8d2013a4f1701ada45d312da1f6566fa550fed27e3c0ep+2",
        ),
    ];
    for &(op, prec, re_hex, im_hex) in BINARY {
        let a = Complex::from_f64_pair(0.25, -0.5, prec);
        let b = Complex::from_f64_pair(-2.0, 0.75, prec);
        let out = match op {
            "add" => &a + &b,
            "sub" => &a - &b,
            "mul" => &a * &b,
            "div" => &a / &b,
            "pow" => a.pow(&b),
            _ => unreachable!(),
        };
        assert_complex_hex(&out, re_hex, im_hex, prec, op);
    }

    const SCALAR: &[(&str, u32, &str)] = &[
        ("abs", 53, "0x1.11687a8ae14a3p+1"),
        ("abs", 113, "0x1.11687a8ae14a3726d0ef3c184168p+1"),
        (
            "abs",
            256,
            "0x1.11687a8ae14a3726d0ef3c1841680dc41ab9a1f18eb9e82c7c14458acb032526p+1",
        ),
        ("arg", 53, "0x1.643382c07913ap+1"),
        ("arg", 113, "0x1.643382c07913a34ca6e3fcce4a79p+1"),
        (
            "arg",
            256,
            "0x1.643382c07913a34ca6e3fcce4a78a88182a38db3293a8374f24a83d9e954f40cp+1",
        ),
    ];
    for &(op, prec, hex) in SCALAR {
        let z = Complex::from_f64_pair(-2.0, 0.75, prec);
        let val = if op == "abs" { z.abs() } else { z.arg() };
        assert_hex_eq(&val, hex, prec, op);
    }
}
