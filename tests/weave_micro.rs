// SPDX-License-Identifier: MPL-2.0
//! Verification tests for the micro-CT multi-ply yarn & Bedouin weave engine.

use mapsynth::holo::dot3;
use mapsynth::weave_micro::{WEAVE_MICRO_WGSL, WeaveParams, WeavePattern, bake, bedouin_zone, look};

#[test]
fn determinism_and_seed_uniqueness() {
    let p = [0.037, 0.051];
    let px = 0.0002;
    let a = WeaveParams { seed: 7, ..Default::default() };
    let b = WeaveParams { seed: 7, ..Default::default() };
    let c = WeaveParams { seed: 99, ..Default::default() };

    let sa = look(WeavePattern::BedouinDiamond, p, px, &a);
    let sb = look(WeavePattern::BedouinDiamond, p, px, &b);
    let sc = look(WeavePattern::BedouinDiamond, p, px, &c);

    assert_eq!(sa, sb, "same seed must produce bit-identical HoloSample");
    assert_ne!(sa, sc, "distinct seeds must vary yarn geometry/abrash");
}

#[test]
fn multiscale_px_band_limiting() {
    let params = WeaveParams::default();
    let n = 32;
    let span = 0.04_f32;

    let mut h_macro = Vec::with_capacity(n * n);
    let mut h_far = Vec::with_capacity(n * n);
    let mut s_macro = Vec::with_capacity(n * n);
    let mut s_far = Vec::with_capacity(n * n);
    let mut r_macro_sum = 0.0_f32;
    let mut r_far_sum = 0.0_f32;

    for y in 0..n {
        for x in 0..n {
            let p = [
                0.08 + (x as f32 / n as f32) * span,
                0.10 + (y as f32 / n as f32) * span,
            ];
            let sm = look(WeavePattern::BedouinDiamond, p, 0.0001, &params);
            let sf = look(WeavePattern::BedouinDiamond, p, 0.02, &params);
            assert!(sm.rough.is_finite() && sf.rough.is_finite(), "no NaN roughness");
            assert!(sm.height.is_finite() && sf.height.is_finite(), "no NaN height");
            h_macro.push(sm.height);
            h_far.push(sf.height);
            s_macro.push(sm.normal[0] * sm.normal[0] + sm.normal[1] * sm.normal[1]);
            s_far.push(sf.normal[0] * sf.normal[0] + sf.normal[1] * sf.normal[1]);
            r_macro_sum += sm.rough;
            r_far_sum += sf.rough;
        }
    }

    let var = |xs: &[f32]| -> f32 {
        let mean = xs.iter().sum::<f32>() / xs.len() as f32;
        xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / xs.len() as f32
    };

    let hm_var = var(&h_macro);
    let hf_var = var(&h_far);
    let sm_mean = s_macro.iter().sum::<f32>() / s_macro.len() as f32;
    let sf_mean = s_far.iter().sum::<f32>() / s_far.len() as f32;
    let r_macro = r_macro_sum / (n * n) as f32;
    let r_far = r_far_sum / (n * n) as f32;

    assert!(
        hm_var > hf_var,
        "macro height variance ({hm_var}) must exceed far variance ({hf_var})"
    );
    assert!(
        sm_mean > sf_mean,
        "macro slope energy ({sm_mean}) must exceed far slope energy ({sf_mean})"
    );
    assert!(
        r_far >= r_macro,
        "far roughness ({r_far}) should rise/stabilize above macro ({r_macro})"
    );
}

#[test]
fn bedouin_motif_contains_all_three_signature_dye_zones() {
    let params = WeaveParams::default();
    let mut saw_navy = false;
    let mut saw_ivory = false;
    let mut saw_red = false;

    for y in 0..56 {
        for x in 0..48 {
            let z = bedouin_zone(x, y);
            if z == 0 { saw_navy = true; }
            if z == 1 { saw_ivory = true; }
            if z == 2 { saw_red = true; }
        }
    }
    assert!(saw_navy && saw_ivory && saw_red, "bedouin_zone must cover navy, ivory, and madder red");

    // Also verify evaluated PBR albedo samples across a 0.25 m patch hit all 3 colours
    let mut px_navy = false;
    let mut px_ivory = false;
    let mut px_red = false;
    let steps = 40;
    for y in 0..steps {
        for x in 0..steps {
            let p = [
                (x as f32 + 0.5) / steps as f32 * 0.25,
                (y as f32 + 0.5) / steps as f32 * 0.25,
            ];
            let s = look(WeavePattern::BedouinDiamond, p, 0.0005, &params);
            let [r, g, b] = s.albedo;
            if b > r * 1.6 && b > 0.03 && r < 0.10 {
                px_navy = true;
            }
            if r > 0.35 && g > 0.30 && b > 0.25 {
                px_ivory = true;
            }
            if r > 0.18 && r > g * 3.0 && r > b * 3.0 {
                px_red = true;
            }
        }
    }
    assert!(px_navy, "0.25 m Bedouin patch must sample deep navy indigo");
    assert!(px_ivory, "0.25 m Bedouin patch must sample undyed ivory");
    assert!(px_red, "0.25 m Bedouin patch must sample madder red");
}

#[test]
fn valid_normals_and_bounded_pbr_across_all_patterns() {
    let params = WeaveParams::default();
    let patterns = [
        WeavePattern::BedouinDiamond,
        WeavePattern::HerringboneWool,
        WeavePattern::TwillDenim,
        WeavePattern::KilimStripe,
    ];
    for pat in patterns {
        for px in [0.00008, 0.0006, 0.008] {
            for y in 0..10 {
                for x in 0..10 {
                    let p = [x as f32 * 0.0073 + 0.011, y as f32 * 0.0067 + 0.019];
                    let s = look(pat, p, px, &params);
                    let len = dot3(s.normal, s.normal).sqrt();
                    assert!(
                        (len - 1.0).abs() < 1e-4,
                        "{pat:?} normal not unit ({len}) at px={px}"
                    );
                    for c in s.albedo {
                        assert!(c.is_finite() && (0.0..=1.0).contains(&c), "albedo out of range: {c}");
                    }
                    assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough));
                    assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal));
                    assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open));
                    assert!(s.glint.is_finite() && (0.0..=1.0).contains(&s.glint));
                    assert!(s.height.is_finite() && s.edge_sdf.is_finite());
                }
            }
        }
    }
}

#[test]
fn wgsl_twin_signature_and_balanced_delimiters() {
    assert!(
        WEAVE_MICRO_WGSL.contains("fn weave_micro_look("),
        "WGSL must export fn weave_micro_look("
    );
    let mut braces = 0_i32;
    let mut parens = 0_i32;
    for ch in WEAVE_MICRO_WGSL.chars() {
        match ch {
            '{' => braces += 1,
            '}' => braces -= 1,
            '(' => parens += 1,
            ')' => parens -= 1,
            _ => {}
        }
        assert!(braces >= 0, "unmatched closing brace in weave_micro.wgsl");
        assert!(parens >= 0, "unmatched closing paren in weave_micro.wgsl");
    }
    assert_eq!(braces, 0, "unbalanced braces in weave_micro.wgsl");
    assert_eq!(parens, 0, "unbalanced parens in weave_micro.wgsl");
}

fn assert_sample_valid(s: mapsynth::holo::HoloSample, label: &str) {
    let len = dot3(s.normal, s.normal).sqrt();
    assert!((len - 1.0).abs() < 1e-4, "{label}: normal not unit ({len})");
    for c in s.albedo {
        assert!(c.is_finite() && (0.0..=1.0).contains(&c), "{label}: bad albedo {c}");
    }
    assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough), "{label}: bad rough");
    assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal), "{label}: bad metal");
    assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open), "{label}: bad open");
    assert!(s.glint.is_finite() && (0.0..=1.0).contains(&s.glint), "{label}: bad glint");
    assert!(s.height.is_finite(), "{label}: bad height");
    assert!(s.edge_sdf.is_finite(), "{label}: bad edge_sdf");
}

#[test]
fn g1_g2_large_and_non_finite_inputs_never_panic_or_nan() {
    let patterns = [
        WeavePattern::BedouinDiamond,
        WeavePattern::HerringboneWool,
        WeavePattern::TwillDenim,
        WeavePattern::KilimStripe,
    ];
    let bad_coords = [
        [1e9_f32, 1e9_f32],
        [-1e9_f32, 1e9_f32],
        [1e38_f32, -1e38_f32],
        [f32::INFINITY, 0.0],
        [0.0, f32::NEG_INFINITY],
        [f32::INFINITY, f32::NEG_INFINITY],
        [f32::NAN, 0.05],
        [0.05, f32::NAN],
        [f32::NAN, f32::NAN],
    ];
    let bad_px = [0.0002_f32, 0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let default_params = WeaveParams::default();
    let bad_params = WeaveParams {
        yarn_pitch_m: f32::NAN,
        ply_count: 99,
        twist_turns_per_m: f32::INFINITY,
        wear: f32::NAN,
        wet: f32::INFINITY,
        fuzz: f32::NEG_INFINITY,
        seed: u32::MAX,
    };

    for pat in patterns {
        for &p in &bad_coords {
            for &px in &bad_px {
                assert_sample_valid(
                    look(pat, p, px, &default_params),
                    &format!("{pat:?} p={p:?} px={px}"),
                );
                assert_sample_valid(
                    look(pat, p, px, &bad_params),
                    &format!("{pat:?} bad_params p={p:?} px={px}"),
                );
            }
        }
    }
}

#[test]
fn g10_bake_clamps_zero_n_and_degenerate_size() {
    let params = WeaveParams::default();
    let m0 = bake(WeavePattern::BedouinDiamond, 0, 0.04, &params);
    assert_eq!(m0.n, 1);
    assert_eq!(m0.albedo.len(), 1);
    assert_eq!(m0.height.d.len(), 1);
    assert_eq!(m0.rough.d.len(), 1);
    assert!(m0.size_m > 0.0 && m0.size_m.is_finite());

    let m_small = bake(WeavePattern::KilimStripe, 0, -5.0, &params);
    assert_eq!(m_small.n, 1);
    assert!(m_small.size_m >= 1e-5 && m_small.size_m.is_finite());
    assert!(m_small.height.d[0].is_finite() && m_small.rough.d[0].is_finite());

    let m_nan = bake(WeavePattern::TwillDenim, 4, f32::NAN, &params);
    assert_eq!(m_nan.n, 4);
    assert_eq!(m_nan.albedo.len(), 16);
    assert!(m_nan.size_m >= 1e-5 && m_nan.size_m.is_finite());
}

#[test]
fn dark_navy_macro_stays_tonal_without_chalky_lines() {
    let params = WeaveParams::default();
    // Sample strictly inside a solid deep-indigo Bedouin cell (i=11, j=13 -> zone 0)
    assert_eq!(bedouin_zone(11, 13), 0);
    let cx = 11.0 * params.yarn_pitch_m;
    let cy = 13.0 * params.yarn_pitch_m;
    let half = 0.35 * params.yarn_pitch_m;
    let mut max_red = 0.0_f32;
    for y in 0..32 {
        for x in 0..32 {
            let p = [
                cx - half + (x as f32 / 31.0) * 2.0 * half,
                cy - half + (y as f32 / 31.0) * 2.0 * half,
            ];
            let s = look(WeavePattern::BedouinDiamond, p, 0.00006, &params);
            max_red = max_red.max(s.albedo[0]);
        }
    }
    assert!(
        max_red < 0.05,
        "dark navy wool must stay tonal without chalky streaks (max_red={max_red})"
    );
}
