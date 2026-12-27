// SPDX-License-Identifier: MPL-2.0
//! Verification suite for Slice S2: `crystal` 3D cleavage engine + WGSL twin.

use mapsynth::crystal::{bake_tile, grist_descriptor, height_only, look, CrystalKind, CrystalParams, CRYSTAL_WGSL};

fn mean_stats(kind: CrystalKind, span_m: f32, n: usize) -> ([f32; 3], f32, f32) {
    let params = CrystalParams::preset(kind);
    let px = span_m / n as f32;
    let mut sum_c = [0.0f32; 3];
    let mut sum_r = 0.0f32;
    let mut sum_g = 0.0f32;
    for y in 0..n {
        for x in 0..n {
            let p = [(x as f32 + 0.5) * px, (y as f32 + 0.5) * px, 0.0];
            let s = look(kind, p, [0.0, 0.0, 1.0], px, &params);
            sum_c[0] += s.albedo[0];
            sum_c[1] += s.albedo[1];
            sum_c[2] += s.albedo[2];
            sum_r += s.rough;
            sum_g += s.glint;
        }
    }
    let inv = 1.0 / (n * n) as f32;
    ([sum_c[0] * inv, sum_c[1] * inv, sum_c[2] * inv], sum_r * inv, sum_g * inv)
}

#[test]
fn deterministic_and_seed_sensitive() {
    for &kind in &CrystalKind::ALL {
        let p = [0.0317, 0.0429, 0.0];
        let pa = CrystalParams::preset(kind);
        let a = look(kind, p, [0.0, 0.0, 1.0], 0.0005, &pa);
        let b = look(kind, p, [0.0, 0.0, 1.0], 0.0005, &pa);
        assert_eq!(a, b, "same inputs must produce bit-identical sample for {}", kind.name());

        let mut pb = pa;
        pb.seed = pa.seed.wrapping_add(1337);
        let c = look(kind, p, [0.0, 0.0, 1.0], 0.0005, &pb);
        assert_ne!(a.layer_id, c.layer_id, "different seed must alter grain layout for {}", kind.name());
    }
}

#[test]
fn resolution_invariance_macro_and_variance_transfer() {
    for &kind in &CrystalKind::ALL {
        let params = CrystalParams::preset(kind);
        let pt = [0.0412, 0.0587, 0.0];
        let fine = look(kind, pt, [0.0, 0.0, 1.0], 0.00025, &params);
        let mid = look(kind, pt, [0.0, 0.0, 1.0], 0.001, &params);

        assert_eq!(
            fine.layer_id, mid.layer_id,
            "layer_id should stay locked across fine/mid px for {}",
            kind.name()
        );
        assert!(
            (fine.height - mid.height).abs() < 0.0025,
            "macro height drifted too far: {} vs {} for {}",
            fine.height,
            mid.height,
            kind.name()
        );

        let (_, rough_close, glint_close) = mean_stats(kind, 0.06, 24);
        let (_, rough_far, glint_far) = mean_stats(kind, 1.20, 24);
        assert!(
            rough_far > rough_close,
            "far px must transfer sub-pixel variance into higher roughness for {} (far={rough_far}, close={rough_close})",
            kind.name()
        );
        assert!(
            glint_far < glint_close,
            "far px must calm crystal glints for {} (far={glint_far}, close={glint_close})",
            kind.name()
        );
    }
}

#[test]
fn all_kinds_valid_and_distinct() {
    let mut means = Vec::new();
    let mut roughs = Vec::new();

    for &kind in &CrystalKind::ALL {
        let params = CrystalParams::preset(kind);
        let (mc, mr, _) = mean_stats(kind, 0.20, 48);
        means.push(mc);
        roughs.push(mr);

        for y in 0..16 {
            for x in 0..16 {
                let p = [x as f32 * 0.007, y as f32 * 0.007, 0.001 * ((x + y) % 3) as f32];
                let s = look(kind, p, [0.0, 0.0, 1.0], 0.0008, &params);
                let nl = (s.normal[0] * s.normal[0] + s.normal[1] * s.normal[1] + s.normal[2] * s.normal[2]).sqrt();
                assert!((nl - 1.0).abs() < 1e-4, "non-unit normal {nl} for {}", kind.name());
                for ch in s.albedo {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                }
                assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough));
                assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal));
                assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open));
                assert!(s.glint.is_finite() && (0.0..=1.0).contains(&s.glint));
                assert!(s.height.is_finite());
            }
        }
    }

    // Check pairwise distinct mean colours.
    for i in 0..means.len() {
        for j in (i + 1)..means.len() {
            let dc = ((means[i][0] - means[j][0]).powi(2)
                + (means[i][1] - means[j][1]).powi(2)
                + (means[i][2] - means[j][2]).powi(2))
            .sqrt();
            assert!(dc > 0.03, "archetypes {i} and {j} mean colours too close: {dc}");
        }
    }
    // Basalt should be noticeably rougher than Obsidian glass.
    assert!(roughs[1] > roughs[0] + 0.20, "basalt ({}) must be rougher than obsidian ({})", roughs[1], roughs[0]);

    // Smoke-test bake_tile.
    let tile = bake_tile(CrystalKind::TealMineral, 32, 0.25, &CrystalParams::preset(CrystalKind::TealMineral));
    assert_eq!(tile.n, 32);
    assert_eq!(tile.albedo.len(), 32 * 32);
    assert_eq!(tile.height.d.len(), 32 * 32);
    assert_eq!(tile.rough.d.len(), 32 * 32);
}

#[test]
fn grist_descriptors_have_valid_json() {
    let required = [
        "\"name\"",
        "\"grain_radius_m\"",
        "\"aspect\"",
        "\"cleavage_planes\"",
        "\"angularity\"",
        "\"face_rough\"",
        "\"glint_density\"",
        "\"wet_darken\"",
        "\"color_a\"",
        "\"color_b\"",
        "\"min_px\"",
    ];
    for &kind in &CrystalKind::ALL {
        let d = grist_descriptor(kind);
        assert_eq!(d, kind.grist_descriptor());
        let json = d.to_json();
        assert!(json.starts_with('{') && json.ends_with('}'));
        for key in required {
            assert!(json.contains(key), "missing key {key} in JSON for {}", kind.name());
        }
    }
}

#[test]
fn wgsl_twin_structure_and_constants() {
    assert!(CRYSTAL_WGSL.contains("fn crystal_look("), "missing crystal_look entry");
    assert!(CRYSTAL_WGSL.contains("CRY_KIND_OBSIDIAN: u32 = 0u;"));
    assert!(CRYSTAL_WGSL.contains("CRY_KIND_BASALT: u32 = 1u;"));
    assert!(CRYSTAL_WGSL.contains("CRY_KIND_TEAL_MINERAL: u32 = 2u;"));
    assert!(CRYSTAL_WGSL.contains("CRY_KIND_QUARTZ: u32 = 3u;"));

    let mut brace = 0i32;
    let mut paren = 0i32;
    for ch in CRYSTAL_WGSL.chars() {
        match ch {
            '{' => brace += 1,
            '}' => brace -= 1,
            '(' => paren += 1,
            ')' => paren -= 1,
            _ => {}
        }
        assert!(brace >= 0 && paren >= 0, "unbalanced delimiter in crystal.wgsl");
    }
    assert_eq!(brace, 0, "unclosed brace in crystal.wgsl");
    assert_eq!(paren, 0, "unclosed paren in crystal.wgsl");
    assert!(
        !CRYSTAL_WGSL.contains("pow(frac, 4.0)"),
        "crystal.wgsl must use f2 * f2 instead of pow(frac, 4.0)"
    );
}

#[test]
fn non_finite_and_extreme_coords_and_params_are_safe() {
    let assert_finite_sample = |label: &str, s: mapsynth::holo::HoloSample| {
        for ch in s.albedo {
            assert!(ch.is_finite() && (0.0..=1.0).contains(&ch), "{label}: bad albedo {ch}");
        }
        let nl = (s.normal[0] * s.normal[0] + s.normal[1] * s.normal[1] + s.normal[2] * s.normal[2]).sqrt();
        assert!(nl.is_finite() && (nl - 1.0).abs() < 1e-3, "{label}: bad normal len {nl}");
        assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough), "{label}: bad rough {}", s.rough);
        assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal), "{label}: bad metal {}", s.metal);
        assert!(s.height.is_finite(), "{label}: bad height {}", s.height);
        assert!(s.edge_sdf.is_finite(), "{label}: bad edge_sdf {}", s.edge_sdf);
        assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open), "{label}: bad open {}", s.open);
        assert!(s.glint.is_finite() && (0.0..=1.0).contains(&s.glint), "{label}: bad glint {}", s.glint);
    };

    for &kind in &CrystalKind::ALL {
        let p_ok = CrystalParams::preset(kind);

        // Extreme finite coordinates (debug overflow regression for G1).
        for pt in [
            [1.0e9, 1.0e9, 0.0],
            [-1.0e9, 1.0e9, -1.0e9],
            [1.0e20, -1.0e20, 0.0],
        ] {
            let s = look(kind, pt, [0.0, 0.0, 1.0], 0.001, &p_ok);
            assert_finite_sample("extreme_xy", s);
        }

        // Non-finite coordinates return clean nominal sample.
        for pt in [
            [f32::INFINITY, 0.0, 0.0],
            [0.0, f32::NEG_INFINITY, 0.0],
            [f32::NAN, f32::NAN, f32::NAN],
        ] {
            let s = look(kind, pt, [0.0, 0.0, 1.0], 0.001, &p_ok);
            assert_finite_sample("non_finite_p", s);
            assert_eq!(s.layer_id, 0);
        }

        // Non-finite px, normal, and params (G2).
        let s_px_inf = look(kind, [0.02, 0.03, 0.0], [0.0, 0.0, 1.0], f32::INFINITY, &p_ok);
        assert_finite_sample("px_inf", s_px_inf);

        let s_px_nan = look(kind, [0.02, 0.03, 0.0], [0.0, 0.0, 1.0], f32::NAN, &p_ok);
        assert_finite_sample("px_nan", s_px_nan);

        let s_n_nan = look(kind, [0.02, 0.03, 0.0], [f32::NAN, f32::INFINITY, 0.0], 0.001, &p_ok);
        assert_finite_sample("n_non_finite", s_n_nan);

        let bad_params = CrystalParams {
            grain_scale_m: f32::NAN,
            relief_m: f32::INFINITY,
            crack_density: f32::NAN,
            wet: f32::NEG_INFINITY,
            wear: f32::NAN,
            seed: u32::MAX,
        };
        let s_bad_params = look(kind, [0.02, 0.03, 0.0], [0.0, 0.0, 1.0], 0.001, &bad_params);
        assert_finite_sample("nan_params", s_bad_params);
    }
}

#[test]
fn height_only_matches_look_height_tightly() {
    for &kind in &CrystalKind::ALL {
        let params = CrystalParams::preset(kind);
        let mut max_err = 0.0f32;
        for &px in &[0.00025f32, 0.001, 0.006, 0.04] {
            for iy in 0..16 {
                for ix in 0..16 {
                    let p = [
                        (ix as f32 + 0.37) * 0.0063,
                        (iy as f32 + 0.61) * 0.0063,
                        0.0,
                    ];
                    let h_fast = height_only(kind, p, px, &params);
                    let h_full = look(kind, p, [0.0, 0.0, 1.0], px, &params).height;
                    assert!(h_fast.is_finite(), "height_only non-finite for {}", kind.name());
                    let err = (h_fast - h_full).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(
                        err < 0.002,
                        "height_only drifted from look.height by {err} m for {} (px={px}, fast={h_fast}, full={h_full})",
                        kind.name()
                    );
                }
            }
        }
        assert!(max_err < 0.0015, "unexpected max err {max_err} for {}", kind.name());

        // Non-finite coords and params are safe.
        assert_eq!(height_only(kind, [f32::NAN, 0.0, 0.0], 0.001, &params), 0.0);
        assert_eq!(height_only(kind, [0.0, f32::INFINITY, 0.0], 0.001, &params), 0.0);
        assert!(height_only(kind, [0.02, 0.03, 0.0], f32::NAN, &params).is_finite());
    }
}
