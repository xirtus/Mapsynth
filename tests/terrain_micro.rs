// SPDX-License-Identifier: MPL-2.0
//! Verification tests for the resolution-invariant `terrain_micro` engine (Wave 4 W4-D).

use mapsynth::holo::{HoloSample, dot3};
use mapsynth::micro_stats::analyze;
use mapsynth::terrain_micro::{
    TERRAIN_MICRO_WGSL, TerrainMicroKind, TerrainMicroParams, bake, look,
};

fn assert_sample_valid(s: HoloSample, label: &str) {
    let len = dot3(s.normal, s.normal).sqrt();
    assert!((len - 1.0).abs() < 1.0e-4, "{label}: normal not unit ({len})");
    for c in s.albedo {
        assert!(c.is_finite() && (0.0..=1.0).contains(&c), "{label}: bad albedo {c}");
    }
    assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough), "{label}: bad rough {}", s.rough);
    assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal), "{label}: bad metal {}", s.metal);
    assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open), "{label}: bad open {}", s.open);
    assert!(s.glint.is_finite() && (0.0..=1.0).contains(&s.glint), "{label}: bad glint {}", s.glint);
    assert!(s.height.is_finite(), "{label}: bad height {}", s.height);
    assert!(s.edge_sdf.is_finite(), "{label}: bad edge_sdf {}", s.edge_sdf);
}

#[test]
fn determinism_and_seed_uniqueness() {
    let p = [0.137, 0.219];
    let px = 0.002;
    for kind in TerrainMicroKind::ALL {
        let mut a = TerrainMicroParams::preset(kind);
        let mut b = a;
        let mut c = a;
        a.seed = 42;
        b.seed = 42;
        c.seed = 999;

        let sa = look(kind, p, px, &a);
        let sb = look(kind, p, px, &b);
        let sc = look(kind, p, px, &c);

        assert_eq!(sa, sb, "{kind:?}: same seed must produce bit-identical HoloSample");
        assert_ne!(sa, sc, "{kind:?}: distinct seeds must alter surface output");
    }
}

#[test]
fn extreme_and_non_finite_coords_never_panic_or_nan() {
    let bad_coords = [
        [1.0e9_f32, 1.0e9_f32],
        [-1.0e9_f32, 1.0e9_f32],
        [1.0e38_f32, -1.0e38_f32],
        [f32::INFINITY, 0.0],
        [0.0, f32::NEG_INFINITY],
        [f32::INFINITY, f32::NEG_INFINITY],
        [f32::NAN, 0.12],
        [0.12, f32::NAN],
        [f32::NAN, f32::NAN],
    ];
    let bad_px = [0.001_f32, 0.0, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];

    for kind in TerrainMicroKind::ALL {
        let default_pr = TerrainMicroParams::preset(kind);
        let bad_pr = TerrainMicroParams {
            scale_m: f32::NAN,
            relief_m: f32::INFINITY,
            wind_angle_rad: f32::NEG_INFINITY,
            crack_density: f32::NAN,
            wet: f32::INFINITY,
            wear: f32::NEG_INFINITY,
            seed: u32::MAX,
        };
        for &p in &bad_coords {
            for &px in &bad_px {
                assert_sample_valid(
                    look(kind, p, px, &default_pr),
                    &format!("{kind:?} p={p:?} px={px}"),
                );
                assert_sample_valid(
                    look(kind, p, px, &bad_pr),
                    &format!("{kind:?} bad_pr p={p:?} px={px}"),
                );
            }
        }
    }
}

#[test]
fn valid_normals_and_bounded_pbr_across_scales() {
    for kind in TerrainMicroKind::ALL {
        let pr = TerrainMicroParams::preset(kind);
        for px in [0.0004, 0.0025, 0.015, 0.25] {
            for y in 0..10 {
                for x in 0..10 {
                    let p = [x as f32 * 0.071 + 0.013, y as f32 * 0.067 + 0.029];
                    assert_sample_valid(
                        look(kind, p, px, &pr),
                        &format!("{kind:?} px={px} p={p:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn bake_zero_n_and_degenerate_size_safety() {
    let pr = TerrainMicroParams::preset(TerrainMicroKind::CrackedPlaya);
    let m0 = bake(TerrainMicroKind::CrackedPlaya, 0, 0.5, &pr);
    assert_eq!(m0.n, 1);
    assert_eq!(m0.albedo.len(), 1);
    assert_eq!(m0.height.d.len(), 1);
    assert_eq!(m0.rough.d.len(), 1);
    assert!(m0.size_m.is_finite() && m0.size_m > 0.0);

    let m_neg = bake(TerrainMicroKind::WindSand, 0, -4.0, &pr);
    assert_eq!(m_neg.n, 1);
    assert!(m_neg.size_m.is_finite() && m_neg.size_m >= 1.0e-5);
    assert!(m_neg.height.d[0].is_finite() && m_neg.rough.d[0].is_finite());

    let m_nan = bake(TerrainMicroKind::FissuredBasalt, 4, f32::NAN, &pr);
    assert_eq!(m_nan.n, 4);
    assert_eq!(m_nan.albedo.len(), 16);
    assert!(m_nan.size_m.is_finite() && m_nan.size_m >= 1.0e-5);
}

#[test]
fn parallel_bake_matches_look_exactly() {
    let n = 32;
    let size_m = 0.64;
    let px = size_m / n as f32;
    for kind in TerrainMicroKind::ALL {
        let pr = TerrainMicroParams::preset(kind);
        let mat = bake(kind, n, size_m, &pr);
        assert_eq!(mat.n, n);
        for y in 0..n {
            for x in 0..n {
                let p = [(x as f32 + 0.5) * px, (y as f32 + 0.5) * px];
                let s = look(kind, p, px, &pr);
                let idx = y * n + x;
                assert_eq!(mat.albedo[idx], s.albedo, "{kind:?} albedo mismatch at ({x},{y})");
                assert_eq!(mat.height.d[idx], s.height, "{kind:?} height mismatch at ({x},{y})");
                assert_eq!(mat.rough.d[idx], s.rough, "{kind:?} rough mismatch at ({x},{y})");
            }
        }
    }
}

#[test]
fn micro_stats_fissured_basalt_kurtosis_and_wind_sand_anisotropy() {
    // 1. FissuredBasalt: sharp flat shelves + narrow deep macro-fissures => high Pearson kurtosis (> 15)
    let basalt_pr = TerrainMicroParams::preset(TerrainMicroKind::FissuredBasalt);
    let basalt_size = 1.6_f32;
    let basalt_mat = bake(TerrainMicroKind::FissuredBasalt, 256, basalt_size, &basalt_pr);
    let basalt_stats = analyze(
        &basalt_mat.height,
        &basalt_mat.normals(),
        &basalt_mat.rough,
        basalt_size,
        "fissured_basalt",
    );
    eprintln!(
        "FissuredBasalt stats: kurt={:.2}, slope_mean={:.4}, rough_mean={:.3}",
        basalt_stats.slope_kurtosis, basalt_stats.slope_mean, basalt_stats.rough_mean
    );
    assert!(
        basalt_stats.slope_kurtosis > 15.0,
        "FissuredBasalt Pearson kurtosis ({:.2}) must exceed 15.0 (dark_rock target ~30.86)",
        basalt_stats.slope_kurtosis
    );

    // 2. WindSand: strong ripple azimuth anisotropy (peak bin > 2x uniform 1/16) & matte rough >= 0.85
    let sand_pr = TerrainMicroParams::preset(TerrainMicroKind::WindSand);
    let sand_size = 1.2_f32;
    let sand_mat = bake(TerrainMicroKind::WindSand, 192, sand_size, &sand_pr);
    let sand_stats = analyze(
        &sand_mat.height,
        &sand_mat.normals(),
        &sand_mat.rough,
        sand_size,
        "wind_sand",
    );
    let peak_az = sand_stats.azimuth_hist.iter().copied().fold(0.0_f32, f32::max);
    let uniform = 1.0_f32 / 16.0;
    eprintln!(
        "WindSand stats: peak_az={:.3} ({:.2}x uniform), rough_mean={:.3}, kurt={:.2}",
        peak_az,
        peak_az / uniform,
        sand_stats.rough_mean,
        sand_stats.slope_kurtosis
    );
    assert!(
        peak_az > 2.0 * uniform,
        "WindSand azimuth peak ({peak_az:.3}) must exceed 2x uniform ({:.3})",
        2.0 * uniform
    );
    assert!(
        sand_stats.rough_mean >= 0.85,
        "WindSand mean roughness ({:.3}) must be matte >= 0.85 (sand_01 ~0.99)",
        sand_stats.rough_mean
    );
}

#[test]
fn gravel_wet_capillary_rim_darkens_and_smooths() {
    let mut dry = TerrainMicroParams::preset(TerrainMicroKind::GravelAlluvium);
    dry.wet = 0.0;
    let mut wet = dry;
    wet.wet = 0.85;

    let mut lum_dry = 0.0_f32;
    let mut lum_wet = 0.0_f32;
    let mut r_dry = 0.0_f32;
    let mut r_wet = 0.0_f32;
    let mut sand_dry = 0.0_f32;
    let mut sand_wet = 0.0_f32;
    let steps = 20;
    for y in 0..steps {
        for x in 0..steps {
            let p = [x as f32 * 0.017, y as f32 * 0.019];
            let sd = look(TerrainMicroKind::GravelAlluvium, p, 0.001, &dry);
            let sw = look(TerrainMicroKind::GravelAlluvium, p, 0.001, &wet);
            let ld = sd.albedo[0] + sd.albedo[1] + sd.albedo[2];
            let lw = sw.albedo[0] + sw.albedo[1] + sw.albedo[2];
            lum_dry += ld;
            lum_wet += lw;
            r_dry += sd.rough;
            r_wet += sw.rough;
            if sd.layer_id == 0 {
                sand_dry += ld;
                sand_wet += lw;
            }
        }
    }
    assert!(
        lum_wet < lum_dry * 0.72,
        "wet gravel capillary darkening expected (dry={lum_dry:.2}, wet={lum_wet:.2})"
    );
    assert!(
        sand_wet < sand_dry * 0.62,
        "wet capillary sand matrix must darken strongly (dry={sand_dry:.2}, wet={sand_wet:.2})"
    );
    assert!(
        r_wet < r_dry * 0.75,
        "wet gravel roughness drop expected (dry={r_dry:.2}, wet={r_wet:.2})"
    );
}

#[test]
fn px_floor_and_coord_wrap_parity() {
    for kind in TerrainMicroKind::ALL {
        let pr = TerrainMicroParams::preset(kind);
        let p = [0.213, 0.149];

        // px <= 0.0 must clamp to safe fine floor (1e-7), never snap to far-field flat
        let s_zero = look(kind, p, 0.0, &pr);
        let s_neg = look(kind, p, -5.0, &pr);
        let s_floor = look(kind, p, 1.0e-7, &pr);
        assert_eq!(s_zero, s_floor, "{kind:?}: px=0.0 must equal fine floor 1e-7");
        assert_eq!(s_neg, s_floor, "{kind:?}: px<0.0 must equal fine floor 1e-7");

        // Large finite coords (> 1e5, <= 1e10) must wrap deterministically instead of collapsing to 0
        let big = 1.0e6 + 0.37;
        let q = (big / 4096.0_f32).floor();
        let wrapped = (big - q * 4096.0_f32) - 2048.0_f32;
        let s_big = look(kind, [big, p[1]], 0.002, &pr);
        let s_wrap = look(kind, [wrapped, p[1]], 0.002, &pr);
        assert_eq!(s_big, s_wrap, "{kind:?}: large finite coord must match wrapped coord");

        let s_origin = look(kind, [0.0, p[1]], 0.002, &pr);
        assert_ne!(s_big, s_origin, "{kind:?}: large finite coord must not collapse to origin");

        // Non-finite coords return clean neutral fallback in both Rust and WGSL
        let s_nan = look(kind, [f32::NAN, 0.1], 0.002, &pr);
        assert_eq!(s_nan.normal, [0.0, 0.0, 1.0]);
        assert_eq!(s_nan.height, 0.0);

        // wind_angle_rad wrapping matches clean periodic angle
        let mut pr_turn = pr;
        pr_turn.wind_angle_rad = pr.wind_angle_rad + 5.0 * std::f32::consts::TAU;
        let s_a = look(kind, p, 0.002, &pr);
        let s_b = look(kind, p, 0.002, &pr_turn);
        assert_sample_valid(s_a, "wind base");
        assert_sample_valid(s_b, "wind wrapped");
        assert!(
            (s_a.height - s_b.height).abs() < 1.0e-5,
            "{kind:?}: wind_angle_rad + 5*TAU height drift ({} vs {})",
            s_a.height,
            s_b.height
        );
    }

    // Verify WGSL twin mirrors the exact G4 parity helpers and drops old regressions
    for needle in [
        "fn tm_is_finite(",
        "fn tm_clamp_finite(",
        "fn tm_wrap_angle(",
        "fn tm_wrap_coord(",
        "fn tm_gnoise2(",
        "fn tm_rfbm2_3(",
        "fn tm_smin(",
    ] {
        assert!(
            TERRAIN_MICRO_WGSL.contains(needle),
            "terrain_micro.wgsl missing expected parity helper: {needle}"
        );
    }
    assert!(
        !TERRAIN_MICRO_WGSL.contains("select(1e6, px"),
        "terrain_micro.wgsl must not snap px<=0.0 to far-field 1e6"
    );
    assert!(
        !TERRAIN_MICRO_WGSL.contains("select(0.0, p.x, abs(p.x) <= 1e5)"),
        "terrain_micro.wgsl must wrap |p|>1e5 instead of collapsing to 0.0"
    );
}

#[test]
fn wgsl_twin_signature_no_pow_and_balanced_delimiters() {
    assert!(
        TERRAIN_MICRO_WGSL.contains("fn terrain_micro_look("),
        "WGSL must export fn terrain_micro_look("
    );
    assert!(
        !TERRAIN_MICRO_WGSL.contains("pow("),
        "terrain_micro.wgsl must contain zero pow( calls"
    );
    let mut braces = 0_i32;
    let mut parens = 0_i32;
    for ch in TERRAIN_MICRO_WGSL.chars() {
        match ch {
            '{' => braces += 1,
            '}' => braces -= 1,
            '(' => parens += 1,
            ')' => parens -= 1,
            _ => {}
        }
        assert!(braces >= 0, "unmatched closing brace in terrain_micro.wgsl");
        assert!(parens >= 0, "unmatched closing paren in terrain_micro.wgsl");
    }
    assert_eq!(braces, 0, "unbalanced braces in terrain_micro.wgsl");
    assert_eq!(parens, 0, "unbalanced parens in terrain_micro.wgsl");
}

#[cfg(feature = "gpu")]
#[test]
fn naga_validates_terrain_micro_wgsl() {
    let wrapped = format!(
        "{TERRAIN_MICRO_WGSL}\n@compute @workgroup_size(1) fn tm_validate_entry() {{ let p = TmParams(0.16, 0.02, 0.3, 0.5, 0.1, 0.2, 7u); let _s = terrain_micro_look(0u, vec2f(0.1, 0.2), 0.002, p); }}\n"
    );
    let module = wgpu::naga::front::wgsl::parse_str(&wrapped)
        .expect("terrain_micro.wgsl failed naga WGSL parse");
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .expect("terrain_micro.wgsl failed naga validation");
}
