// SPDX-License-Identifier: MPL-2.0
//! Tests for `mapsynth::micro_stats`.

use std::f32::consts::TAU;

use mapsynth::field::Field;
use mapsynth::material::Material;
use mapsynth::micro_stats::{
    analyze, analyze_material, distance, distance_resolution_invariant, from_mstat, to_mstat,
};

fn material_from_height(height: Field, rough_val: f32, size_m: f32) -> Material {
    let n = height.n;
    Material {
        n,
        size_m,
        albedo: vec![[0.5, 0.5, 0.5]; n * n],
        height,
        rough: Field::new(n, rough_val),
    }
}

fn assert_no_nan(stats: &mapsynth::holo::MicroStats) {
    assert!(stats.size_m.is_finite());
    assert!(stats.slope_mean.is_finite());
    assert!(stats.slope_std.is_finite());
    assert!(stats.slope_skew.is_finite());
    assert!(stats.slope_kurtosis.is_finite());
    assert!(stats.rough_mean.is_finite());
    assert!(stats.rough_std.is_finite());
    assert!(stats.azimuth_hist.iter().all(|v| v.is_finite()));
    assert!(stats.tilt_hist.iter().all(|v| v.is_finite()));
    assert!(stats.relief_quantiles.iter().all(|v| v.is_finite()));
    assert!(stats.octave_slope_var.iter().all(|v| v.is_finite()));
    for m in &stats.minkowski {
        assert!(m.threshold.is_finite());
        assert!(m.area.is_finite());
        assert!(m.perimeter.is_finite());
        assert!(m.euler.is_finite());
    }
}

#[test]
fn flat_plane_is_finite_uniform_azimuth_and_preserves_roughness() {
    let n = 32;
    let h = Field::new(n, 0.25);
    let normals = vec![[0.0, 0.0, 1.0]; n * n];
    let rough = Field::new(n, 0.42);
    let s = analyze(&h, &normals, &rough, 2.0, "flat");

    assert_no_nan(&s);
    assert_eq!(s.name, "flat");
    assert_eq!(s.size_m, 2.0);
    assert!(s.slope_mean.abs() < 1e-6);
    assert!(s.slope_std.abs() < 1e-6);
    assert!((s.rough_mean - 0.42).abs() < 1e-5);
    assert!(s.rough_std.abs() < 1e-6);

    let expected_az = 1.0 / 16.0;
    for &b in &s.azimuth_hist {
        assert!((b - expected_az).abs() < 1e-6);
    }
    assert!((s.azimuth_hist.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!((s.tilt_hist.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!((s.tilt_hist[0] - 1.0).abs() < 1e-6);
    assert!(s.octave_slope_var.iter().all(|&v| v.abs() < 1e-6));
}

#[test]
fn isolated_island_has_euler_plus_one() {
    let n = 16;
    let h = Field::from_fn(n, |x, y| {
        if (6..9).contains(&x) && (6..9).contains(&y) {
            1.0
        } else {
            0.0
        }
    });
    let m = material_from_height(h, 0.5, 1.0);
    let s = analyze_material(&m, 1.0, "island");
    assert_no_nan(&s);

    for lvl in &s.minkowski {
        assert!(
            (lvl.euler - 1.0).abs() < 1e-5,
            "expected chi=+1.0 at threshold {}, got {}",
            lvl.threshold,
            lvl.euler
        );
        let expected_area = 9.0 / (n * n) as f32;
        assert!((lvl.area - expected_area).abs() < 1e-5);
        // 3x3 square has perimeter of 12 edges -> 12 / n.
        let expected_perim = 12.0 / n as f32;
        assert!((lvl.perimeter - expected_perim).abs() < 1e-5);
    }
}

#[test]
fn single_hole_in_filled_tile_has_euler_minus_one() {
    let n = 16;
    let h = Field::from_fn(n, |x, y| {
        if (6..9).contains(&x) && (6..9).contains(&y) {
            0.0
        } else {
            1.0
        }
    });
    let m = material_from_height(h, 0.5, 1.0);
    let s = analyze_material(&m, 1.0, "hole");
    assert_no_nan(&s);

    for lvl in &s.minkowski {
        assert!(
            (lvl.euler - (-1.0)).abs() < 1e-5,
            "expected chi=-1.0 at threshold {}, got {}",
            lvl.threshold,
            lvl.euler
        );
        let expected_area = 1.0 - 9.0 / (n * n) as f32;
        assert!((lvl.area - expected_area).abs() < 1e-5);
    }
}

#[test]
fn sharp_faceted_step_has_higher_kurtosis_than_smooth_sine() {
    let n = 64;
    let sine = Field::from_fn(n, |x, y| {
        let u = x as f32 / n as f32 * TAU * 2.0;
        let v = y as f32 / n as f32 * TAU * 2.0;
        0.02 * (u.sin() + v.sin())
    });
    // Flat terraces separated by crisp narrow bevels -> flat faces + sharp edges => high kurtosis.
    let faceted = Field::from_fn(n, |x, y| {
        let rx = (x as i32 - 32).abs();
        let ry = (y as i32 - 32).abs();
        if rx <= 10 && ry <= 10 { 0.04 } else { 0.0 }
    });

    let s_sine = analyze_material(&material_from_height(sine, 0.5, 1.0), 1.0, "sine");
    let s_facet = analyze_material(&material_from_height(faceted, 0.5, 1.0), 1.0, "faceted");

    assert_no_nan(&s_sine);
    assert_no_nan(&s_facet);
    assert!(
        s_facet.slope_kurtosis > s_sine.slope_kurtosis,
        "expected faceted kurtosis ({}) > sine kurtosis ({})",
        s_facet.slope_kurtosis,
        s_sine.slope_kurtosis
    );
    assert!(
        s_facet.slope_kurtosis > 4.0,
        "expected faceted kurtosis > 4.0, got {}",
        s_facet.slope_kurtosis
    );
    assert!(s_sine.slope_kurtosis < 3.5);
}

#[test]
fn anisotropic_ridge_concentrates_azimuth_perpendicular_to_ridge() {
    let n = 64;
    // Ridge running along Y -> height varies purely in X -> normals point along +X (0) and -X (π).
    let ridge = Field::from_fn(n, |x, _y| {
        let u = x as f32 / n as f32 * TAU * 4.0;
        0.05 * u.sin()
    });
    let s = analyze_material(&material_from_height(ridge, 0.5, 1.0), 1.0, "ridge_y");
    assert_no_nan(&s);

    // Bins for 0 rad (bin 0 and bin 15 straddle 0/2π) and π rad (bins 7 and 8).
    let perp_mass = s.azimuth_hist[0] + s.azimuth_hist[15] + s.azimuth_hist[7] + s.azimuth_hist[8];
    let parallel_mass =
        s.azimuth_hist[3] + s.azimuth_hist[4] + s.azimuth_hist[11] + s.azimuth_hist[12];
    assert!(
        perp_mass > 0.95,
        "expected >95% azimuth mass perpendicular to ridge, got {perp_mass} (hist={:?})",
        s.azimuth_hist
    );
    assert!(parallel_mass < 0.01);
}

#[test]
fn mstat_round_trip_and_malformed_rejection() {
    let n = 32;
    let h = Field::from_fn(n, |x, y| {
        let u = x as f32 / n as f32 * TAU;
        let v = y as f32 / n as f32 * TAU;
        0.03 * u.sin() * v.cos()
    });
    let rough = Field::from_fn(n, |x, y| 0.2 + 0.4 * ((x + y) as f32 / (2 * n) as f32));
    let m = Material {
        n,
        size_m: 1.5,
        albedo: vec![[0.4; 3]; n * n],
        height: h,
        rough,
    };
    let orig = analyze_material(&m, 1.5, "test sample");
    let text = to_mstat(&orig);
    assert!(text.len() < 1500, "expected compact .mstat, got {} bytes", text.len());

    let parsed = from_mstat(&text).expect("valid .mstat should parse");
    assert_eq!(parsed.name, "test_sample");
    assert!((parsed.size_m - orig.size_m).abs() < 1e-4);
    assert!((parsed.slope_mean - orig.slope_mean).abs() < 1e-4);
    assert!((parsed.slope_std - orig.slope_std).abs() < 1e-4);
    assert!((parsed.slope_skew - orig.slope_skew).abs() < 1e-4);
    assert!((parsed.slope_kurtosis - orig.slope_kurtosis).abs() < 1e-4);
    assert!((parsed.rough_mean - orig.rough_mean).abs() < 1e-4);
    assert!((parsed.rough_std - orig.rough_std).abs() < 1e-4);
    for (a, b) in parsed.azimuth_hist.iter().zip(&orig.azimuth_hist) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in parsed.tilt_hist.iter().zip(&orig.tilt_hist) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in parsed.relief_quantiles.iter().zip(&orig.relief_quantiles) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in parsed.octave_slope_var.iter().zip(&orig.octave_slope_var) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in parsed.minkowski.iter().zip(&orig.minkowski) {
        assert!((a.threshold - b.threshold).abs() < 1e-4);
        assert!((a.area - b.area).abs() < 1e-4);
        assert!((a.perimeter - b.perimeter).abs() < 1e-4);
        assert!((a.euler - b.euler).abs() < 1e-4);
    }

    // Malformed inputs must return Err without panicking.
    for bad in [
        "",
        "not_mstat 1\n",
        "mstat 99\n",
        "mstat 1\nsize_m NaN\n",
        "mstat 1\nsize_m -1.0\n",
        "mstat 1\nazimuth 0.1 0.2\n",
        "mstat 1\nunknown_key 1 2 3\n",
        "mstat 1\nname x\nsize_m 1\nslope 0 0 0 0\nrough 0.5 0\n",
    ] {
        assert!(from_mstat(bad).is_err(), "expected Err for malformed input: {bad:?}");
    }
}

#[test]
fn distance_is_zero_on_self_symmetric_and_distinguishes_geometry() {
    let n = 64;
    let sine_a = Field::from_fn(n, |x, y| {
        0.02 * ((x as f32 / n as f32 * TAU * 2.0).sin() + (y as f32 / n as f32 * TAU * 2.0).sin())
    });
    let sine_b = Field::from_fn(n, |x, y| {
        0.022
            * ((x as f32 / n as f32 * TAU * 2.0 + 0.3).sin()
                + (y as f32 / n as f32 * TAU * 2.0 + 0.5).sin())
    });
    let crystal = Field::from_fn(n, |x, y| {
        let rx = (x as i32 - 32).abs();
        let ry = (y as i32 - 32).abs();
        if rx <= 8 && ry <= 8 { 0.08 } else { 0.0 }
    });

    let sa = analyze_material(&material_from_height(sine_a, 0.5, 1.0), 1.0, "sine_a");
    let sb = analyze_material(&material_from_height(sine_b, 0.5, 1.0), 1.0, "sine_b");
    let sc = analyze_material(&material_from_height(crystal, 0.15, 1.0), 1.0, "crystal");

    assert_eq!(distance(&sa, &sa), 0.0);
    assert_eq!(distance(&sc, &sc), 0.0);

    let dab = distance(&sa, &sb);
    let dba = distance(&sb, &sa);
    let dac = distance(&sa, &sc);
    let dca = distance(&sc, &sa);
    assert!((dab - dba).abs() < 1e-6);
    assert!((dac - dca).abs() < 1e-6);
    assert!(
        dab < dac,
        "expected sine-sine distance ({dab}) < sine-crystal distance ({dac})"
    );
}

#[test]
fn small_odd_and_degenerate_fields_do_not_panic() {
    for n in [1, 2, 3, 5, 7, 13] {
        let h = Field::from_fn(n, |x, y| ((x * 3 + y * 7) % 11) as f32 * 0.01);
        let m = material_from_height(h, 0.3, 1.0);
        let s = analyze_material(&m, 1.0, format!("odd_{n}"));
        assert_no_nan(&s);
    }

    // Empty field and mismatched slice lengths.
    let empty = Field { n: 0, d: vec![] };
    let s = analyze(&empty, &[], &empty, 1.0, "empty");
    assert_no_nan(&s);

    let h = Field::new(5, 0.1);
    let s2 = analyze(&h, &[[f32::NAN, 0.0, 1.0]], &Field::new(1, 0.2), -5.0, "bad_inputs");
    assert_no_nan(&s2);
}

#[test]
fn distance_returns_max_when_any_field_is_non_finite() {
    let base = mapsynth::holo::MicroStats::default();
    let cases: [(&str, fn(&mut mapsynth::holo::MicroStats, f32)); 15] = [
        ("size_m", |s, v| s.size_m = v),
        ("slope_mean", |s, v| s.slope_mean = v),
        ("slope_std", |s, v| s.slope_std = v),
        ("slope_skew", |s, v| s.slope_skew = v),
        ("slope_kurtosis", |s, v| s.slope_kurtosis = v),
        ("rough_mean", |s, v| s.rough_mean = v),
        ("rough_std", |s, v| s.rough_std = v),
        ("azimuth_hist", |s, v| s.azimuth_hist[7] = v),
        ("tilt_hist", |s, v| s.tilt_hist[3] = v),
        ("relief_quantiles", |s, v| s.relief_quantiles[4] = v),
        ("octave_slope_var", |s, v| s.octave_slope_var[2] = v),
        ("mink.threshold", |s, v| s.minkowski[0].threshold = v),
        ("mink.area", |s, v| s.minkowski[1].area = v),
        ("mink.perimeter", |s, v| s.minkowski[2].perimeter = v),
        ("mink.euler", |s, v| s.minkowski[4].euler = v),
    ];

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (field, mutate) in cases {
            let mut bad = base.clone();
            mutate(&mut bad, bad_val);
            assert_eq!(
                distance(&base, &bad),
                f32::MAX,
                "expected f32::MAX for distance(base, {field}={bad_val})"
            );
            assert_eq!(
                distance(&bad, &base),
                f32::MAX,
                "expected f32::MAX for distance({field}={bad_val}, base)"
            );
        }
    }

    // Overflow to f32::INFINITY during accumulation must also collapse to f32::MAX.
    let mut hi = base.clone();
    let mut lo = base.clone();
    hi.slope_skew = f32::MAX;
    lo.slope_skew = -f32::MAX;
    assert_eq!(distance(&hi, &lo), f32::MAX);
}

#[test]
fn from_mstat_rejects_out_of_range_and_non_finite_values() {
    let valid = to_mstat(&mapsynth::holo::MicroStats::default());
    assert!(from_mstat(&valid).is_ok(), "default mstat must parse cleanly");

    let replace_line = |prefix: &str, replacement: &str| -> String {
        let mut replaced = false;
        let out = valid
            .lines()
            .map(|line| {
                if !replaced && line.starts_with(prefix) {
                    replaced = true;
                    replacement
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(replaced, "line prefix '{prefix}' not found in valid mstat");
        out
    };

    for (label, bad) in [
        ("size_m 0", replace_line("size_m ", "size_m 0")),
        ("size_m -1", replace_line("size_m ", "size_m -1")),
        ("slope inf 0 0 0", replace_line("slope ", "slope inf 0 0 0")),
        ("slope nan", replace_line("slope ", "slope 0 NaN 0 0")),
        ("negative rough mean", replace_line("rough ", "rough -0.1 0.1")),
        ("negative rough std", replace_line("rough ", "rough 0.5 -0.01")),
        ("area -5", replace_line("mink ", "mink 0.5 -5 0 0")),
        ("area > 1", replace_line("mink ", "mink 0.5 1.01 0 0")),
        ("perimeter -1", replace_line("mink ", "mink 0.5 0.5 -1 0")),
        ("threshold < 0", replace_line("mink ", "mink -0.1 0.5 0 0")),
        ("threshold > 1", replace_line("mink ", "mink 1.1 0.5 0 0")),
    ] {
        assert!(
            from_mstat(&bad).is_err(),
            "expected Err for {label}, got Ok:\n{bad}"
        );
    }
}

#[test]
fn distance_resolution_invariant_invariants_and_scale_stability() {
    let n = 64;
    let sine_a = Field::from_fn(n, |x, y| {
        0.02 * ((x as f32 / n as f32 * TAU * 2.0).sin() + (y as f32 / n as f32 * TAU * 2.0).sin())
    });
    let faceted = Field::from_fn(n, |x, y| {
        let rx = (x as i32 - 32).abs();
        let ry = (y as i32 - 32).abs();
        if rx <= 8 && ry <= 8 { 0.08 } else { 0.0 }
    });
    let sa = analyze_material(&material_from_height(sine_a, 0.5, 1.0), 1.0, "sine_a");
    let sb = analyze_material(&material_from_height(faceted, 0.15, 1.0), 1.0, "faceted");

    // Zero on self, symmetric, and distinguishes distinct geometry.
    assert_eq!(distance_resolution_invariant(&sa, &sa), 0.0);
    assert_eq!(distance_resolution_invariant(&sb, &sb), 0.0);
    let dab = distance_resolution_invariant(&sa, &sb);
    let dba = distance_resolution_invariant(&sb, &sa);
    assert!((dab - dba).abs() < 1e-6);
    assert!(dab > 0.0);

    // Non-finite inputs must collapse to f32::MAX on both argument orders.
    let base = mapsynth::holo::MicroStats::default();
    assert_eq!(distance_resolution_invariant(&base, &base), 0.0);
    let mut nan_euler = base.clone();
    nan_euler.minkowski[2].euler = f32::NAN;
    assert_eq!(distance_resolution_invariant(&base, &nan_euler), f32::MAX);
    assert_eq!(distance_resolution_invariant(&nan_euler, &base), f32::MAX);
    let mut inf_perim = base.clone();
    inf_perim.minkowski[1].perimeter = f32::INFINITY;
    assert_eq!(distance_resolution_invariant(&base, &inf_perim), f32::MAX);
    assert_eq!(distance_resolution_invariant(&inf_perim, &base), f32::MAX);

    // Uniform 4x perimeter and 16x Euler grid-resolution scaling (64² -> 256²) on real scan stats.
    let dark_rock_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/maxvalue/holo-beyond-nanite/real_fits/dark_rock.mstat"
    );
    let dr_text = std::fs::read_to_string(dark_rock_path).expect("read dark_rock.mstat");
    let dr = from_mstat(&dr_text).expect("parse dark_rock.mstat");
    let mut dr_scaled = dr.clone();
    for m in &mut dr_scaled.minkowski {
        m.perimeter *= 4.0;
        m.euler *= 16.0;
    }
    let legacy_gap = distance(&dr, &dr_scaled);
    let inv_gap = distance_resolution_invariant(&dr, &dr_scaled);
    assert!(
        legacy_gap > 0.5,
        "expected legacy distance to show large artificial gap under 4x perim / 16x euler scaling, got {legacy_gap}"
    );
    assert!(
        inv_gap < 1e-5,
        "expected distance_resolution_invariant to cancel uniform grid scaling, got {inv_gap}"
    );
}
