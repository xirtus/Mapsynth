// SPDX-License-Identifier: MPL-2.0
use mapsynth::optics::{
    fresnel_dielectric, fresnel_schlick, ggx_specular, micro_glint_spark, subsurface_wrap,
    thin_film_conductor_rgb, thin_film_rgb, OPTICS_WGSL,
};

fn assert_rgb_unit(label: &str, c: [f32; 3]) {
    for (k, &v) in c.iter().enumerate() {
        assert!(v.is_finite(), "{label}[{k}] not finite: {v}");
        assert!((0.0..=1.0).contains(&v), "{label}[{k}] out of [0,1]: {v}");
    }
}

fn assert_rgb_nonneg(label: &str, c: [f32; 3]) {
    for (k, &v) in c.iter().enumerate() {
        assert!(v.is_finite(), "{label}[{k}] not finite: {v}");
        assert!(v >= 0.0, "{label}[{k}] negative: {v}");
    }
}

fn chroma_spread(c: [f32; 3]) -> f32 {
    let hi = c[0].max(c[1]).max(c[2]);
    let lo = c[0].min(c[1]).min(c[2]);
    hi - lo
}

fn rgb_l1_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
}

fn hue_ratio(c: [f32; 3]) -> [f32; 3] {
    let sum = (c[0] + c[1] + c[2]).max(1e-6);
    [c[0] / sum, c[1] / sum, c[2] / sum]
}

#[test]
fn thin_film_bounds_spectral_and_angle_shifts() {
    // Sweep thickness, angle, film/base IORs for energy bounds [0, 1].
    for &cos_t in &[0.0, 0.05, 0.35, 0.7, 1.0] {
        for &d_nm in &[0.0, 80.0, 120.0, 220.0, 320.0, 450.0, 800.0, 5000.0] {
            for &(n1, n2) in &[(1.33, 1.0), (1.46, 1.6), (1.5, 2.4), (1.8, 1.33)] {
                let c = thin_film_rgb(cos_t, d_nm, n1, n2);
                assert_rgb_unit("thin_film", c);
            }
            let cond = thin_film_conductor_rgb(cos_t, d_nm, 1.46, 3.9, 0.05);
            assert_rgb_unit("thin_film_cond", cond);
        }
    }

    // Spectral shift across thickness_nm = 120 -> 450 nm: vivid hues, not gray!
    let c120 = thin_film_rgb(1.0, 120.0, 1.46, 1.6);
    let c450 = thin_film_rgb(1.0, 450.0, 1.46, 1.6);
    assert!(chroma_spread(c120) > 0.008, "120nm should be chromatic: {c120:?}");
    assert!(chroma_spread(c450) > 0.015, "450nm should be chromatic: {c450:?}");
    assert!(
        rgb_l1_dist(hue_ratio(c120), hue_ratio(c450)) > 0.25,
        "120nm vs 450nm should shift hue sharply: {c120:?} vs {c450:?}"
    );

    // Stronger contrast on SiO2-on-silicon wafer conductor.
    let w120 = thin_film_conductor_rgb(1.0, 120.0, 1.46, 3.9, 0.05);
    let w450 = thin_film_conductor_rgb(1.0, 450.0, 1.46, 3.9, 0.05);
    assert!(chroma_spread(w120) > 0.08, "wafer 120nm chroma low: {w120:?}");
    assert!(chroma_spread(w450) > 0.08, "wafer 450nm chroma low: {w450:?}");
    assert!(
        rgb_l1_dist(hue_ratio(w120), hue_ratio(w450)) > 0.20,
        "wafer 120nm vs 450nm should shift hue: {w120:?} vs {w450:?}"
    );

    // Angle shift: cos_theta = 1.0 vs 0.35.
    let normal_view = thin_film_rgb(1.0, 320.0, 1.5, 2.2);
    let oblique_view = thin_film_rgb(0.35, 320.0, 1.5, 2.2);
    assert!(
        rgb_l1_dist(hue_ratio(normal_view), hue_ratio(oblique_view)) > 0.12,
        "angle shift should change hue: {normal_view:?} vs {oblique_view:?}"
    );

    // Zero thickness collapses to bare dielectric Fresnel (achromatic).
    let bare = thin_film_rgb(1.0, 0.0, 1.46, 1.5);
    let expected = fresnel_dielectric(1.0, 1.5);
    for k in 0..3 {
        assert!((bare[k] - expected).abs() < 1e-5, "bare={bare:?} expected={expected}");
    }
}

#[test]
fn fresnel_exact_endpoints() {
    let f0 = [0.04, 0.25, 0.91];
    let at_normal = fresnel_schlick(1.0, f0);
    let at_grazing = fresnel_schlick(0.0, f0);
    for k in 0..3 {
        assert!((at_normal[k] - f0[k]).abs() < 1e-6);
        assert!((at_grazing[k] - 1.0).abs() < 1e-6);
    }

    // Dielectric glass IOR 1.5 at normal incidence -> ((1-1.5)/(1+1.5))^2 = 0.04.
    assert!((fresnel_dielectric(1.0, 1.5) - 0.04).abs() < 1e-5);
    assert!((fresnel_dielectric(0.0, 1.5) - 1.0).abs() < 1e-5);
    // Total internal reflection from denser medium (ior < 1.0) at grazing.
    assert!((fresnel_dielectric(0.1, 0.75) - 1.0).abs() < 1e-6);
}

#[test]
fn ggx_positivity_energy_and_grazing() {
    let n = [0.0, 0.0, 1.0];
    let v = [0.0, 0.0, 1.0];
    let l = [0.0, 0.0, 1.0];
    let f0 = [0.04, 0.04, 0.04];

    let r0 = ggx_specular(n, v, l, 0.0, f0);
    let r5 = ggx_specular(n, v, l, 0.5, f0);
    let r1 = ggx_specular(n, v, l, 1.0, f0);
    assert_rgb_nonneg("ggx_r0", r0);
    assert_rgb_nonneg("ggx_r5", r5);
    assert_rgb_nonneg("ggx_r1", r1);

    // Textbook normal-incidence peaks: D*Vis*F = F / (4*pi*a2).
    let expected_r5 = 0.04 / (4.0 * core::f32::consts::PI * 0.0625);
    let expected_r1 = 0.04 / (4.0 * core::f32::consts::PI * 1.0);
    assert!((r5[0] - expected_r5).abs() < 1e-3, "r5={r5:?} expected={expected_r5}");
    assert!((r1[0] - expected_r1).abs() < 1e-4, "r1={r1:?} expected={expected_r1}");
    assert!(r0[0] > r5[0] && r5[0] > r1[0], "smoother peak must be taller");

    // Grazing n·v = 0 must be strictly finite and zero (no NaN/Inf).
    let v_grazing = [1.0, 0.0, 0.0];
    let g = ggx_specular(n, v_grazing, l, 0.3, f0);
    assert_rgb_nonneg("ggx_grazing", g);
    assert_eq!(g, [0.0, 0.0, 0.0]);

    // Near-grazing n·v = 1e-4 must stay finite and non-negative.
    let v_near = [1.0, 0.0, 1e-4];
    let gn = ggx_specular(n, v_near, [0.0, 0.0, 1.0], 0.2, f0);
    assert_rgb_nonneg("ggx_near_grazing", gn);
}

#[test]
fn subsurface_backlit_exceeds_frontlit_for_thin_edges() {
    let n = [0.0, 0.0, 1.0];
    let v = [0.0, 0.0, 1.0];
    let teal = [0.15, 0.85, 0.78];

    let backlit = subsurface_wrap(n, v, [0.0, 0.0, -1.0], teal, 0.1, 1.0);
    let frontlit = subsurface_wrap(n, v, [0.0, 0.0, 1.0], teal, 0.1, 1.0);
    let thick = subsurface_wrap(n, v, [0.0, 0.0, -1.0], teal, 1.0, 1.0);

    assert_rgb_nonneg("sss_back", backlit);
    assert_rgb_nonneg("sss_front", frontlit);
    assert_rgb_nonneg("sss_thick", thick);
    assert!(
        backlit[1] > frontlit[1] * 3.0,
        "thin backlit should strongly exceed frontlit: {backlit:?} vs {frontlit:?}"
    );
    assert!(
        backlit[1] > thick[1] * 3.0,
        "thin backlit should strongly exceed thick: {backlit:?} vs {thick:?}"
    );
}

#[test]
fn micro_glint_spark_decays_to_smooth_average() {
    let n = [0.0, 0.0, 1.0];
    let h = [0.0, 0.0, 1.0];
    let mut far_vals = Vec::new();
    let mut near_vals = Vec::new();
    for i in 0..32 {
        let p = [i as f32 * 0.0017, (i as f32 * 0.0031).sin() * 0.01, 0.0];
        let near = micro_glint_spark(p, n, h, 0.0001, 0.001, 0.6, 42);
        let far = micro_glint_spark(p, n, h, 0.05, 0.001, 0.6, 42);
        assert!((0.0..=1.0).contains(&near) && near.is_finite());
        assert!((0.0..=1.0).contains(&far) && far.is_finite());
        near_vals.push(near);
        far_vals.push(far);
    }
    let far_spread = far_vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        - far_vals.iter().cloned().fold(f32::INFINITY, f32::min);
    let near_spread = near_vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        - near_vals.iter().cloned().fold(f32::INFINITY, f32::min);
    assert!(far_spread < 1e-6, "far field should be phase-independent: spread={far_spread}");
    assert!(near_spread > 0.01, "near field should show discrete spark variance: spread={near_spread}");
}

#[test]
fn nan_inf_and_negative_inputs_are_finite_and_bounded() {
    for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, -1000.0] {
        assert_rgb_unit("tf_cos", thin_film_rgb(bad, 300.0, 1.5, 1.8));
        assert_rgb_unit("tf_d", thin_film_rgb(0.8, bad, 1.5, 1.8));
        assert_rgb_unit("tf_n1", thin_film_rgb(0.8, 300.0, bad, 1.8));
        assert_rgb_unit("tf_n2", thin_film_rgb(0.8, 300.0, 1.5, bad));
        assert_rgb_unit("tfc", thin_film_conductor_rgb(bad, bad, bad, bad, bad));
        assert_rgb_unit("schlick", fresnel_schlick(bad, [bad, -1.0, 2.0]));
        let fd = fresnel_dielectric(bad, bad);
        assert!(fd.is_finite() && (0.0..=1.0).contains(&fd));
        assert_rgb_nonneg(
            "ggx_bad",
            ggx_specular([bad, 0.0, 1.0], [0.0, bad, 1.0], [0.0, 0.0, bad], bad, [bad, 0.5, -1.0]),
        );
        assert_rgb_nonneg(
            "sss_bad",
            subsurface_wrap([bad, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [bad, 2.0, -1.0], bad, bad),
        );
        let g = micro_glint_spark([bad, 0.0, 0.0], [bad, 0.0, 1.0], [0.0, 0.0, 1.0], bad, bad, bad, u32::MAX);
        assert!(g.is_finite() && (0.0..=1.0).contains(&g));
    }

    // Extreme finite coordinates for micro_glint_spark (no i32 overflow).
    let g_huge = micro_glint_spark([1.0e20, -1.0e20, 1.0e12], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 0.0001, 0.001, 0.8, 7);
    assert!(g_huge.is_finite() && (0.0..=1.0).contains(&g_huge));
}

#[test]
fn wgsl_twin_exports_and_delimiters() {
    for sig in [
        "fn opt_thin_film_rgb(",
        "fn opt_thin_film_conductor_rgb(",
        "fn opt_fresnel_schlick(",
        "fn opt_fresnel_dielectric(",
        "fn opt_ggx_specular(",
        "fn opt_subsurface_wrap(",
        "fn opt_micro_glint_spark(",
    ] {
        assert!(OPTICS_WGSL.contains(sig), "missing WGSL export: {sig}");
    }
    assert!(!OPTICS_WGSL.contains("@group"), "OPTICS_WGSL must have zero bindings");
    assert!(!OPTICS_WGSL.contains("@binding"), "OPTICS_WGSL must have zero bindings");
    assert!(!OPTICS_WGSL.contains("pow("), "OPTICS_WGSL must avoid unsafe pow()");

    let (mut paren, mut brace) = (0i32, 0i32);
    for ch in OPTICS_WGSL.chars() {
        match ch {
            '(' => paren += 1,
            ')' => paren -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            _ => {}
        }
        assert!(paren >= 0 && brace >= 0, "unbalanced WGSL delimiter");
    }
    assert_eq!(paren, 0, "unclosed WGSL '('");
    assert_eq!(brace, 0, "unclosed WGSL '{{'");
}
