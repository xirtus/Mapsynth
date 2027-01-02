// SPDX-License-Identifier: MPL-2.0
//! Analytic botanical card & relief evaluator (pure-Rust twin of
//! [`JUNGLE_FLORA_WGSL`] / `src/shaders/jungle_flora.wgsl`).
//!
//! Replaces raster leaf and flower alpha atlases with **0 texture bytes**,
//! infinite macro zoom, resolution-invariant `px`-attenuated roughness/subsurface
//! collapse, and a 3D cupped card mesh emitter so silhouettes never read flat.

use std::f32::consts::{PI, TAU};

/// Self-contained zero-binding WGSL shader source (`jf_` prefixed exact twin).
pub const JUNGLE_FLORA_WGSL: &str = include_str!("shaders/jungle_flora.wgsl");

/// Supported analytic botanical card archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FloraCardKind {
    /// 3-leaflet radiating palmate cluster joined at a top stem.
    LeafA = 0,
    /// 4-variant curled heart-shaped vine leaf with recessed midrib and lateral veins.
    LeafB = 1,
    /// 4-variant angled/cupped 5-petal radial red tropical blossom with golden stamens.
    Flower = 2,
    /// Soft organic lumpy velvety bryophyte moss cushion cluster.
    MossTuft = 3,
}

impl FloraCardKind {
    /// All botanical card kinds in `repr(u32)` order.
    pub const ALL: [FloraCardKind; 4] = [
        FloraCardKind::LeafA,
        FloraCardKind::LeafB,
        FloraCardKind::Flower,
        FloraCardKind::MossTuft,
    ];
}

/// One evaluated botanical card sample at card-space `uv` in `[-1, 1]^2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloraSample {
    /// Linear RGB albedo in `[0, 1]`.
    pub albedo: [f32; 3],
    /// Unit surface normal in card tangent space (`+Z` faces viewer).
    pub normal: [f32; 3],
    /// Perceptual GGX roughness in `[0.04, 1.0]` (includes collapsed sub-pixel vein variance).
    pub rough: f32,
    /// Smoothly anti-aliased alpha coverage in `[0, 1]`.
    pub alpha: f32,
    /// Local relief height relative to the nominal card plane.
    pub height: f32,
    /// Subsurface translucency factor in `[0, 1]`.
    pub sss: f32,
    /// Local self-ambient occlusion in `[0, 1]` (`1` = unoccluded).
    pub ao: f32,
}

impl Default for FloraSample {
    fn default() -> Self {
        Self {
            albedo: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            rough: 0.5,
            alpha: 0.0,
            height: 0.0,
            sss: 0.0,
            ao: 1.0,
        }
    }
}

/// One vertex of a 3D cupped/arched botanical card mesh.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloraVertex {
    /// Local 3D position (`x, y` in `[-1, 1]`, `z` curl/cup displacement).
    pub pos: [f32; 3],
    /// Card-space coordinates in `[-1, 1]^2` matching [`eval_flora`].
    pub uv: [f32; 2],
    /// Unit vertex normal in local card space (`+Z` outward).
    pub normal: [f32; 3],
}

#[derive(Clone, Copy)]
struct HeightEval {
    h: f32,
    sdf: f32,
    albedo: [f32; 3],
    rough: f32,
    sss: f32,
    ao: f32,
}

#[derive(Clone, Copy)]
struct LeafletHit {
    sdf: f32,
    t: f32,
    u: f32,
}

#[derive(Clone, Copy)]
struct LeafBParams {
    rot: f32,
    curl_dir: f32,
    curl_amp: f32,
    aspect: f32,
    lobe_depth: f32,
    warmth: f32,
    warp_seed: f32,
}

#[derive(Clone, Copy)]
struct FlowerParams {
    rot: f32,
    tilt_x: f32,
    tilt_y: f32,
    squash: f32,
    petal_w: f32,
    ruffle: f32,
    hue_shift: f32,
}

#[inline]
fn ss(a: f32, b: f32, x: f32) -> f32 {
    let denom = b - a;
    if denom.abs() < 1e-12 {
        return if x >= b { 1.0 } else { 0.0 };
    }
    let t = ((x - a) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn keep(w: f32, px: f32) -> f32 {
    ss(1.0, 3.0, w / px.max(1e-7))
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k.max(1e-5)).clamp(0.0, 1.0);
    lerp(b, a, h) - k * h * (1.0 - h)
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

#[inline]
fn fract(x: f32) -> f32 {
    x - x.floor()
}

#[inline]
fn hash2(ix: i32, iy: i32, seed: u32) -> u32 {
    let mut h = (ix as u32)
        .wrapping_mul(0x8da6_b343)
        .wrapping_add((iy as u32).wrapping_mul(0xd816_3841))
        .wrapping_add(seed.wrapping_mul(0xcb1a_b31f));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

#[inline]
fn unit_f32(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.0
}

#[inline]
fn noise2(p: [f32; 2], seed: u32) -> f32 {
    let ix_f = p[0].floor();
    let iy_f = p[1].floor();
    let fx = p[0] - ix_f;
    let fy = p[1] - iy_f;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let ix = ix_f as i32;
    let iy = iy_f as i32;
    let a = unit_f32(hash2(ix, iy, seed));
    let b = unit_f32(hash2(ix.wrapping_add(1), iy, seed));
    let c = unit_f32(hash2(ix, iy.wrapping_add(1), seed));
    let d = unit_f32(hash2(ix.wrapping_add(1), iy.wrapping_add(1), seed));
    lerp(lerp(a, b, ux), lerp(c, d, ux), uy)
}

fn fbm2(p: [f32; 2], seed: u32) -> f32 {
    let mut acc = 0.0;
    let mut amp = 0.5;
    let mut q = p;
    for i in 0..3u32 {
        acc += amp * (noise2(q, seed.wrapping_add(i.wrapping_mul(19))) - 0.5);
        let nx = (0.80 * q[0] - 0.60 * q[1]) * 2.07 + 1.3;
        let ny = (0.60 * q[0] + 0.80 * q[1]) * 2.07 + 2.7;
        q = [nx, ny];
        amp *= 0.5;
    }
    acc
}

#[inline]
fn rot2(p: [f32; 2], ang: f32) -> [f32; 2] {
    let c = ang.cos();
    let s = ang.sin();
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

#[inline]
fn sd_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let denom = (bax * bax + bay * bay).max(1e-8);
    let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !l2.is_finite() || l2 < 1e-14 {
        [0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 / l2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    }
}

#[inline]
fn sanitize_uv(uv: [f32; 2]) -> [f32; 2] {
    let x = if uv[0].is_finite() { uv[0] } else { 0.0 };
    let y = if uv[1].is_finite() { uv[1] } else { 0.0 };
    [x.clamp(-4.0, 4.0), y.clamp(-4.0, 4.0)]
}

#[inline]
fn clamp_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

fn eval_leaflet(
    lp: [f32; 2],
    len_v: f32,
    half_w: f32,
    curve: f32,
    wave_amp: f32,
    wave_freq: f32,
    seed_f: f32,
) -> LeafletHit {
    let t = lp[1] / len_v.max(1e-4);
    let tc = t.clamp(0.0, 1.0);
    let xc = lp[0] - curve * tc * tc;

    let env = (PI * tc.max(1e-5).powf(0.70)).sin() * (1.0 - 0.14 * tc);
    let wave = 1.0 + wave_amp * (tc * wave_freq * TAU + seed_f).sin() * (PI * tc).sin();
    let w = (half_w * env * wave).max(0.0);

    let dy = if t < 0.0 {
        -t * len_v
    } else if t > 1.0 {
        (t - 1.0) * len_v
    } else {
        0.0
    };

    let mut sdf = xc.abs() - w;
    if dy > 0.0 {
        let ex = (xc.abs() - w).max(0.0);
        sdf = (ex * ex + dy * dy).sqrt();
    }

    let u = (xc / w.max(0.025)).clamp(-1.4, 1.4);
    LeafletHit { sdf, t: tc, u }
}

/// Leaf A: 3-leaflet radiating palmate cluster joined at a top stem.
fn eval_leaf_a(uv: [f32; 2], variant: u32, px: f32) -> HeightEval {
    let v = variant & 3;
    let vf = v as f32;
    let card_rot = (vf - 1.5) * 0.08;
    let p = rot2(uv, card_rot);

    let warp_x = fbm2([p[0] * 3.1 + vf * 1.7, p[1] * 3.1], 101 + v * 7) * 0.032;
    let warp_y = fbm2([p[0] * 3.1 + 3.3, p[1] * 3.1 + vf * 2.1], 137 + v * 7) * 0.022;
    let pw = [p[0] + warp_x, p[1] + warp_y];

    let hub = [0.0, 0.50];
    let stem_sdf = sd_segment(p, [0.0, 0.44], [0.02 * (vf - 1.5), 0.88]) - 0.022;

    let q0 = [pw[0] - hub[0], pw[1] - hub[1]];
    let h0 = eval_leaflet([q0[0], -q0[1]], 1.32, 0.255, 0.03 * (vf - 1.5), 0.085, 4.5, 0.4 + vf * 1.3);

    let ang_l = 0.68 + 0.05 * (vf * 1.9).sin();
    let ql = rot2([pw[0] - (hub[0] - 0.03), pw[1] - (hub[1] - 0.02)], ang_l);
    let hl = eval_leaflet([ql[0], -ql[1]], 0.94, 0.225, -0.045, 0.095, 4.0, 1.8 + vf * 0.9);

    let ang_r = -(0.68 + 0.05 * (vf * 1.7).cos());
    let qr = rot2([pw[0] - (hub[0] + 0.03), pw[1] - (hub[1] - 0.02)], ang_r);
    let hr = eval_leaflet([qr[0], -qr[1]], 0.96, 0.225, 0.045, 0.095, 4.0, 3.1 + vf * 1.1);

    let mut best = h0;
    let mut best_id = 0u32;
    let mut best_z = 0.028 - h0.sdf.max(0.0) * 0.5;

    let zl = -hl.sdf.max(0.0) * 0.5;
    if hl.sdf < best.sdf && (best.sdf > 0.015 || zl > best_z) {
        best = hl;
        best_id = 1;
        best_z = zl;
    }
    let zr = 0.010 - hr.sdf.max(0.0) * 0.5;
    if hr.sdf < best.sdf && (best.sdf > 0.015 || zr > best_z) {
        best = hr;
        best_id = 2;
    }

    let use_stem = stem_sdf < best.sdf;
    let sdf = best.sdf.min(stem_sdf);

    let keep_mid = keep(0.022, px);
    let keep_lat = keep(0.018, px);
    let keep_mic = keep(0.0085, px);

    let t = best.t;
    let au = best.u.abs();

    let mid_w = (0.075 + 0.045 * (1.0 - t)).max(0.02);
    let mid_r = au / mid_w;
    let mid_crease = (-(mid_r * mid_r)).exp();

    let vein_wob = noise2([t * 7.0, best.u * 4.0], 211 + best_id * 17) * 0.14;
    let vein_arg = (t - 0.25 * au * (1.0 + 0.20 * t) + vein_wob * 0.08) * 11.5;
    let vf_dist = (fract(vein_arg) - 0.5).abs() * 2.0;
    let lat_mask = ss(0.06, 0.22, au)
        * (1.0 - ss(0.80, 1.0, au))
        * ss(0.04, 0.16, t)
        * (1.0 - ss(0.90, 0.99, t));
    let lv_r = vf_dist / 0.21;
    let lat_vein = (-(lv_r * lv_r)).exp() * lat_mask;

    let micro_n = (noise2([p[0] * 32.0 + vf * 5.0, p[1] * 32.0], 307) - 0.5) * 2.0;

    let edge_undul = 0.018 * (t * 9.0 + best_id as f32 * 2.0).sin() * au * au;
    let sr = (1.0 - (stem_sdf + 0.022).max(0.0) / 0.022).clamp(0.0, 1.0);
    let h_stem = 0.055 + 0.024 * sr.sqrt();
    let v_fold = 0.058 * (1.0 - ss(0.0, 0.88, au)) * (1.0 - 0.35 * t);
    let arch = 0.072 * (t * PI).sin();
    let layer_lift = if best_id == 0 { 0.024 } else { 0.010 };
    let h_blade = layer_lift + v_fold + arch + edge_undul
        - 0.012 * mid_crease * keep_mid
        - 0.0066 * lat_vein * keep_lat
        + 0.003 * micro_n * keep_mic;
    let stem_blend = ss(0.020, -0.020, stem_sdf - best.sdf);
    let h = lerp(h_blade, h_stem, stem_blend);

    let deep_em = [0.032, 0.078, 0.022];
    let mid_em = [0.075, 0.145, 0.038];
    let warm_olive = [0.140, 0.210, 0.055];
    let vein_col = [0.135, 0.220, 0.058];
    let stem_col = [0.082, 0.108, 0.034];

    let blade_grad = (0.15 + 0.65 * t + 0.20 * au + 0.10 * fbm2([pw[0] * 5.0, pw[1] * 5.0], 401 + v)).clamp(0.0, 1.0);
    let mut col = lerp3(deep_em, mid_em, ss(0.0, 0.55, blade_grad));
    col = lerp3(col, warm_olive, ss(0.45, 1.0, blade_grad));
    col = lerp3(col, vein_col, (mid_crease * 0.36 * keep_mid + lat_vein * 0.20 * keep_lat).clamp(0.0, 0.48));
    let shade = 0.94 + if best_id == 0 { 0.07 } else { 0.0 } - if best_id == 1 { 0.04 } else { 0.0 };
    col = [col[0] * shade, col[1] * shade, col[2] * shade];
    col = lerp3(col, stem_col, if use_stem { 1.0 } else { stem_blend * 0.75 });

    let micro_var = (1.0 - keep_mid) * 0.022 + (1.0 - keep_lat) * 0.048 + (1.0 - keep_mic) * 0.024;
    let rough = if use_stem {
        (0.46 + 0.04 * (1.0 - keep_mic)).clamp(0.42, 0.52)
    } else {
        (0.25 + 0.058 * au + 0.028 * (1.0 - ss(0.0, 0.35, mid_crease)) + micro_var).clamp(0.24, 0.44)
    };

    let sss = if use_stem {
        0.10
    } else {
        (0.20 + 0.42 * ss(0.35, 1.0, au) + 0.16 * t - 0.12 * mid_crease).clamp(0.10, 0.80)
    };

    let dx_h = p[0] - hub[0];
    let dy_h = p[1] - hub[1];
    let hub_ao = ss(0.05, 0.32, (dx_h * dx_h + dy_h * dy_h).sqrt());
    let flank_seam = if best_id != 0 { ss(-0.02, 0.06, h0.sdf) } else { 1.0 };
    let ao = (0.62 + 0.38 * hub_ao * flank_seam - 0.09 * mid_crease * keep_mid).clamp(0.38, 1.0);

    HeightEval {
        h,
        sdf,
        albedo: clamp_rgb(col),
        rough: rough.clamp(0.04, 1.0),
        sss: sss.clamp(0.0, 1.0),
        ao: ao.clamp(0.0, 1.0),
    }
}

fn leaf_b_params(variant: u32) -> LeafBParams {
    match variant & 3 {
        0 => LeafBParams {
            rot: -0.14,
            curl_dir: 1.0,
            curl_amp: 0.085,
            aspect: 0.96,
            lobe_depth: 0.23,
            warmth: 0.25,
            warp_seed: 0.7,
        },
        1 => LeafBParams {
            rot: 0.20,
            curl_dir: -1.0,
            curl_amp: 0.110,
            aspect: 0.84,
            lobe_depth: 0.31,
            warmth: 0.52,
            warp_seed: 2.3,
        },
        2 => LeafBParams {
            rot: -0.28,
            curl_dir: 0.65,
            curl_amp: 0.072,
            aspect: 1.08,
            lobe_depth: 0.26,
            warmth: 0.80,
            warp_seed: 4.1,
        },
        _ => LeafBParams {
            rot: 0.26,
            curl_dir: -0.82,
            curl_amp: 0.098,
            aspect: 0.90,
            lobe_depth: 0.34,
            warmth: 0.38,
            warp_seed: 5.9,
        },
    }
}

/// Leaf B: 4-variant curled heart-shaped vine leaf with recessed midrib and lateral feather veins.
fn eval_leaf_b(uv: [f32; 2], variant: u32, px: f32) -> HeightEval {
    let v = variant & 3;
    let vp = leaf_b_params(v);
    let pr = rot2(uv, vp.rot);

    let curl_shift = vp.curl_dir * vp.curl_amp * pr[1] * pr[1];
    let nwx = fbm2([pr[0] * 2.6 + vp.warp_seed, pr[1] * 2.6 + 1.1], 503 + v * 13);
    let nwy = fbm2([pr[0] * 2.6 + 2.9, pr[1] * 2.6 + vp.warp_seed], 541 + v * 13);
    let p = [(pr[0] - curl_shift) / vp.aspect + nwx * 0.048, pr[1] + nwy * 0.048];

    // Cordate (heart-shaped) vine leaf: twin rounded basal lobes dipping clearly
    // below the petiole sinus at x=0, tapering gracefully to a pointed drip tip.
    let lobe_x = 0.260 + 0.030 * vp.lobe_depth;
    let lobe_y = -0.250 - 0.145 * vp.lobe_depth;
    let lobe_rx = 0.268 + 0.030 * vp.lobe_depth;
    let lobe_ry = 0.235 + 0.275 * vp.lobe_depth;
    let lobe_tilt = 0.19;

    // Evaluate symmetric twin basal ear lobes (tilted slightly outward).
    let lp_abs = [p[0].abs() - lobe_x, p[1] - lobe_y];
    let q_lobe = rot2(lp_abs, lobe_tilt);
    let lx = q_lobe[0] / lobe_rx;
    let ly = q_lobe[1] / lobe_ry;
    let l_dnorm = (lx * lx + ly * ly).sqrt();
    let lobes_sdf = (l_dnorm - 1.0) * (0.5 * (lobe_rx + lobe_ry));

    // Main tapered blade sweeping from the broad shoulders to an acuminate drip tip.
    let t_body = (p[1] + 0.30) / 1.08;
    let tc_body = t_body.clamp(0.0, 1.0);
    let tip_pow = (1.0 - tc_body).max(1e-5).powf(0.76);
    let shoulder = 0.62 + 0.56 * (PI * tc_body.max(1e-5).powf(0.45)).sin();
    let margin_wave = 1.0 + 0.042 * (tc_body * 14.0 + vp.warp_seed).sin() * (PI * tc_body).sin();
    let half_w = 0.49 * tip_pow * shoulder * margin_wave;

    let dy_body = if t_body < 0.0 {
        -t_body * 1.08
    } else if t_body > 1.0 {
        (t_body - 1.0) * 1.08
    } else {
        0.0
    };
    let mut main_sdf = p[0].abs() - half_w;
    if dy_body > 0.0 {
        let ex = (p[0].abs() - half_w).max(0.0);
        main_sdf = (ex * ex + dy_body * dy_body).sqrt();
    }

    // Union the main blade and twin rounded basal lobes smoothly.
    let raw_blade = smin(main_sdf, lobes_sdf, 0.055);

    // Carve an authentic concave heart-shaped basal sinus rising above the lobe tips.
    let sinus_top_y = -0.20 + 0.10 * vp.lobe_depth;
    let sinus_t = ((sinus_top_y - p[1]) / 0.54).clamp(0.0, 1.0);
    let sinus_w = 0.024 + (0.145 + 0.145 * vp.lobe_depth) * sinus_t.powf(0.85);
    let sinus_dx = p[0].abs() - sinus_w;
    let sinus_dy = p[1] - sinus_top_y;
    let sinus_sdf = sinus_dx.max(0.0).hypot(sinus_dy.max(0.0)) + sinus_dx.max(sinus_dy).min(0.0);
    let blade_sdf = smax(raw_blade, -sinus_sdf, 0.032);

    // Slender petiole stem entering right inside the basal heart sinus.
    let stem_sdf = sd_segment(p, [0.0, sinus_top_y - 0.01], [0.06 * vp.curl_dir, -0.80]) - 0.022;

    let use_stem = stem_sdf < blade_sdf && p[1] < sinus_top_y - 0.02;
    let sdf = blade_sdf.min(stem_sdf);

    // Continuous normalized longitudinal/lateral coords spanning lobes + blade.
    let t = (p[1] + 0.58) / 1.36;
    let tc = t.clamp(0.0, 1.0);
    let eff_w = (half_w.max(lobe_x + lobe_rx * (1.0 - ((p[1] - lobe_y) / lobe_ry).powi(2)).max(0.0).sqrt())).max(0.03);
    let au = (p[0].abs() / eff_w).clamp(0.0, 1.3);
    let keep_mid = keep(0.026, px);
    let keep_lat = keep(0.022, px);
    let keep_ret = keep(0.010, px);

    // Recessed central midrib running from the sinus up into the drip tip.
    let mid_w = (0.040 + 0.025 * (1.0 - tc_body)).max(0.015);
    let mr = p[0] / mid_w;
    let mid_crease = (-(mr * mr)).exp() * ss(sinus_top_y - 0.03, sinus_top_y + 0.08, p[1]) * (1.0 - ss(0.95, 1.02, t_body));

    // Soft diagonal feather veins curving gracefully out & up (including basal cordate pair).
    let vein_coord = (tc - 0.31 * p[0].abs() - 0.10 * p[0] * p[0]) * 8.6
        + 0.14 * noise2([p[0] * 6.0, p[1] * 6.0], 607 + v);
    let vf_d = (fract(vein_coord) - 0.5).abs() * 2.0;
    let lat_env = ss(0.02, 0.12, p[0].abs())
        * (1.0 - ss(0.82, 1.0, au))
        * ss(0.03, 0.12, tc)
        * (1.0 - ss(0.92, 1.0, tc));
    let lr = vf_d / 0.21;
    let lat_vein = (-(lr * lr)).exp() * lat_env;

    let cell_a = (p[0] * 24.0 + p[1] * 19.0 + noise2([p[0] * 14.0, p[1] * 14.0], 653 + v) * 2.2).sin().abs();
    let cell_b = (p[0] * 17.0 - p[1] * 26.0 + noise2([p[0] * 16.0, p[1] * 16.0], 677 + v) * 2.0).sin().abs();
    let retic = (1.0 - ss(0.0, 0.24, cell_a.min(cell_b))) * (1.0 - mid_crease);

    let spoon_cup = 0.075 * (1.0 - ss(0.0, 0.95, au)) * (0.7 + 0.3 * (tc * PI).sin());
    let tip_droop = 0.055 * (tc * PI).sin() - 0.038 * tc * tc * tc;
    let curl_z = vp.curl_dir * 0.040 * p[0] * (0.3 + 0.7 * tc);

    let sr = (1.0 - (stem_sdf + 0.022).max(0.0) / 0.022).clamp(0.0, 1.0);
    let h_stem = 0.032 + 0.022 * sr.sqrt();
    let h_blade = 0.04 + spoon_cup + tip_droop + curl_z
        - 0.020 * mid_crease * keep_mid
        - 0.012 * lat_vein * keep_lat
        - 0.0045 * retic * keep_ret;
    let stem_blend = ss(0.020, -0.020, stem_sdf - blade_sdf) * ss(sinus_top_y + 0.05, sinus_top_y - 0.07, p[1]);
    let h = lerp(h_blade, h_stem, stem_blend);

    let dark_forest = [0.030, 0.074, 0.020];
    let mid_jade = [0.072, 0.140, 0.036];
    let tip_yellow = [0.142, 0.215, 0.056];
    let vein_hi = [0.132, 0.212, 0.054];
    let stem_col = [0.075, 0.104, 0.030];

    let g = (tc * 0.72 + vp.warmth * 0.26 + fbm2([p[0] * 4.5, p[1] * 4.5], 701 + v) * 0.16).clamp(0.0, 1.0);
    let mut col = lerp3(dark_forest, mid_jade, ss(0.0, 0.58, g));
    col = lerp3(col, tip_yellow, ss(0.55, 1.0, g));
    col = lerp3(col, vein_hi, (mid_crease * 0.32 * keep_mid + lat_vein * 0.20 * keep_lat).clamp(0.0, 0.45));
    let trough = 1.0 - 0.09 * mid_crease * keep_mid - 0.05 * lat_vein * keep_lat;
    col = [col[0] * trough, col[1] * trough, col[2] * trough];
    col = lerp3(col, stem_col, if use_stem { 1.0 } else { stem_blend * 0.75 });

    let collapsed = (1.0 - keep_mid) * 0.045 + (1.0 - keep_lat) * 0.078 + (1.0 - keep_ret) * 0.042;
    let rough = if use_stem {
        (0.46 + 0.04 * (1.0 - keep_ret)).clamp(0.42, 0.52)
    } else {
        (0.24 + 0.055 * au + 0.025 * (1.0 - tc) + collapsed).clamp(0.24, 0.44)
    };

    let sss = if use_stem {
        0.10
    } else {
        (0.16 + 0.38 * ss(0.42, 1.0, au) + 0.15 * tc * vp.warmth - 0.10 * mid_crease).clamp(0.10, 0.78)
    };

    let ndy = p[1] + 0.22;
    let notch_ao = ss(0.0, 0.22, (p[0] * p[0] + ndy * ndy).sqrt());
    let ao = (0.68 + 0.32 * notch_ao - 0.11 * mid_crease * keep_mid - 0.06 * lat_vein * keep_lat).clamp(0.38, 1.0);

    HeightEval {
        h,
        sdf,
        albedo: clamp_rgb(col),
        rough: rough.clamp(0.04, 1.0),
        sss: sss.clamp(0.0, 1.0),
        ao: ao.clamp(0.0, 1.0),
    }
}

fn flower_params(variant: u32) -> FlowerParams {
    match variant & 3 {
        0 => FlowerParams {
            rot: 0.12,
            tilt_x: 0.0,
            tilt_y: 0.0,
            squash: 1.0,
            petal_w: 0.36,
            ruffle: 0.032,
            hue_shift: 0.0,
        },
        1 => FlowerParams {
            rot: 0.58,
            tilt_x: 0.05,
            tilt_y: -0.04,
            squash: 0.86,
            petal_w: 0.40,
            ruffle: 0.045,
            hue_shift: 0.35,
        },
        2 => FlowerParams {
            rot: 1.05,
            tilt_x: -0.06,
            tilt_y: 0.03,
            squash: 0.91,
            petal_w: 0.34,
            ruffle: 0.038,
            hue_shift: 0.72,
        },
        _ => FlowerParams {
            rot: 1.62,
            tilt_x: 0.04,
            tilt_y: 0.05,
            squash: 0.83,
            petal_w: 0.38,
            ruffle: 0.050,
            hue_shift: 1.0,
        },
    }
}

/// Flower: 4-variant angled/cupped 5-petal radial red tropical blossom with golden stamens.
fn eval_flower(uv: [f32; 2], variant: u32, px: f32) -> HeightEval {
    let v = variant & 3;
    let vf = v as f32;
    let fp = flower_params(v);

    let p = [uv[0] - fp.tilt_x, (uv[1] - fp.tilt_y) / fp.squash];

    let keep_stri = keep(0.016, px);
    let keep_dot = keep(0.022, px);

    let mut best_sdf = 10.0f32;
    let mut best_h = -1.0f32;
    let mut best_t = 0.0f32;
    let mut best_u = 0.0f32;
    let mut best_id = 0u32;
    let mut seam_ao = 1.0f32;

    for k in 0..5i32 {
        let kf = k as f32;
        let jitter = (unit_f32(hash2(k, v as i32, 811)) - 0.5) * 0.12;
        let ang = fp.rot + kf * (TAU / 5.0) + jitter;
        let q = rot2(p, -ang);

        let p_len = 0.78 + (unit_f32(hash2(k, v as i32, 823)) - 0.5) * 0.08;
        let t = q[0] / p_len;
        let tc = t.clamp(0.0, 1.0);

        let lobe = tc.max(1e-5).powf(0.58) * (1.0 - tc * tc).max(0.0).sqrt();
        let ruf = 1.0 + fp.ruffle * (tc * 11.0 + kf * 2.1 + vf).sin() * tc;
        let hw = fp.petal_w * lobe * 1.18 * ruf;

        let dx = if t < 0.0 {
            -t * p_len
        } else if t > 1.0 {
            (t - 1.0) * p_len
        } else {
            0.0
        };
        let mut psdf = q[1].abs() - hw;
        if dx > 0.0 {
            let ey = (q[1].abs() - hw).max(0.0);
            psdf = (ey * ey + dx * dx).sqrt();
        }

        let u = (q[1] / hw.max(0.03)).clamp(-1.3, 1.3);
        let cup = 0.14 * tc * tc - 0.048 * ss(0.76, 1.0, tc);
        let twist = 0.026 * u * tc;
        let stri = (u * 14.0 + kf * 1.7).sin() * ss(0.12, 0.58, tc) * (1.0 - ss(0.84, 1.0, tc));
        let ph = 0.06 + cup + twist + 0.004 * stri * keep_stri + kf * 0.003;

        let inside_better = psdf < 0.0 && (best_sdf >= 0.0 || ph > best_h);
        let outside_better = best_sdf >= 0.0 && psdf < best_sdf;
        if inside_better {
            if best_sdf < 0.0 {
                seam_ao = seam_ao.min(0.76 + 0.24 * ss(0.0, 0.12, ph - best_h));
            }
            best_sdf = psdf;
            best_h = ph;
            best_t = tc;
            best_u = u;
            best_id = k as u32;
        } else if outside_better {
            best_sdf = psdf;
            best_h = ph;
            best_t = tc;
            best_u = u;
            best_id = k as u32;
        } else if psdf < 0.0 {
            seam_ao = seam_ao.min(0.78 + 0.22 * ss(0.0, 0.12, best_h - ph));
        }
    }

    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let throat_mask = 1.0 - ss(0.08, 0.34, r);
    let sdf = best_sdf.min(r - 0.18);

    let mut stamen = 0.0f32;
    let mut stamen_h = 0.0f32;
    for s in 0..8i32 {
        let sf = s as f32;
        let sa = fp.rot * 0.7 + sf * (TAU / 8.0) + 0.25 * (sf * 2.3 + vf).sin();
        let sr = 0.056 + 0.044 * unit_f32(hash2(s, v as i32, 911));
        let dx = p[0] - sa.cos() * sr;
        let dy = p[1] - sa.sin() * sr;
        let sd = (dx * dx + dy * dy).sqrt();
        let dot_w = 0.019 + 0.006 * unit_f32(hash2(s, v as i32, 929));
        let dm = 1.0 - ss(dot_w * 0.5, dot_w + px * 0.8, sd);
        stamen = stamen.max(dm);
        stamen_h = stamen_h.max(dm * 0.032);
    }
    let pistil = 1.0 - ss(0.016, 0.029 + px * 0.8, r);
    stamen = stamen.max(pistil * 0.85);
    stamen_h = stamen_h.max(pistil * 0.038);

    let maroon = [0.22, 0.016, 0.014];
    let crimson = lerp3([0.32, 0.025, 0.018], [0.38, 0.032, 0.022], fp.hue_shift);
    let scarlet = lerp3([0.64, 0.058, 0.032], [0.70, 0.072, 0.038], fp.hue_shift);
    let gold = [0.84, 0.56, 0.09];

    let stri_col = 0.028 * (best_u * 14.0 + best_id as f32 * 1.7).sin() * keep_stri * ss(0.14, 0.58, best_t);
    let mut col = lerp3(maroon, crimson, ss(0.06, 0.42, best_t));
    col = lerp3(col, scarlet, ss(0.42, 0.94, best_t));
    let shade = (1.0 - 0.14 * throat_mask + stri_col) * (0.95 + 0.07 * unit_f32(hash2(best_id as i32, v as i32, 953)));
    col = [col[0] * shade, col[1] * shade, col[2] * shade];
    col = lerp3(col, gold, stamen * (0.65 + 0.35 * keep_dot));

    let rough_var = (1.0 - keep_stri) * 0.032 + (1.0 - keep_dot) * 0.018 * throat_mask;
    let rough = (0.60 + 0.10 * throat_mask + 0.03 * best_u.abs() + rough_var).clamp(0.58, 0.76);
    let sss = (0.42 + 0.26 * ss(0.18, 0.95, best_t) - 0.12 * throat_mask - 0.18 * stamen).clamp(0.38, 0.70);

    let petal_h = best_h.max(0.06);
    let h = petal_h + stamen_h * keep_dot - 0.032 * throat_mask;
    let ao = ((0.64 + 0.36 * ss(0.02, 0.32, r)) * seam_ao).clamp(0.42, 1.0);

    HeightEval {
        h,
        sdf,
        albedo: clamp_rgb(col),
        rough: rough.clamp(0.04, 1.0),
        sss: sss.clamp(0.0, 1.0),
        ao: ao.clamp(0.0, 1.0),
    }
}

/// MossTuft: soft organic irregular velvety bryophyte moss cushion with multi-octave micro-tuft fuzz.
fn eval_moss_tuft(uv: [f32; 2], variant: u32, px: f32) -> HeightEval {
    let v = variant & 3;
    let vf = v as f32;
    let keep_bump = keep(0.022, px);
    let keep_fuzz = keep(0.0095, px);

    let warp_x = fbm2([uv[0] * 3.8 + vf * 1.9, uv[1] * 3.8 + 0.7], 1013 + v * 11) * 0.092;
    let warp_y = fbm2([uv[0] * 3.8 + 2.7, uv[1] * 3.8 + vf * 2.3], 1021 + v * 11) * 0.092;
    let pw = [uv[0] + warp_x, uv[1] + warp_y];

    let n_soft = fbm2([pw[0] * 5.2 + vf * 2.1, pw[1] * 5.2 + vf * 1.3], 1031 + v * 11);
    let ripple_coarse = fbm2([pw[0] * 7.8 + vf * 3.7, pw[1] * 7.8 + 1.3], 1039 + v * 7) * 0.044;
    let ripple_fine = fbm2([pw[0] * 17.5 + vf * 1.9, pw[1] * 17.5 + 4.1], 1043 + v * 13) * 0.022 * keep_bump;

    let cluster_rot = vf * 1.73 + 0.31;
    let cluster_off_x = (unit_f32(hash2(1, v as i32, 1009)) - 0.5) * 0.16;
    let cluster_off_y = (unit_f32(hash2(2, v as i32, 1009)) - 0.5) * 0.16;
    let patch_stretch_x = 0.88 + 0.24 * unit_f32(hash2(3, v as i32, 1009));
    let patch_stretch_y = 0.88 + 0.24 * unit_f32(hash2(4, v as i32, 1009));

    let mut comb_sdf = 10.0f32;
    let mut comb_h = 0.0f32;
    let mut tint_acc = 0.0f32;
    let mut tint_w = 0.0f32;

    // 12 irregular, widely varied overlapping moss pads fused smoothly (zero grape spheres).
    for i in 0..12i32 {
        let if_v = i as f32;
        let ha = unit_f32(hash2(i, v as i32, 1049));
        let hb = unit_f32(hash2(i, v as i32, 1063));
        let hc = unit_f32(hash2(i, v as i32, 1069));
        let hd = unit_f32(hash2(i, v as i32, 1087));

        let (dist, rx, ry, lh) = if i < 3 {
            // Broad irregular core cushion pads that fuse into a continuous mat.
            let d = 0.04 + 0.18 * hb;
            let r_base = 0.23 + 0.10 * hc;
            let asp = 1.05 + 0.42 * hd;
            (d, r_base * asp, r_base, 0.115 + 0.045 * hd)
        } else if i < 8 {
            // Mid-tier asymmetric spreading mounds.
            let d = 0.18 + 0.26 * hb;
            let r_base = 0.14 + 0.095 * hc;
            let asp = 1.0 + 0.50 * hd;
            (d, r_base * asp, r_base, 0.075 + 0.050 * hd)
        } else {
            // Small wispy edge tufts breaking the outer silhouette organically.
            let d = 0.28 + 0.24 * hb;
            let r_base = 0.085 + 0.075 * hc;
            let asp = 1.0 + 0.46 * hd;
            (d, r_base * asp, r_base, 0.045 + 0.040 * hd)
        };

        let ang = cluster_rot + if_v * 2.3999632 + (ha - 0.5) * 1.38;
        let cx = cluster_off_x + ang.cos() * dist * patch_stretch_x;
        let cy = cluster_off_y + ang.sin() * dist * patch_stretch_y;
        let lobe_ang = ang + (hc - 0.5) * 2.1;
        let q = rot2([pw[0] - cx, pw[1] - cy], -lobe_ang);

        let ex = q[0] / rx;
        let ey = q[1] / ry;
        let d_norm = (ex * ex + ey * ey).sqrt();
        let r_eff = 0.5 * (rx + ry);
        let lsdf = (d_norm - 1.0) * r_eff;

        let s_in = (1.0 - d_norm * d_norm * 0.62).clamp(0.0, 1.0);
        let l_height = lh * s_in * s_in.sqrt();

        comb_sdf = smin(comb_sdf, lsdf, 0.135);
        comb_h = smax(comb_h, l_height, 0.058);
        let w_t = (s_in * s_in).max(0.0);
        tint_acc += w_t * hd;
        tint_w += w_t;
    }

    let sdf = comb_sdf + ripple_coarse + ripple_fine;
    // Multi-octave organic bryophyte micro-tuft relief (keeps edge normals calm via keep).
    let tuft_macro = fbm2([pw[0] * 10.5 + vf * 2.9, pw[1] * 10.5 + 1.1], 1091 + v * 13);
    let tuft_mid = fbm2([pw[0] * 21.0 + vf * 4.7, pw[1] * 21.0 + 3.3], 1097 + v * 17);
    let tuft_fine = fbm2([uv[0] * 38.0 + vf * 3.1, uv[1] * 38.0 + 1.7], 1103 + v * 19);
    let fuzz_gran = noise2([uv[0] * 48.0 + vf * 5.3, uv[1] * 48.0 + 2.7], 1109 + v) - 0.5;
    let h = (comb_h
        + 0.020 * tuft_macro * keep_bump
        + 0.013 * tuft_mid * keep_bump
        + 0.006 * tuft_fine * keep_fuzz
        + 0.003 * fuzz_gran * keep_fuzz)
        .max(0.0);

    let crown = ((comb_h + 0.055 * tuft_macro) / 0.155).clamp(0.0, 1.0);
    let lobe_tint = if tint_w > 1e-4 { tint_acc / tint_w } else { 0.5 };
    let hollow = (1.0 - ss(0.0, 0.65, crown)) * (0.5 + 0.5 * tuft_macro).clamp(0.0, 1.0);

    // Deep natural matte forest moss tones (zero neon lime, zero grape outlines).
    let deep_moss = [0.028, 0.060, 0.018];
    let mid_moss = [0.056, 0.108, 0.028];
    let crown_moss = [0.094, 0.158, 0.042];
    let tip_moss = [0.118, 0.172, 0.046];

    let blend = (crown * 0.68 + lobe_tint * 0.16 + n_soft * 0.22 + tuft_mid * 0.14).clamp(0.0, 1.0);
    let mut col = lerp3(deep_moss, mid_moss, ss(0.08, 0.52, blend));
    col = lerp3(col, crown_moss, ss(0.46, 0.88, blend));
    let tip_mask = ss(0.68, 0.98, blend) * (0.45 + 0.55 * (tuft_fine + 0.5)).clamp(0.0, 1.0);
    col = lerp3(col, tip_moss, tip_mask * 0.45 * keep_fuzz);
    let shade = (0.90 + 0.20 * n_soft + 0.10 * tuft_mid * keep_bump + 0.06 * fuzz_gran * keep_fuzz - 0.10 * hollow)
        .clamp(0.74, 1.14);
    col = [col[0] * shade, col[1] * shade, col[2] * shade];

    let rough = (0.85 + 0.080 * (1.0 - crown) + 0.022 * (1.0 - keep_bump) + 0.018 * (1.0 - keep_fuzz)).clamp(0.85, 0.97);
    let sss = (0.08 + 0.18 * crown).clamp(0.06, 0.30);
    let ao = (0.58 + 0.42 * crown - 0.08 * hollow).clamp(0.44, 1.0);

    HeightEval {
        h,
        sdf,
        albedo: clamp_rgb(col),
        rough: rough.clamp(0.04, 1.0),
        sss: sss.clamp(0.0, 1.0),
        ao: ao.clamp(0.0, 1.0),
    }
}

fn eval_kind(kind: FloraCardKind, uv: [f32; 2], variant: u32, px: f32) -> HeightEval {
    match kind {
        FloraCardKind::LeafA => eval_leaf_a(uv, variant, px),
        FloraCardKind::LeafB => eval_leaf_b(uv, variant, px),
        FloraCardKind::Flower => eval_flower(uv, variant, px),
        FloraCardKind::MossTuft => eval_moss_tuft(uv, variant, px),
    }
}

/// Evaluate an analytic botanical card at `uv` in `[-1, 1]^2` with pixel footprint `px`.
///
/// Edge alpha feathers smoothly over `px.max(0.002)`, and micro-vein/striation detail
/// finer than `px` collapses into `rough` instead of aliasing. All outputs are finite
/// and clamped to valid PBR ranges.
pub fn eval_flora(kind: FloraCardKind, uv: [f32; 2], variant: u32, px: f32) -> FloraSample {
    let safe_uv = sanitize_uv(uv);
    let safe_px = if px.is_finite() { px.max(0.002) } else { 0.002 };

    let center = eval_kind(kind, safe_uv, variant, safe_px);
    if center.sdf > (safe_px * 3.0).max(0.04) {
        return FloraSample::default();
    }

    let eps = safe_px * 0.65;
    let hx0 = eval_kind(kind, [safe_uv[0] - eps, safe_uv[1]], variant, safe_px).h;
    let hx1 = eval_kind(kind, [safe_uv[0] + eps, safe_uv[1]], variant, safe_px).h;
    let hy0 = eval_kind(kind, [safe_uv[0], safe_uv[1] - eps], variant, safe_px).h;
    let hy1 = eval_kind(kind, [safe_uv[0], safe_uv[1] + eps], variant, safe_px).h;
    let inv2e = 1.0 / (2.0 * eps);
    let raw_gx = (hx0 - hx1) * inv2e;
    let raw_gy = (hy0 - hy1) * inv2e;

    // Softly limit internal overlap slopes and blend smoothly toward (0, 0, 1) as
    // center.sdf approaches 0 and outside, eliminating black silhouette outlines.
    let g_mag = (raw_gx * raw_gx + raw_gy * raw_gy).sqrt();
    let g_soft = if g_mag > 1e-6 {
        1.0 / (1.0 + g_mag * 0.35)
    } else {
        0.0
    };
    let edge_margin = (safe_px * 3.2).max(0.042);
    let edge_fade = ss(0.0, edge_margin, -center.sdf);
    let normal = norm3([raw_gx * g_soft * edge_fade, raw_gy * g_soft * edge_fade, 1.0]);

    let feather = safe_px * 1.15;
    let alpha = (1.0 - ss(-feather, feather, center.sdf)).clamp(0.0, 1.0);

    FloraSample {
        albedo: clamp_rgb(center.albedo),
        normal,
        rough: if center.rough.is_finite() { center.rough.clamp(0.04, 1.0) } else { 0.5 },
        alpha: if alpha.is_finite() { alpha } else { 0.0 },
        height: if center.h.is_finite() { center.h } else { 0.0 },
        sss: if center.sss.is_finite() { center.sss.clamp(0.0, 1.0) } else { 0.0 },
        ao: if center.ao.is_finite() { center.ao.clamp(0.0, 1.0) } else { 1.0 },
    }
}

/// Local Z curl/cup displacement for [`build_curved_card_mesh`].
fn card_z_disp(kind: FloraCardKind, variant: u32, u: f32, v: f32) -> f32 {
    let var = variant & 3;
    let vf = var as f32;
    let side = if var & 1 == 0 { 1.0 } else { -1.0 };
    match kind {
        FloraCardKind::LeafA => {
            // Draping palmate cluster: arched from top stem down + gentle transverse cup.
            let t = ((0.65 - v) * 0.55).clamp(0.0, 1.0);
            let arch = 0.20 * (t * PI).sin() - 0.14 * t * t;
            let cup = 0.08 * u * u;
            let twist = 0.04 * side * u * v;
            arch - cup + twist
        }
        FloraCardKind::LeafB => {
            // Curled cordate vine leaf: spoon cup + tip droop + variant twist.
            let t = ((v + 1.0) * 0.5).clamp(0.0, 1.0);
            let arch = 0.14 * (t * PI).sin() - 0.18 * t * t;
            let cup = (0.11 + 0.02 * (vf * 0.7)) * (u * u);
            let twist = 0.075 * side * u * (t - 0.35);
            arch + cup + twist
        }
        FloraCardKind::Flower => {
            // Concave cupped radial blossom with gently rolled outer lip.
            let r2 = (u * u + v * v).min(2.0);
            let r = r2.sqrt();
            let bowl = 0.26 * r2 - 0.09 * ss(0.72, 1.05, r);
            let tilt = 0.05 * side * u + 0.04 * (vf - 1.5) * 0.5 * v;
            bowl + tilt
        }
        FloraCardKind::MossTuft => {
            // Soft cushion dome hugging rock or bark.
            let r2 = (u * u + v * v).min(1.4);
            0.22 * (1.0 - r2 / 1.4).max(0.0).sqrt()
        }
    }
}

/// Emit a slightly cupped/arched 3D botanical card grid (`segs` clamped to `1..=6`)
/// with unit normals and valid CCW triangle indices facing `+Z`.
pub fn build_curved_card_mesh(
    kind: FloraCardKind,
    variant: u32,
    segs: u32,
) -> (Vec<FloraVertex>, Vec<u32>) {
    let n = segs.clamp(1, 6);
    let stride = n + 1;
    let vert_count = (stride * stride) as usize;
    let tri_idx_count = (n * n * 6) as usize;

    let mut verts = Vec::with_capacity(vert_count);
    let mut indices = Vec::with_capacity(tri_idx_count);

    let eps = 0.02;
    for iy in 0..stride {
        let v = -1.0 + 2.0 * (iy as f32 / n as f32);
        for ix in 0..stride {
            let u = -1.0 + 2.0 * (ix as f32 / n as f32);
            let z = card_z_disp(kind, variant, u, v);
            let dz_du = (card_z_disp(kind, variant, u + eps, v)
                - card_z_disp(kind, variant, u - eps, v))
                / (2.0 * eps);
            let dz_dv = (card_z_disp(kind, variant, u, v + eps)
                - card_z_disp(kind, variant, u, v - eps))
                / (2.0 * eps);
            let normal = norm3([-dz_du, -dz_dv, 1.0]);
            verts.push(FloraVertex {
                pos: [u, v, z],
                uv: [u, v],
                normal,
            });
        }
    }

    for iy in 0..n {
        for ix in 0..n {
            let i00 = iy * stride + ix;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            // CCW triangles facing +Z
            indices.push(i00);
            indices.push(i10);
            indices.push(i11);
            indices.push(i00);
            indices.push(i11);
            indices.push(i01);
        }
    }

    (verts, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_finite3(v: [f32; 3]) -> bool {
        v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
    }

    #[test]
    fn finite_clamped_and_unit_normals_all_kinds_variants() {
        for &kind in &FloraCardKind::ALL {
            for variant in 0..4u32 {
                let mut inside_hits = 0usize;
                for iy in 0..17 {
                    let y = -1.0 + 2.0 * (iy as f32 / 16.0);
                    for ix in 0..17 {
                        let x = -1.0 + 2.0 * (ix as f32 / 16.0);
                        let s = eval_flora(kind, [x, y], variant, 0.008);
                        assert!(is_finite3(s.albedo));
                        assert!(is_finite3(s.normal));
                        assert!(s.rough.is_finite() && (0.04..=1.0).contains(&s.rough));
                        assert!(s.alpha.is_finite() && (0.0..=1.0).contains(&s.alpha));
                        assert!(s.height.is_finite());
                        assert!(s.sss.is_finite() && (0.0..=1.0).contains(&s.sss));
                        assert!(s.ao.is_finite() && (0.0..=1.0).contains(&s.ao));
                        for c in s.albedo {
                            assert!((0.0..=1.0).contains(&c));
                        }
                        let nlen = (s.normal[0] * s.normal[0]
                            + s.normal[1] * s.normal[1]
                            + s.normal[2] * s.normal[2])
                            .sqrt();
                        assert!((nlen - 1.0).abs() < 1e-4, "normal len {nlen}");
                        if s.alpha > 0.5 {
                            inside_hits += 1;
                        }
                    }
                }
                assert!(inside_hits >= 15, "{kind:?} v{variant} sparse coverage: {inside_hits}");
                // Outer corners should be empty alpha.
                for corner in [[-0.99, -0.99], [0.99, -0.99], [-0.99, 0.99], [0.99, 0.99]] {
                    let s = eval_flora(kind, corner, variant, 0.004);
                    assert!(s.alpha < 1e-4, "{kind:?} v{variant} corner {corner:?} alpha={}", s.alpha);
                }
            }
        }
        // Extreme/NaN inputs remain finite and clamped.
        let s = eval_flora(FloraCardKind::LeafB, [f32::NAN, f32::INFINITY], 99, f32::NAN);
        assert!(is_finite3(s.albedo) && is_finite3(s.normal) && s.rough.is_finite() && s.alpha.is_finite());
    }

    #[test]
    fn kinds_and_variants_produce_distinct_signatures() {
        let mut kind_sigs = Vec::new();
        for &kind in &FloraCardKind::ALL {
            let mut var_sigs = Vec::new();
            for variant in 0..4u32 {
                let mut sum_a = 0.0f64;
                let mut sum_g = 0.0f64;
                let mut sum_r = 0.0f64;
                for iy in 0..11 {
                    let y = -0.9 + 1.8 * (iy as f32 / 10.0);
                    for ix in 0..11 {
                        let x = -0.9 + 1.8 * (ix as f32 / 10.0);
                        let s = eval_flora(kind, [x, y], variant, 0.006);
                        sum_a += (s.alpha * (1.0 + x * 0.37 + y * 0.53)) as f64;
                        sum_g += (s.albedo[1] * s.alpha) as f64;
                        sum_r += (s.albedo[0] * s.alpha) as f64;
                    }
                }
                var_sigs.push((sum_a, sum_g, sum_r));
            }
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let diff = (var_sigs[i].0 - var_sigs[j].0).abs()
                        + (var_sigs[i].1 - var_sigs[j].1).abs()
                        + (var_sigs[i].2 - var_sigs[j].2).abs();
                    assert!(diff > 0.05, "{kind:?} variants {i} and {j} too similar: {diff}");
                }
            }
            kind_sigs.push(var_sigs[0]);
        }
        for i in 0..kind_sigs.len() {
            for j in (i + 1)..kind_sigs.len() {
                let diff = (kind_sigs[i].0 - kind_sigs[j].0).abs()
                    + (kind_sigs[i].1 - kind_sigs[j].1).abs()
                    + (kind_sigs[i].2 - kind_sigs[j].2).abs();
                assert!(diff > 0.5, "kinds {i} and {j} too similar: {diff}");
            }
        }
    }

    #[test]
    fn leaf_b_vein_contrast_collapses_into_roughness() {
        let mut rough_fine = 0.0f64;
        let mut rough_coarse = 0.0f64;
        let mut slope_fine = 0.0f64;
        let mut slope_coarse = 0.0f64;
        let mut count = 0usize;

        for iy in 0..17 {
            let y = -0.25 + 0.85 * (iy as f32 / 16.0);
            for ix in 0..17 {
                let x = -0.45 + 0.90 * (ix as f32 / 16.0);
                let sf = eval_flora(FloraCardKind::LeafB, [x, y], 0, 0.002);
                let sc = eval_flora(FloraCardKind::LeafB, [x, y], 0, 0.05);
                if sf.alpha > 0.95 && sc.alpha > 0.7 {
                    rough_fine += sf.rough as f64;
                    rough_coarse += sc.rough as f64;
                    slope_fine += (sf.normal[0] * sf.normal[0] + sf.normal[1] * sf.normal[1]).sqrt() as f64;
                    slope_coarse += (sc.normal[0] * sc.normal[0] + sc.normal[1] * sc.normal[1]).sqrt() as f64;
                    count += 1;
                }
            }
        }
        assert!(count > 30, "expected solid LeafB interior samples, got {count}");
        let mean_rf = rough_fine / count as f64;
        let mean_rc = rough_coarse / count as f64;
        let mean_sf = slope_fine / count as f64;
        let mean_sc = slope_coarse / count as f64;
        assert!(
            mean_rc > mean_rf + 0.05,
            "expected roughness increase as veins collapse: fine={mean_rf:.4}, coarse={mean_rc:.4}"
        );
        assert!(
            mean_sf > mean_sc,
            "expected sharper normal contrast at fine px: fine={mean_sf:.4}, coarse={mean_sc:.4}"
        );
    }

    #[test]
    fn curved_card_mesh_valid_indices_normals_and_clamping() {
        for &kind in &FloraCardKind::ALL {
            let (verts0, idx0) = build_curved_card_mesh(kind, 0, 0);
            assert_eq!(verts0.len(), 4);
            assert_eq!(idx0.len(), 6);

            let (verts_hi, idx_hi) = build_curved_card_mesh(kind, 3, 20);
            assert_eq!(verts_hi.len(), 49);
            assert_eq!(idx_hi.len(), 216);

            let (verts, idx) = build_curved_card_mesh(kind, 1, 3);
            assert_eq!(verts.len(), 16);
            assert_eq!(idx.len(), 54);
            let mut z_min = f32::INFINITY;
            let mut z_max = f32::NEG_INFINITY;
            for v in &verts {
                assert!(is_finite3(v.pos) && is_finite3(v.normal));
                assert!((-1.0..=1.0).contains(&v.uv[0]) && (-1.0..=1.0).contains(&v.uv[1]));
                let nlen = (v.normal[0] * v.normal[0]
                    + v.normal[1] * v.normal[1]
                    + v.normal[2] * v.normal[2])
                    .sqrt();
                assert!((nlen - 1.0).abs() < 1e-4);
                assert!(v.normal[2] > 0.2, "{kind:?} normal should face +Z: {:?}", v.normal);
                z_min = z_min.min(v.pos[2]);
                z_max = z_max.max(v.pos[2]);
            }
            assert!(z_max - z_min > 0.05, "{kind:?} card should be genuinely curved, Δz={}", z_max - z_min);
            for &i in &idx {
                assert!((i as usize) < verts.len());
            }
        }
    }

    #[test]
    fn leaf_b_has_cordate_basal_notch_below_sinus() {
        for variant in 0..4u32 {
            let vp = leaf_b_params(variant);
            let sinus_top_y = -0.20 + 0.10 * vp.lobe_depth;
            let lobe_x = 0.260 + 0.030 * vp.lobe_depth;
            // Invert curl_shift + aspect + rot so we sample right inside the cleft (just
            // beside the thin petiole stem) vs directly under the dipping rounded lobe.
            let mut y_at_x0 = -1.0f32;
            let mut y_at_lobe = 1.0f32;
            for i in 0..400 {
                let y = -0.85 + 1.0 * (i as f32 / 399.0);
                let curl = vp.curl_dir * vp.curl_amp * y * y;
                let u_sinus = rot2([0.095 * vp.aspect + curl, y], -vp.rot);
                let s0 = eval_flora(FloraCardKind::LeafB, u_sinus, variant, 0.004);
                if y_at_x0 < -0.99 && s0.alpha > 0.5 {
                    y_at_x0 = y;
                }
                let u_lobe = rot2([lobe_x * vp.aspect + curl, y], -vp.rot);
                let sl = eval_flora(FloraCardKind::LeafB, u_lobe, variant, 0.004);
                if sl.alpha > 0.5 && y < y_at_lobe {
                    y_at_lobe = y;
                }
            }
            // Basal cleft beside the thin petiole must sit cleanly ABOVE the dipping twin lobes.
            assert!(
                y_at_x0 > y_at_lobe + 0.12,
                "LeafB v{variant} inverted/flat heart base: y_at_x0={y_at_x0:.3}, y_at_lobe={y_at_lobe:.3}, sinus_top={sinus_top_y:.3}"
            );
            // Also verify direct pure-blade sinus (x = 0) vs lobe tips on the exact cordate SDF.
            let pure_blade_y = |x_in: f32| -> f32 {
                let mut best = 1.0f32;
                for i in 0..500 {
                    let y = -0.90 + 1.20 * (i as f32 / 499.0);
                    let lx_c = 0.260 + 0.030 * vp.lobe_depth;
                    let ly_c = -0.250 - 0.145 * vp.lobe_depth;
                    let lrx = 0.268 + 0.030 * vp.lobe_depth;
                    let lry = 0.235 + 0.275 * vp.lobe_depth;
                    let q_lobe = rot2([x_in.abs() - lx_c, y - ly_c], 0.19);
                    let ld = ((q_lobe[0] / lrx).powi(2) + (q_lobe[1] / lry).powi(2)).sqrt();
                    let lobes_sdf = (ld - 1.0) * (0.5 * (lrx + lry));
                    let t_body = (y + 0.30) / 1.08;
                    let tc_body = t_body.clamp(0.0, 1.0);
                    let hw = 0.49
                        * (1.0 - tc_body).max(0.0).powf(0.76)
                        * (0.62 + 0.56 * (PI * tc_body.max(1e-5).powf(0.45)).sin())
                        * (1.0 + 0.042 * (tc_body * 14.0 + vp.warp_seed).sin() * (PI * tc_body).sin());
                    let dy_b = if t_body < 0.0 { -t_body * 1.08 } else if t_body > 1.0 { (t_body - 1.0) * 1.08 } else { 0.0 };
                    let mut main_sdf = x_in.abs() - hw;
                    if dy_b > 0.0 {
                        main_sdf = ((x_in.abs() - hw).max(0.0)).hypot(dy_b);
                    }
                    let raw = smin(main_sdf, lobes_sdf, 0.055);
                    let st = ((sinus_top_y - y) / 0.54).clamp(0.0, 1.0);
                    let sw = 0.024 + (0.145 + 0.145 * vp.lobe_depth) * st.powf(0.85);
                    let sdx = x_in.abs() - sw;
                    let sdy = y - sinus_top_y;
                    let ssdf = sdx.max(0.0).hypot(sdy.max(0.0)) + sdx.max(sdy).min(0.0);
                    if smax(raw, -ssdf, 0.032) <= 0.0 && y < best {
                        best = y;
                    }
                }
                best
            };
            let y0_sdf = pure_blade_y(0.0);
            let yl_sdf = pure_blade_y(lobe_x);
            assert!(
                y0_sdf > yl_sdf + 0.24,
                "LeafB v{variant} pure SDF basal cleft failed: y0={y0_sdf:.3}, y_lobe={yl_sdf:.3}"
            );
        }
    }

    #[test]
    fn moss_tuft_edge_normals_and_roughness_range() {
        let mut min_edge_nz = 1.0f32;
        for variant in 0..4u32 {
            for iy in 0..41 {
                let y = -1.0 + 2.0 * (iy as f32 / 40.0);
                for ix in 0..41 {
                    let x = -1.0 + 2.0 * (ix as f32 / 40.0);
                    let s = eval_flora(FloraCardKind::MossTuft, [x, y], variant, 0.008);
                    if s.alpha > 0.02 && s.alpha < 0.90 {
                        min_edge_nz = min_edge_nz.min(s.normal[2]);
                    }
                    if s.alpha > 0.1 {
                        assert!(
                            (0.85..=0.97).contains(&s.rough),
                            "MossTuft v{variant} rough out of range: {}",
                            s.rough
                        );
                    }
                }
            }
        }
        assert!(
            min_edge_nz >= 0.90,
            "MossTuft edge normal z too low (black halo risk): {min_edge_nz:.4}"
        );
    }

    #[test]
    fn transparent_early_out_returns_default_safe_sample() {
        for &kind in &FloraCardKind::ALL {
            let s = eval_flora(kind, [0.98, 0.98], 0, 0.004);
            assert_eq!(s, FloraSample::default());
        }
    }

    #[test]
    fn wgsl_is_zero_binding_and_has_entrypoint() {
        assert!(JUNGLE_FLORA_WGSL.contains("fn jf_eval_flora("));
        assert!(JUNGLE_FLORA_WGSL.contains("struct JfFloraSample"));
        assert!(!JUNGLE_FLORA_WGSL.contains("@group"));
        assert!(!JUNGLE_FLORA_WGSL.contains("@binding"));
        assert!(!JUNGLE_FLORA_WGSL.contains("var<uniform>"));
        assert!(!JUNGLE_FLORA_WGSL.contains("var<storage>"));
        assert!(!JUNGLE_FLORA_WGSL.contains("texture_"));
    }
}
