// SPDX-License-Identifier: MPL-2.0
//! Decoupled "Height-Softened" Jungle Rock Face surface evaluator.
//!
//! Pure-Rust, zero-dependency twin of `src/shaders/jungle_rock.wgsl` (`jr_` prefix).
//! Inspired by layered cliff-face breakdown workflows, upgraded into a continuous,
//! resolution-invariant wet dark volcanic-slate cliff field with jagged tectonic
//! cleavage, live `wetness` runoff streaks, tucked burnt-umber sediment, and
//! feathered clumpy dark-forest moss.
//!
//! Coordinate convention:
//! - `p_xz[0]` = horizontal distance along the cliff face (metres).
//! - `p_xz[1]` = vertical elevation up the cliff face toward the sky (metres).
//! - Outward cliff face normal points toward `+Z` (`[0.0, 0.0, 1.0]`).

use crate::holo::{dot3, hash3, lerp3, norm3, ss, three_f32, unit_f32, HoloSample};

/// Zero-binding WGSL shader source matching this module bit-for-algorithm.
pub const JUNGLE_ROCK_WGSL: &str = include_str!("shaders/jungle_rock.wgsl");

/// Enable base fractured volcanic/slate cliff rock albedo.
pub const LAYER_BASE_ROCK: u32 = 1 << 0;
/// Enable burnt-umber / rust-ochre mineral/clay crevice sediment.
pub const LAYER_SEDIMENT: u32 = 1 << 1;
/// Enable live wetness darkening, vertical runoff streaks, and wet specular sheen.
pub const LAYER_WET_RUNOFF: u32 = 1 << 2;
/// Enable feathered clumpy forest moss on upward-facing ledges with burn-height breakup.
pub const LAYER_MOSS: u32 = 1 << 3;
/// Enable all jungle rock surface layers.
pub const LAYER_ALL: u32 = 0x0f;

const TAU: f32 = 6.283_185_31;
const COORD_WRAP_LIM: f32 = 1.0e5;
const COORD_HARD_LIM: f32 = 1.0e10;
const COORD_WRAP_PERIOD: f32 = 4096.0;
const COORD_WRAP_HALF: f32 = 2048.0;

/// Tunable parameters for the decoupled jungle rock cliff evaluator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JungleRockParams {
    /// Deterministic world seed.
    pub seed: u32,
    /// Live soak/dry factor in `[0.0, 1.0]`.
    pub wetness: f32,
    /// Moss coverage drive in `[0.0, 1.0]`.
    pub moss_cover: f32,
    /// Burnt-umber crevice sediment intensity in `[0.0, 1.0]`.
    pub sediment: f32,
    /// Diagonal tectonic strata tilt in radians (`0.38` ≈ 22°).
    pub strata_tilt_rad: f32,
    /// Macro rock strata relief depth in metres.
    pub relief_m: f32,
    /// Active surface layer bitflags (`LAYER_*`).
    pub layer_mask: u32,
}

impl Default for JungleRockParams {
    fn default() -> Self {
        Self {
            seed: 1337,
            wetness: 0.45,
            moss_cover: 0.62,
            sediment: 0.55,
            strata_tilt_rad: 0.38,
            relief_m: 0.16,
            layer_mask: LAYER_ALL,
        }
    }
}

/// Full decoupled evaluation result for one cliff-face sample point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JungleRockSample {
    /// Shared holographic PBR contract sample.
    pub holo: HoloSample,
    /// Decoupled "Height-Softened" macro strata height ONLY (zero moss/sediment/wetness spikes).
    pub base_height: f32,
    /// Unit normal of the base fractured strata (used for ledge/underhang detection).
    pub base_normal: [f32; 3],
    /// Ambient cavity occlusion in `[0, 1]` (`0` = deep tight crack, `1` = exposed ridge).
    pub crevice_ao: f32,
    /// Ecological moisture in `[0, 1]` (wetness, runoff channels, shelter, crevice retention).
    pub moisture: f32,
    /// Burnt-umber mineral/clay sediment mask in `[0, 1]`.
    pub sediment_mask: f32,
    /// Moss coverage mask in `[0, 1]` (zero on downward-facing overhangs).
    pub moss_mask: f32,
    /// Bedding plane hardness/tone variation in `[0, 1]`.
    pub strata_band: f32,
}

#[derive(Debug, Clone, Copy)]
struct VoronoiHit {
    edge_dist: f32,
    mr_x: f32,
    mr_y: f32,
    cell_x: i32,
    cell_y: i32,
}

#[derive(Debug, Clone, Copy)]
struct RockCore {
    full_core: f32,
    ao_core: f32,
    strata_band: f32,
    crack1: f32,
    crack2: f32,
    crack3: f32,
    edge_sdf: f32,
    cell_hash: f32,
    plate_tint: f32,
    seam: f32,
}

#[derive(Debug, Clone, Copy)]
struct BaseEval {
    height: f32,
    ao_core: f32,
    full_core: f32,
    q_w: [f32; 2],
    q_j: [f32; 2],
    wy: f32,
    jy: f32,
    ct: f32,
    st: f32,
    thick_mod: f32,
    cw_noise: f32,
    strata_band: f32,
    crack1: f32,
    crack2: f32,
    crack3: f32,
    edge_sdf: f32,
    cell_hash: f32,
    plate_tint: f32,
    seam: f32,
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if !v.is_finite() {
        return fallback;
    }
    v.clamp(lo, hi)
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() || a.abs() > COORD_HARD_LIM {
        return 0.38;
    }
    let r = a - (a / TAU).floor() * TAU;
    clamp_finite(r, 0.0, TAU, 0.38)
}

#[inline]
fn wrap_coord(v: f32) -> f32 {
    if !v.is_finite() || v.abs() > COORD_HARD_LIM {
        return 0.0;
    }
    if v.abs() > COORD_WRAP_LIM {
        let q = (v / COORD_WRAP_PERIOD).floor();
        let r = (v - q * COORD_WRAP_PERIOD) - COORD_WRAP_HALF;
        return clamp_finite(r, -COORD_WRAP_HALF, COORD_WRAP_HALF, 0.0);
    }
    v
}

#[inline]
fn wrap2(p: [f32; 2]) -> [f32; 2] {
    [wrap_coord(p[0]), wrap_coord(p[1])]
}

#[inline]
fn keep(w: f32, px: f32) -> f32 {
    ss(1.0, 3.0, w / px.max(1e-7))
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn rot2(p: [f32; 2], c: f32, s: f32) -> [f32; 2] {
    [p[0] * c - p[1] * s, p[0] * s + p[1] * c]
}

#[inline]
fn safe_norm3(v: [f32; 3]) -> [f32; 3] {
    let len_sq = dot3(v, v);
    if !len_sq.is_finite() || len_sq < 1e-12 {
        return [0.0, 0.0, 1.0];
    }
    norm3(v)
}

#[inline]
fn vnoise(p: [f32; 2], seed: i32) -> f32 {
    let fx = p[0].floor();
    let fy = p[1].floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let ux = p[0] - fx;
    let uy = p[1] - fy;
    let sx = ux * ux * (3.0 - 2.0 * ux);
    let sy = uy * uy * (3.0 - 2.0 * uy);

    let h00 = unit_f32(hash3(ix, iy, seed));
    let h10 = unit_f32(hash3(ix.wrapping_add(1), iy, seed));
    let h01 = unit_f32(hash3(ix, iy.wrapping_add(1), seed));
    let h11 = unit_f32(hash3(ix.wrapping_add(1), iy.wrapping_add(1), seed));

    let a = h00 + (h10 - h00) * sx;
    let b = h01 + (h11 - h01) * sx;
    a + (b - a) * sy
}

#[inline]
fn fbm2(p: [f32; 2], seed: i32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm_acc = 0.0f32;
    let mut q = p;
    for i in 0..2 {
        acc += amp * vnoise(q, seed.wrapping_add(i * 31));
        norm_acc += amp;
        q = [
            (q[0] * 0.80 - q[1] * 0.60) * 2.09 + 11.3,
            (q[0] * 0.60 + q[1] * 0.80) * 2.09 + 7.1,
        ];
        amp *= 0.5;
    }
    acc / norm_acc
}

#[inline]
fn fbm3(p: [f32; 2], seed: i32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm_acc = 0.0f32;
    let mut q = p;
    for i in 0..3 {
        acc += amp * vnoise(q, seed.wrapping_add(i * 31));
        norm_acc += amp;
        q = [
            (q[0] * 0.80 - q[1] * 0.60) * 2.09 + 11.3,
            (q[0] * 0.60 + q[1] * 0.80) * 2.09 + 7.1,
        ];
        amp *= 0.5;
    }
    acc / norm_acc
}

#[inline]
fn fbm4(p: [f32; 2], seed: i32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm_acc = 0.0f32;
    let mut q = p;
    for i in 0..4 {
        acc += amp * vnoise(q, seed.wrapping_add(i * 31));
        norm_acc += amp;
        q = [
            (q[0] * 0.80 - q[1] * 0.60) * 2.09 + 11.3,
            (q[0] * 0.60 + q[1] * 0.80) * 2.09 + 7.1,
        ];
        amp *= 0.5;
    }
    acc / norm_acc
}

/// 2-octave rotated ridge noise in `[0, 1]` for lean angular detail.
#[inline]
fn rfbm2(p: [f32; 2], seed: i32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm_acc = 0.0f32;
    let mut q = p;
    for i in 0..2 {
        let n = vnoise(q, seed.wrapping_add(i * 43));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        acc += amp * r * r;
        norm_acc += amp;
        q = [
            (q[0] * 0.76 - q[1] * 0.65) * 2.13 + 5.7,
            (q[0] * 0.65 + q[1] * 0.76) * 2.13 + 13.9,
        ];
        amp *= 0.52;
    }
    acc / norm_acc
}

/// 3-octave rotated ridge noise in `[0, 1]` for craggy rock facets and moss tufts.
#[inline]
fn rfbm3(p: [f32; 2], seed: i32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm_acc = 0.0f32;
    let mut q = p;
    for i in 0..3 {
        let n = vnoise(q, seed.wrapping_add(i * 43));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        acc += amp * r * r;
        norm_acc += amp;
        q = [
            (q[0] * 0.76 - q[1] * 0.65) * 2.13 + 5.7,
            (q[0] * 0.65 + q[1] * 0.76) * 2.13 + 13.9,
        ];
        amp *= 0.52;
    }
    acc / norm_acc
}

/// 4-octave rotated ridge noise in `[0, 1]` for craggy angular rock fracture planes.
#[inline]
fn rfbm4(p: [f32; 2], seed: i32) -> f32 {
    let mut acc = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm_acc = 0.0f32;
    let mut q = p;
    for i in 0..4 {
        let n = vnoise(q, seed.wrapping_add(i * 43));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        acc += amp * r * r;
        norm_acc += amp;
        q = [
            (q[0] * 0.76 - q[1] * 0.65) * 2.13 + 5.7,
            (q[0] * 0.65 + q[1] * 0.76) * 2.13 + 13.9,
        ];
        amp *= 0.52;
    }
    acc / norm_acc
}

/// Fast single-pass 3x3 cellular F1 distance for moss tuft clumps and rock pitting.
#[inline]
fn vor_f1(p: [f32; 2], seed: i32, jitter: f32) -> f32 {
    let fx = p[0].floor();
    let fy = p[1].floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let ux = p[0] - fx;
    let uy = p[1] - fy;

    let mut d1 = 100.0f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = ix.wrapping_add(ox);
            let cy = iy.wrapping_add(oy);
            let h = three_f32(hash3(cx, cy, seed));
            let rx = ox as f32 + 0.5 + (h[0] - 0.5) * jitter - ux;
            let ry = oy as f32 + 0.5 + (h[1] - 0.5) * jitter - uy;
            let d = rx * rx + ry * ry;
            if d < d1 {
                d1 = d;
            }
        }
    }
    d1.max(0.0).sqrt().min(1.5)
}

fn voronoi(p: [f32; 2], seed: i32, jitter: f32) -> VoronoiHit {
    let fx = p[0].floor();
    let fy = p[1].floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let ux = p[0] - fx;
    let uy = p[1] - fy;

    let mut d1 = 100.0f32;
    let mut mr_x = 0.0f32;
    let mut mr_y = 0.0f32;
    let mut best_cx = ix;
    let mut best_cy = iy;

    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = ix.wrapping_add(ox);
            let cy = iy.wrapping_add(oy);
            let h = three_f32(hash3(cx, cy, seed));
            let rx = ox as f32 + 0.5 + (h[0] - 0.5) * jitter - ux;
            let ry = oy as f32 + 0.5 + (h[1] - 0.5) * jitter - uy;
            let d = rx * rx + ry * ry;
            if d < d1 {
                d1 = d;
                mr_x = rx;
                mr_y = ry;
                best_cx = cx;
                best_cy = cy;
            }
        }
    }

    let mut edge_d = 100.0f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = ix.wrapping_add(ox);
            let cy = iy.wrapping_add(oy);
            if cx == best_cx && cy == best_cy {
                continue;
            }
            let h = three_f32(hash3(cx, cy, seed));
            let rx = ox as f32 + 0.5 + (h[0] - 0.5) * jitter - ux;
            let ry = oy as f32 + 0.5 + (h[1] - 0.5) * jitter - uy;
            let dx = rx - mr_x;
            let dy = ry - mr_y;
            let dl = (dx * dx + dy * dy).sqrt();
            if dl > 1e-5 {
                let mid_x = 0.5 * (mr_x + rx);
                let mid_y = 0.5 * (mr_y + ry);
                let proj = (mid_x * dx + mid_y * dy) / dl;
                edge_d = edge_d.min(proj);
            }
        }
    }

    VoronoiHit {
        edge_dist: edge_d.max(0.0),
        mr_x,
        mr_y,
        cell_x: best_cx,
        cell_y: best_cy,
    }
}

/// Asymmetric stepped slate bedding shelf wave in `[0, 1]`:
/// - `0.00..0.14`: crisp overhang underside rising sharply (`dh/dy > 0` → `normal.y < 0`).
/// - `0.14..0.55`: angular sheer slate slab face.
/// - `0.55..0.95`: upward-facing stepped mossy shelf sloping back (`dh/dy < 0` → `normal.y > 0`).
#[inline]
fn shelf_wave(phase: f32) -> f32 {
    let f = phase - phase.floor();
    let rise = ss(0.0, 0.14, f);
    let fall = 1.0 - ss(0.55, 0.95, f);
    rise * fall
}

/// Shared cleavage-fracture & strata topology core evaluated in warped bedding space.
/// When `include_v3` is `false` (used by macro AO taps), skips tertiary micro-chip Voronoi.
fn eval_rock_core(
    q_w: [f32; 2],
    q_j: [f32; 2],
    wx: f32,
    wy: f32,
    jy: f32,
    thick_mod: f32,
    cw_noise: f32,
    s_base: i32,
    include_v3: bool,
) -> RockCore {
    // Primary tectonic fault blocks (elongated parallel to diagonal bedding).
    let v1 = voronoi([q_j[0] * 0.92, q_j[1] * 1.48], s_base.wrapping_add(307), 0.90);
    let c1_h = three_f32(hash3(v1.cell_x, v1.cell_y, s_base.wrapping_add(409)));
    let fault_shift = (c1_h[2] - 0.5) * 0.42;

    // Secondary angular cleavage fractures (rotated ~17° off bedding to break grid symmetry).
    let q2 = rot2(q_j, 0.956, 0.292);
    let v2 = voronoi(
        [q2[0] * 2.15 + c1_h[0] * 3.7, q2[1] * 2.85 + c1_h[1] * 3.7],
        s_base.wrapping_add(503),
        0.88,
    );
    let c2_h = three_f32(hash3(v2.cell_x, v2.cell_y, s_base.wrapping_add(613)));

    // Tertiary tight slate chip fractures (skipped for macro AO taps).
    let mut crack3 = 0.0f32;
    let mut edge_sdf = (v1.edge_dist * 0.72).min(v2.edge_dist * 0.38);
    if include_v3 {
        let q3 = rot2(q_j, 0.940, -0.342);
        let v3 = voronoi(
            [q3[0] * 4.30 + c2_h[0] * 2.3, q3[1] * 5.20 + c2_h[1] * 2.3],
            s_base.wrapping_add(677),
            0.86,
        );
        crack3 = (1.0 - ss(0.0015, 0.018, v3.edge_dist)) * 0.38 * cw_noise;
        edge_sdf = edge_sdf.min(v3.edge_dist * 0.22);
    }

    // Variable-thickness diagonal bedding strata shifted across fault blocks.
    let s_major = q_w[1] * 1.38 + thick_mod + fault_shift + jy * 0.95;
    let s_minor = q_w[1] * 3.05 + fault_shift * 0.65 + wy * 0.85 + jy * 1.35;
    let shelf_major = shelf_wave(s_major);
    let shelf_minor = shelf_wave(s_minor);
    let bed_var = 0.5 + 0.5 * (s_major * TAU * 0.5 + wx * 2.4).sin();

    let strata_h = shelf_major * 0.64 + shelf_minor * 0.24 + bed_var * 0.12;
    let strata_band = (shelf_major * 0.62 + shelf_minor * 0.18 + bed_var * 0.20).clamp(0.0, 1.0);
    let seam = ss(0.11, 0.012, ((s_major - s_major.floor()) - 0.04).abs());

    // Narrow, pinched, variable-width fissures (avoid wide uniform pillow frames).
    let cw1 = mix(0.007, 0.038, cw_noise);
    let crack1 = 1.0 - ss(0.002, cw1, v1.edge_dist);
    let lip1 = ss(0.002, cw1 * 1.65, v1.edge_dist);

    let sec_weight = 0.35 + 0.65 * ss(0.25, 0.85, c1_h[2] * 0.7 + cw_noise * 0.3);
    let cw2 = mix(0.006, 0.028, cw_noise);
    let crack2 = (1.0 - ss(0.002, cw2, v2.edge_dist)) * sec_weight;

    // Flat-faceted angular cleavage planes (zero multiplicative dome/pillow inflation).
    let lx1 = (-v1.mr_x).clamp(-0.7, 0.7);
    let ly1 = (-v1.mr_y).clamp(-0.7, 0.7);
    let lx2 = (-v2.mr_x).clamp(-0.6, 0.6);
    let block_step = (c1_h[0] - 0.5) * 0.34;
    let plane_tilt = ((c1_h[1] - 0.5) * 0.20) * lx1 + ((c1_h[2] - 0.5) * 0.14) * ly1;
    let chip_step = (c2_h[1] - 0.5) * 0.13;
    let chip_tilt = ((c2_h[0] - 0.5) * 0.10) * lx2;

    let ao_core = strata_h * 0.66
        + block_step
        + plane_tilt
        + chip_step
        + chip_tilt
        - (1.0 - lip1) * 0.08
        - crack1 * 0.24
        - crack2 * 0.12
        - seam * 0.11;
    let full_core = ao_core - crack3 * 0.045;

    RockCore {
        full_core,
        ao_core,
        strata_band,
        crack1: crack1.clamp(0.0, 1.0),
        crack2: crack2.clamp(0.0, 1.0),
        crack3: crack3.clamp(0.0, 1.0),
        edge_sdf,
        cell_hash: c1_h[0] * 0.55 + c2_h[2] * 0.45,
        plate_tint: c1_h[1],
        seam,
    }
}

/// Pure macro height & angular cleavage fracture evaluation.
/// Strictly decoupled: never reads `wetness`, `moss_cover`, `sediment`, or `layer_mask`.
fn eval_base_fields(p_raw: [f32; 2], params: &JungleRockParams) -> BaseEval {
    let p = wrap2(p_raw);
    let s_base = (params.seed & 0x00ff_ffff) as i32;
    let tilt = wrap_angle(params.strata_tilt_rad);
    let relief = clamp_finite(params.relief_m, 0.0, 2.0, 0.16);

    let (st, ct) = tilt.sin_cos();
    let q = rot2(p, ct, st);

    // Full jagged multi-octave domain warp at center (4 octaves fBM + 4 octaves ridge noise).
    let wx = (fbm4([q[0] * 0.72 + 3.7, q[1] * 0.72 + 9.2], s_base.wrapping_add(101)) - 0.5) * 0.34
        + (rfbm4([q[0] * 1.65 + 14.1, q[1] * 1.65 + 2.8], s_base.wrapping_add(211)) - 0.5) * 0.20;
    let wy = (fbm4([q[0] * 0.72 + 19.3, q[1] * 0.72 + 4.7], s_base.wrapping_add(137)) - 0.5) * 0.26
        + (rfbm4([q[0] * 1.65 + 6.2, q[1] * 1.65 + 17.5], s_base.wrapping_add(251)) - 0.5) * 0.16;
    let q_w = [q[0] + wx, q[1] + wy];

    // Sharper fracture-edge warp breaks smooth bowed Voronoi lines into craggy slate edges.
    let jx = (rfbm4([q_w[0] * 3.4 + 2.3, q_w[1] * 3.4 + 8.9], s_base.wrapping_add(283)) - 0.5) * 0.11;
    let jy = (rfbm4([q_w[0] * 3.4 + 11.7, q_w[1] * 3.4 + 1.4], s_base.wrapping_add(293)) - 0.5) * 0.095;
    let q_j = [q_w[0] + jx, q_w[1] + jy];

    // Low-frequency bedding thickness & crack-width modulators (2 octaves suffice).
    let thick_mod = 0.22
        * (fbm2(
            [q_w[0] * 0.35 + 8.1, q_w[1] * 0.55 + 3.4],
            s_base.wrapping_add(709),
        ) - 0.5);
    let cw_noise = fbm2([q_j[0] * 2.6 + 5.5, q_j[1] * 2.6 + 13.2], s_base.wrapping_add(733));

    let core = eval_rock_core(q_w, q_j, wx, wy, jy, thick_mod, cw_noise, s_base, true);
    let crag_ridge = (rfbm3(
        [q_w[0] * 2.2 + 4.1, q_w[1] * 2.2 + 11.8],
        s_base.wrapping_add(761),
    ) - 0.5)
        * 0.18;
    let broad_roll = (fbm2(
        [q[0] * 0.45 + 5.3, q[1] * 0.45 + 1.9],
        s_base.wrapping_add(701),
    ) - 0.5)
        * 0.20;

    BaseEval {
        height: (core.full_core + broad_roll + crag_ridge) * relief,
        ao_core: core.ao_core * relief,
        full_core: core.full_core * relief,
        q_w,
        q_j,
        wy,
        jy,
        ct,
        st,
        thick_mod,
        cw_noise,
        strata_band: core.strata_band,
        crack1: core.crack1,
        crack2: core.crack2,
        crack3: core.crack3,
        edge_sdf: core.edge_sdf,
        cell_hash: core.cell_hash,
        plate_tint: core.plate_tint,
        seam: core.seam,
    }
}

/// Evaluate only the decoupled "Height-Softened" macro strata height (metres).
///
/// Guaranteed invariant to `LAYER_MOSS`, `LAYER_SEDIMENT`, `LAYER_WET_RUNOFF`,
/// `wetness`, `moss_cover`, and `sediment`.
pub fn eval_base_height(p_xz: [f32; 2], params: &JungleRockParams) -> f32 {
    eval_base_fields(p_xz, params).height
}

/// Lean primary-crack drainage tap (2-octave warp + primary Voronoi fault only).
fn eval_drain_crack(p_raw: [f32; 2], ct: f32, st: f32, s_base: i32) -> f32 {
    let p = wrap2(p_raw);
    let q = rot2(p, ct, st);
    let wx = (fbm2([q[0] * 0.72 + 3.7, q[1] * 0.72 + 9.2], s_base.wrapping_add(101)) - 0.5) * 0.34
        + (rfbm2([q[0] * 1.65 + 14.1, q[1] * 1.65 + 2.8], s_base.wrapping_add(211)) - 0.5) * 0.20;
    let wy = (fbm2([q[0] * 0.72 + 19.3, q[1] * 0.72 + 4.7], s_base.wrapping_add(137)) - 0.5) * 0.26
        + (rfbm2([q[0] * 1.65 + 6.2, q[1] * 1.65 + 17.5], s_base.wrapping_add(251)) - 0.5) * 0.16;
    let v1 = voronoi([(q[0] + wx) * 0.92, (q[1] + wy) * 1.48], s_base.wrapping_add(307), 0.90);
    1.0 - ss(0.002, 0.026, v1.edge_dist)
}

fn crack_drainage(p: [f32; 2], ct: f32, st: f32, s_base: i32) -> f32 {
    let c_up1 = eval_drain_crack([p[0], p[1] + 0.22], ct, st, s_base);
    let c_up2 = eval_drain_crack([p[0], p[1] + 0.52], ct, st, s_base);
    (c_up1 * 0.65 + c_up2 * 0.45).clamp(0.0, 1.0)
}

/// Evaluate the full decoupled jungle rock cliff sample at `p_xz` (metres) and pixel width `px` (metres).
pub fn eval_jungle_rock(p_xz: [f32; 2], px_raw: f32, params: &JungleRockParams) -> JungleRockSample {
    let p = wrap2(p_xz);
    let px = clamp_finite(px_raw, 1e-5, 100.0, 0.002);
    let wetness = clamp_finite(params.wetness, 0.0, 1.0, 0.45);
    let moss_cover = clamp_finite(params.moss_cover, 0.0, 1.0, 0.62);
    let sediment_amt = clamp_finite(params.sediment, 0.0, 1.0, 0.55);
    let relief = clamp_finite(params.relief_m, 0.0, 2.0, 0.16);
    let mask = params.layer_mask;
    let s_base = (params.seed & 0x00ff_ffff) as i32;

    let has_base = (mask & LAYER_BASE_ROCK) != 0;
    let has_sediment = (mask & LAYER_SEDIMENT) != 0;
    let has_wet = (mask & LAYER_WET_RUNOFF) != 0;
    let has_moss = (mask & LAYER_MOSS) != 0;

    // 1. Decoupled base macro strata height & normal (reusing center warp for 2 FD taps).
    let base_c = eval_base_fields(p, params);
    let eps = 0.012f32;
    let dq_x = [base_c.ct * eps, base_c.st * eps];
    let dq_y = [-base_c.st * eps, base_c.ct * eps];
    let wx_c = base_c.q_w[0] - (p[0] * base_c.ct - p[1] * base_c.st);
    let h_xp = eval_rock_core(
        [base_c.q_w[0] + dq_x[0], base_c.q_w[1] + dq_x[1]],
        [base_c.q_j[0] + dq_x[0], base_c.q_j[1] + dq_x[1]],
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        true,
    )
    .full_core
        * relief;
    let h_yp = eval_rock_core(
        [base_c.q_w[0] + dq_y[0], base_c.q_w[1] + dq_y[1]],
        [base_c.q_j[0] + dq_y[0], base_c.q_j[1] + dq_y[1]],
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        true,
    )
    .full_core
        * relief;
    let dh_dx = (h_xp - base_c.full_core) / eps;
    let dh_dy = (h_yp - base_c.full_core) / eps;
    let base_normal = safe_norm3([-dh_dx, -dh_dy, 1.0]);

    // 2. Tight macro cavity AO via 3-tap equilateral Laplacian reusing center warp (no v3).
    let r_ao = 0.075f32;
    let ao_0 = eval_rock_core(
        [base_c.q_w[0] + r_ao, base_c.q_w[1]],
        [base_c.q_j[0] + r_ao, base_c.q_j[1]],
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        false,
    )
    .ao_core;
    let ao_dx = -0.5 * r_ao;
    let ao_dy = 0.866_025_4 * r_ao;
    let ao_1 = eval_rock_core(
        [base_c.q_w[0] + ao_dx, base_c.q_w[1] + ao_dy],
        [base_c.q_j[0] + ao_dx, base_c.q_j[1] + ao_dy],
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        false,
    )
    .ao_core;
    let ao_2 = eval_rock_core(
        [base_c.q_w[0] + ao_dx, base_c.q_w[1] - ao_dy],
        [base_c.q_j[0] + ao_dx, base_c.q_j[1] - ao_dy],
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        false,
    )
    .ao_core;
    let h_avg = ((ao_0 + ao_1 + ao_2) * (1.0 / 3.0)) * relief;
    let relief_norm = relief.max(0.02);
    let curvature = (base_c.ao_core - h_avg) / (relief_norm * 0.14);
    let cavity = ss(-0.85, 0.55, curvature);
    let crack_occ = 1.0
        - (base_c.crack1 * 0.92)
            .max(base_c.crack2 * 0.72)
            .max(base_c.crack3 * 0.42);
    let seam_occ = 1.0 - base_c.seam * 0.44;
    let sky_occ = 0.74 + 0.26 * ss(-0.65, 0.65, base_normal[1]);
    let crevice_ao = clamp_finite(
        crack_occ * (0.40 + 0.60 * cavity) * seam_occ * sky_occ,
        0.0,
        1.0,
        1.0,
    );
    let crevice_factor = 1.0 - crevice_ao;

    // 3. Narrow vertical water-erosion streaks & downward crack drainage.
    let streak_warp = fbm2([p[0] * 1.35 + 4.2, p[1] * 1.35 + 8.7], s_base.wrapping_add(809)) - 0.5;
    let streak_n1 = fbm3([p[0] * 5.6 + streak_warp * 1.25, p[1] * 0.38], s_base.wrapping_add(907));
    let streak_n2 = fbm3([p[0] * 12.8 + streak_warp * 1.9, p[1] * 0.72], s_base.wrapping_add(971));
    let drain_up = if has_wet || has_sediment || has_moss {
        crack_drainage(p, base_c.ct, base_c.st, s_base)
    } else {
        0.0
    };
    let runoff_raw = ((streak_n1 * 0.60 + streak_n2 * 0.40) * 0.80 + drain_up * 0.66).clamp(0.0, 1.0);
    let runoff_ch = ss(0.38, 0.84, runoff_raw);

    // Overhang shelter reduces direct rain hit on exposed faces while tight crevices retain seepage.
    let shelter = 1.0 - 0.56 * ss(-0.08, -0.52, base_normal[1]) * (1.0 - crevice_factor * 0.65);
    let retention = crevice_factor * 0.56 + runoff_ch * 0.44;
    let raw_moist = (wetness * (0.64 * shelter + 0.36 * retention)
        + wetness * wetness * 0.30 * shelter
        + (0.12 * crevice_factor + 0.10 * runoff_ch) * wetness.sqrt())
    .clamp(0.0, 1.0);
    let moisture = if has_wet { raw_moist } else { 0.0 };

    // 4. Tightly tucked burnt-umber / rust-ochre crevice sediment (never washes exposed slabs).
    let mut sed_noise = 0.0f32;
    let mut sed_detail = 0.0f32;
    let mut sediment_mask = 0.0f32;
    if has_sediment && sediment_amt > 0.0 {
        sed_noise = fbm3([p[0] * 4.8 + 2.1, p[1] * 4.8 + 6.4], s_base.wrapping_add(1103));
        sed_detail = rfbm2([p[0] * 11.5 + 7.2, p[1] * 11.5 + 3.1], s_base.wrapping_add(1151));
        let under_pocket = ss(-0.08, -0.45, base_normal[1]) * 0.28 * crevice_factor;
        let streak_silt = runoff_ch * crevice_factor * 0.40;
        let sed_pocket = crevice_factor * 0.88
            + base_c.crack1 * 0.62
            + base_c.crack2 * 0.42
            + base_c.seam * 0.48
            + under_pocket
            + streak_silt * 1.15;
        let raw_sed =
            ss(0.38, 0.72, sed_pocket * (0.58 + 0.46 * sed_noise + 0.28 * sed_detail)) * sediment_amt;
        sediment_mask = raw_sed.clamp(0.0, 1.0);
    }

    // 5. Feathered clumpy dark-forest moss + Moss Burn Height edge breakup (zero Voronoi cells).
    // Strictly zero moss on downward-facing overhangs (base_normal[1] <= -0.02).
    let up_mask = ss(-0.02, 0.36, base_normal[1]);
    let mut burn_noise = 0.0f32;
    let mut tuft_rfbm = 0.0f32;
    let mut clump_cell = 0.0f32;
    let mut moss_mask = 0.0f32;
    if has_moss && base_normal[1] > -0.02 && moss_cover > 0.0 {
        burn_noise = fbm3([p[0] * 5.2 + 9.3, p[1] * 5.2 + 1.7], s_base.wrapping_add(1217));
        tuft_rfbm = rfbm3([p[0] * 15.0 + 5.1, p[1] * 15.0 + 12.6], s_base.wrapping_add(1301));
        let cw_mx = (vnoise([p[0] * 9.5 + 1.4, p[1] * 9.5 + 6.2], s_base.wrapping_add(1319)) - 0.5) * 0.45;
        let cw_my = (vnoise([p[0] * 9.5 + 8.3, p[1] * 9.5 + 2.7], s_base.wrapping_add(1321)) - 0.5) * 0.45;
        let clump_raw = fbm2(
            [p[0] * 19.0 + cw_mx + 3.4, p[1] * 16.5 + cw_my + 7.9],
            s_base.wrapping_add(1327),
        );
        clump_cell = ss(0.24, 0.78, clump_raw);
        let moss_damp = 0.58 + 0.42 * crevice_factor.max(runoff_ch) + 0.20 * wetness;
        let moss_drive = up_mask
            * (0.54 + 0.46 * moss_damp)
            * (0.16 + 0.58 * burn_noise + 0.36 * clump_cell + 0.26 * tuft_rfbm);
        let moss_thresh = mix(1.34, 0.32, moss_cover);
        let moss_edge = ss(moss_thresh - 0.14, moss_thresh + 0.18, moss_drive);
        let raw_moss = moss_edge * ss(-0.02, 0.08, base_normal[1]) * ss(0.0, 0.05, moss_cover);
        moss_mask = raw_moss.clamp(0.0, 1.0);
    }

    // 6. Resolution-invariant multi-scale rock grit, pitted porosity & velvet moss fuzz bump.
    let k_chip = keep(0.024, px);
    let k_med = keep(0.011, px);
    let k_fine = keep(0.004, px);
    let k_moss = keep(0.006, px);

    let chip_eps = 0.0075f32;
    let ch_c = rfbm2([p[0] * 11.5 + 3.1, p[1] * 11.5 + 6.7], s_base.wrapping_add(1381));
    let mut ch_dx = 0.0f32;
    let mut ch_dy = 0.0f32;
    if k_chip > 0.001 {
        let ch_x = rfbm2([(p[0] + chip_eps) * 11.5 + 3.1, p[1] * 11.5 + 6.7], s_base.wrapping_add(1381));
        let ch_y = rfbm2([p[0] * 11.5 + 3.1, (p[1] + chip_eps) * 11.5 + 6.7], s_base.wrapping_add(1381));
        ch_dx = (ch_x - ch_c) / chip_eps;
        ch_dy = (ch_y - ch_c) / chip_eps;
    }

    let grain_eps = 0.0038f32;
    let g_c = fbm2([p[0] * 28.0 + 1.3, p[1] * 28.0 + 8.1], s_base.wrapping_add(1409));
    let mut g_dx = 0.0f32;
    let mut g_dy = 0.0f32;
    if k_med > 0.001 {
        let g_x = fbm2([(p[0] + grain_eps) * 28.0 + 1.3, p[1] * 28.0 + 8.1], s_base.wrapping_add(1409));
        let g_y = fbm2([p[0] * 28.0 + 1.3, (p[1] + grain_eps) * 28.0 + 8.1], s_base.wrapping_add(1409));
        g_dx = (g_x - g_c) / grain_eps;
        g_dy = (g_y - g_c) / grain_eps;
    }

    let fine_eps = 0.0016f32;
    let f_c = vnoise([p[0] * 74.0 + 7.4, p[1] * 74.0 + 3.2], s_base.wrapping_add(1499));
    let mut f_dx = 0.0f32;
    let mut f_dy = 0.0f32;
    let mut pit_mask = 0.0f32;
    if k_fine > 0.001 {
        let f_x = vnoise([(p[0] + fine_eps) * 74.0 + 7.4, p[1] * 74.0 + 3.2], s_base.wrapping_add(1499));
        let f_y = vnoise([p[0] * 74.0 + 7.4, (p[1] + fine_eps) * 74.0 + 3.2], s_base.wrapping_add(1499));
        f_dx = (f_x - f_c) / fine_eps;
        f_dy = (f_y - f_c) / fine_eps;
        if moss_mask < 0.98 {
            let pit_c = ss(
                0.18,
                0.56,
                vor_f1([p[0] * 48.0 + 9.1, p[1] * 48.0 + 2.5], s_base.wrapping_add(1543), 0.90),
            );
            pit_mask = (1.0 - pit_c) * (1.0 - moss_mask);
        }
    }

    // Domain-warped anisotropic multi-octave fBM velvet moss fuzz (skipped when moss_mask < 0.02).
    let mut mc_c = 0.5f32;
    let mut mf_c = 0.5f32;
    let mut mc_dx = 0.0f32;
    let mut mc_dy = 0.0f32;
    let mut mf_dx = 0.0f32;
    let mut mf_dy = 0.0f32;
    if moss_mask >= 0.02 && (k_moss > 0.001 || k_fine > 0.001) {
        let m_base = rot2([p[0] * 44.0, p[1] * 33.0], 0.966, 0.259);
        let m_wx = (vnoise([p[0] * 21.0 + 4.3, p[1] * 18.0 + 8.7], s_base.wrapping_add(1597)) - 0.5) * 1.15;
        let m_wy = (vnoise([p[0] * 21.0 + 13.1, p[1] * 18.0 + 2.9], s_base.wrapping_add(1601)) - 0.5) * 1.15;
        let m_w = [m_base[0] + m_wx + 4.3, m_base[1] + m_wy + 8.7];
        let moss_eps = 0.0020f32;
        mc_c = fbm3(m_w, s_base.wrapping_add(1607));
        if k_moss > 0.001 {
            let dmx = rot2([moss_eps * 44.0, 0.0], 0.966, 0.259);
            let dmy = rot2([0.0, moss_eps * 33.0], 0.966, 0.259);
            let mc_x = fbm3([m_w[0] + dmx[0], m_w[1] + dmx[1]], s_base.wrapping_add(1607));
            let mc_y = fbm3([m_w[0] + dmy[0], m_w[1] + dmy[1]], s_base.wrapping_add(1607));
            mc_dx = (mc_x - mc_c) / moss_eps;
            mc_dy = (mc_y - mc_c) / moss_eps;
        }
        let mf_eps = 0.0013f32;
        let m_fine_w = [p[0] * 112.0 + m_wx * 1.6 + 2.2, p[1] * 94.0 + m_wy * 1.6 + 11.4];
        mf_c = vnoise(m_fine_w, s_base.wrapping_add(1663));
        if k_fine > 0.001 {
            let mf_x = vnoise([m_fine_w[0] + mf_eps * 112.0, m_fine_w[1]], s_base.wrapping_add(1663));
            let mf_y = vnoise([m_fine_w[0], m_fine_w[1] + mf_eps * 94.0], s_base.wrapping_add(1663));
            mf_dx = (mf_x - mf_c) / mf_eps;
            mf_dy = (mf_y - mf_c) / mf_eps;
        }
    }

    let rock_scale = 1.0 - 0.72 * moss_mask;
    let ch_amp = 0.022 * k_chip * rock_scale;
    let g_amp = 0.012 * k_med * rock_scale;
    let f_amp = 0.0062 * k_fine * rock_scale;
    let moss_bump_fade = ss(0.02, 0.08, moss_mask);
    let m_amp = 0.020 * k_moss * moss_mask * moss_bump_fade;
    let mf_amp = 0.0065 * k_fine * moss_mask * moss_bump_fade;

    let det_dx = ch_dx * ch_amp + g_dx * g_amp + f_dx * f_amp + mc_dx * m_amp + mf_dx * mf_amp;
    let det_dy = ch_dy * ch_amp + g_dy * g_amp + f_dy * f_amp + mc_dy * m_amp + mf_dy * mf_amp;
    let detail_normal = safe_norm3([-dh_dx - det_dx, -dh_dy - det_dy, 1.0]);

    // 7. Photoreal dark volcanic/slate-olive linear RGB albedo layering.
    let rock_deep = [0.032, 0.031, 0.030];
    let rock_dark = [0.055, 0.052, 0.048];
    let rock_mid = [0.105, 0.098, 0.088];
    let rock_light = [0.190, 0.175, 0.150];
    let band_t = (base_c.strata_band * 0.62 + base_c.cell_hash * 0.24 + ch_c * 0.14).clamp(0.0, 1.0);
    let mut rock_col = lerp3(rock_deep, rock_dark, ss(0.05, 0.34, band_t));
    rock_col = lerp3(rock_col, rock_mid, ss(0.30, 0.68, band_t));
    rock_col = lerp3(rock_col, rock_light, ss(0.66, 0.98, band_t) * 0.85);
    // Subtle mineral variation per cleavage plate (cool slate vs warm basalt-olive).
    let cool_mul = lerp3([0.92, 0.97, 1.06], [1.06, 1.00, 0.91], base_c.plate_tint);
    let rock_mod = (0.80 + 0.42 * g_c)
        * (1.0 - 0.30 * pit_mask * k_fine)
        * (0.56 + 0.44 * crevice_ao)
        * (1.0 - 0.26 * runoff_ch * (0.35 + 0.65 * moisture));
    let base_col = if has_base {
        [
            rock_col[0] * cool_mul[0] * rock_mod,
            rock_col[1] * cool_mul[1] * rock_mod,
            rock_col[2] * cool_mul[2] * rock_mod,
        ]
    } else {
        [0.10, 0.10, 0.10]
    };

    // Tightly tucked burnt-umber / rust-ochre mineral clay sediment.
    let sed_deep = [0.078, 0.038, 0.014];
    let sed_mid = [0.140, 0.072, 0.028];
    let sed_rust = [0.185, 0.090, 0.030];
    let mut sed_raw = lerp3(sed_deep, sed_mid, ss(0.18, 0.72, sed_noise));
    sed_raw = lerp3(sed_raw, sed_rust, ss(0.58, 0.94, sed_detail) * 0.55);
    let sed_occ = 0.82 + 0.18 * crevice_ao;
    let sed_col = [sed_raw[0] * sed_occ, sed_raw[1] * sed_occ, sed_raw[2] * sed_occ];
    let rock_sed_col = lerp3(base_col, sed_col, sediment_mask * 0.92);

    // Porous volcanic slate & clay wet darkening.
    let wet_darken_k = mix(0.56, 0.62, sediment_mask);
    let wet_scale = 1.0 - wet_darken_k * moisture;
    let wet_rock_col = [
        rock_sed_col[0] * wet_scale,
        rock_sed_col[1] * wet_scale,
        rock_sed_col[2] * wet_scale,
    ];

    // Dark rich forest-green velvet moss with granular clump self-shading.
    let moss_deep = [0.022, 0.048, 0.014];
    let moss_mid = [0.032, 0.068, 0.020];
    let moss_lush = [0.058, 0.105, 0.025];
    let moss_tip = [0.110, 0.175, 0.042];
    let clump_ao = 0.62 + 0.38 * (mc_c.clamp(0.0, 1.0) * k_moss + 0.5 * (1.0 - k_moss));
    let mut moss_col = lerp3(moss_deep, moss_mid, ss(0.15, 0.52, burn_noise));
    moss_col = lerp3(moss_col, moss_lush, ss(0.45, 0.85, tuft_rfbm * 0.6 + clump_cell * 0.4));
    moss_col = lerp3(
        moss_col,
        moss_tip,
        ss(0.58, 0.94, mf_c * 0.5 + clump_cell * 0.3 + up_mask * 0.2) * 0.68,
    );
    let moss_wet = (1.0 - 0.28 * moisture) * clump_ao;
    moss_col = [moss_col[0] * moss_wet, moss_col[1] * moss_wet, moss_col[2] * moss_wet];

    let blended = lerp3(wet_rock_col, moss_col, moss_mask);
    let final_albedo = [
        clamp_finite(blended[0], 0.0, 1.0, 0.09),
        clamp_finite(blended[1], 0.0, 1.0, 0.09),
        clamp_finite(blended[2], 0.0, 1.0, 0.09),
    ];

    // 8. High-contrast perceptual GGX roughness + Toksvig sub-pixel anti-aliasing.
    let rock_rough_dry = mix(
        0.68,
        0.90,
        ((1.0 - band_t) * 0.42 + g_c * 0.38 + pit_mask * 0.20).clamp(0.0, 1.0),
    );
    let rock_rough_wet = mix(
        0.14,
        0.28,
        (0.68 - runoff_ch * 0.58 + g_c * 0.24 + pit_mask * 0.14).clamp(0.0, 1.0),
    );
    let rock_rough = mix(rock_rough_dry, rock_rough_wet, ss(0.06, 0.92, moisture));

    let sed_rough_dry = mix(0.86, 0.95, sed_noise);
    let sed_rough_wet = mix(0.28, 0.48, sed_noise);
    let sed_rough = mix(sed_rough_dry, sed_rough_wet, ss(0.08, 0.95, moisture));

    let rock_sed_rough = mix(rock_rough, sed_rough, sediment_mask * 0.88);
    let moss_rough_dry = mix(0.84, 0.97, clump_cell);
    let moss_rough_wet = mix(0.72, 0.88, clump_cell);
    let moss_rough = mix(moss_rough_dry, moss_rough_wet, moisture);
    let pre_aa_rough = mix(rock_sed_rough, moss_rough, moss_mask);

    let lost_var = (1.0 - k_chip) * 0.045
        + (1.0 - k_med) * 0.055
        + (1.0 - k_moss) * 0.025 * moss_mask
        + (1.0 - k_fine) * 0.030;
    let rough_aa = (pre_aa_rough * pre_aa_rough + lost_var).sqrt();
    let final_rough = clamp_finite(rough_aa, 0.06, 1.0, 0.78);

    // 9. Sub-pixel mineral glint & slick wet sheen hint.
    let mica_glint = ss(0.93, 0.996, f_c)
        * (1.0 - moss_mask)
        * (1.0 - sediment_mask * 0.85)
        * (1.0 - pit_mask)
        * k_fine
        * 0.42;
    let wet_glint = moisture * runoff_ch * (1.0 - moss_mask) * 0.62;
    let final_glint = mica_glint.max(wet_glint).clamp(0.0, 1.0);

    let layer_id = if moss_mask > 0.42 {
        3
    } else if moisture > 0.52 && runoff_ch > 0.42 {
        2
    } else if sediment_mask > 0.38 {
        1
    } else {
        0
    };

    JungleRockSample {
        holo: HoloSample {
            albedo: final_albedo,
            normal: detail_normal,
            rough: final_rough,
            metal: 0.0,
            height: base_c.height,
            edge_sdf: base_c.edge_sdf,
            open: crevice_ao,
            glint: final_glint,
            layer_id,
        },
        base_height: base_c.height,
        base_normal,
        crevice_ao,
        moisture,
        sediment_mask,
        moss_mask,
        strata_band: base_c.strata_band,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luma(rgb: [f32; 3]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    #[test]
    fn base_height_decoupled_from_surface_layers() {
        let base = JungleRockParams::default();
        let toggles = [
            JungleRockParams { layer_mask: LAYER_BASE_ROCK, ..base },
            JungleRockParams { layer_mask: LAYER_ALL & !LAYER_MOSS, moss_cover: 0.0, ..base },
            JungleRockParams { layer_mask: LAYER_ALL & !LAYER_SEDIMENT, sediment: 0.0, ..base },
            JungleRockParams { layer_mask: LAYER_ALL & !LAYER_WET_RUNOFF, wetness: 1.0, ..base },
            JungleRockParams { layer_mask: 0, wetness: 1.0, moss_cover: 1.0, sediment: 1.0, ..base },
        ];
        for iy in 0..16 {
            for ix in 0..16 {
                let p = [ix as f32 * 0.21 - 1.5, iy as f32 * 0.19 - 1.2];
                let ref_s = eval_jungle_rock(p, 0.002, &base);
                let ref_h = eval_base_height(p, &base);
                assert_eq!(ref_s.base_height, ref_h);
                for alt in &toggles {
                    let s = eval_jungle_rock(p, 0.002, alt);
                    assert_eq!(s.base_height, ref_s.base_height);
                    assert_eq!(s.base_normal, ref_s.base_normal);
                }
            }
        }
    }

    #[test]
    fn wetness_lowers_roughness_and_luminance() {
        let dry = JungleRockParams { wetness: 0.0, moss_cover: 0.2, ..JungleRockParams::default() };
        let wet = JungleRockParams { wetness: 1.0, moss_cover: 0.2, ..JungleRockParams::default() };
        let mut dry_r = 0.0f32;
        let mut wet_r = 0.0f32;
        let mut dry_l = 0.0f32;
        let mut wet_l = 0.0f32;
        let mut n = 0usize;
        for iy in 0..24 {
            for ix in 0..24 {
                let p = [ix as f32 * 0.17 - 2.0, iy as f32 * 0.17 - 2.0];
                let sd = eval_jungle_rock(p, 0.002, &dry);
                let sw = eval_jungle_rock(p, 0.002, &wet);
                dry_r += sd.holo.rough;
                wet_r += sw.holo.rough;
                dry_l += luma(sd.holo.albedo);
                wet_l += luma(sw.holo.albedo);
                n += 1;
            }
        }
        let inv_n = 1.0 / (n as f32);
        assert!(wet_r * inv_n < dry_r * inv_n - 0.15);
        assert!(wet_l * inv_n < dry_l * inv_n - 0.02);
    }

    #[test]
    fn ecological_zoning_ledges_underhangs_and_crevices() {
        let params = JungleRockParams {
            wetness: 0.55,
            moss_cover: 0.72,
            sediment: 0.70,
            ..JungleRockParams::default()
        };
        let mut ledge_moss = 0.0f32;
        let mut ledge_n = 0usize;
        let mut under_moss = 0.0f32;
        let mut under_n = 0usize;
        let mut crev_sed = 0.0f32;
        let mut crev_moist = 0.0f32;
        let mut crev_n = 0usize;
        let mut ridge_sed = 0.0f32;
        let mut ridge_moist = 0.0f32;
        let mut ridge_n = 0usize;

        for iy in 0..40 {
            for ix in 0..40 {
                let p = [ix as f32 * 0.13 - 2.5, iy as f32 * 0.13 - 2.5];
                let s = eval_jungle_rock(p, 0.002, &params);
                if s.base_normal[1] > 0.20 {
                    ledge_moss += s.moss_mask;
                    ledge_n += 1;
                } else if s.base_normal[1] < -0.15 {
                    under_moss += s.moss_mask;
                    under_n += 1;
                    assert_eq!(s.moss_mask, 0.0);
                }
                if s.crevice_ao < 0.45 {
                    crev_sed += s.sediment_mask;
                    crev_moist += s.moisture;
                    crev_n += 1;
                } else if s.crevice_ao > 0.80 {
                    ridge_sed += s.sediment_mask;
                    ridge_moist += s.moisture;
                    ridge_n += 1;
                }
            }
        }
        assert!(ledge_n > 0 && under_n > 0);
        assert!(ledge_moss / ledge_n as f32 > under_moss / under_n as f32 + 0.20);
        assert!(crev_n > 0 && ridge_n > 0);
        assert!(crev_sed / crev_n as f32 > ridge_sed / ridge_n as f32);
        assert!(crev_moist / crev_n as f32 > ridge_moist / ridge_n as f32);
    }

    #[test]
    fn px_antialiasing_increases_roughness() {
        let params = JungleRockParams::default();
        let mut r_fine = 0.0f32;
        let mut r_coarse = 0.0f32;
        let n = 16 * 16;
        for iy in 0..16 {
            for ix in 0..16 {
                let p = [ix as f32 * 0.15, iy as f32 * 0.15];
                let sf = eval_jungle_rock(p, 0.0005, &params);
                let sc = eval_jungle_rock(p, 0.08, &params);
                assert!(sf.holo.rough.is_finite() && sc.holo.rough.is_finite());
                r_fine += sf.holo.rough;
                r_coarse += sc.holo.rough;
            }
        }
        assert!(r_coarse / n as f32 > r_fine / n as f32);
    }

    #[test]
    fn finite_outputs_on_extreme_inputs() {
        let bad_params = JungleRockParams {
            seed: u32::MAX,
            wetness: f32::NAN,
            moss_cover: f32::INFINITY,
            sediment: f32::NEG_INFINITY,
            strata_tilt_rad: f32::NAN,
            relief_m: f32::INFINITY,
            layer_mask: u32::MAX,
        };
        let pts = [
            [0.0, 0.0],
            [f32::NAN, f32::INFINITY],
            [1.0e7, -1.0e7],
            [1.0e12, -1.0e12],
        ];
        for p in pts {
            let s = eval_jungle_rock(p, f32::NAN, &bad_params);
            assert!(s.base_height.is_finite());
            assert!(s.crevice_ao.is_finite() && (0.0..=1.0).contains(&s.crevice_ao));
            assert!(s.moisture.is_finite() && (0.0..=1.0).contains(&s.moisture));
            assert!(s.sediment_mask.is_finite() && (0.0..=1.0).contains(&s.sediment_mask));
            assert!(s.moss_mask.is_finite() && (0.0..=1.0).contains(&s.moss_mask));
            assert!(s.strata_band.is_finite() && (0.0..=1.0).contains(&s.strata_band));
            assert!(s.holo.rough.is_finite() && (0.06..=1.0).contains(&s.holo.rough));
            for c in s.holo.albedo {
                assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            }
            let bn_len = dot3(s.base_normal, s.base_normal).sqrt();
            let dn_len = dot3(s.holo.normal, s.holo.normal).sqrt();
            assert!((bn_len - 1.0).abs() < 1e-3);
            assert!((dn_len - 1.0).abs() < 1e-3);
        }
    }
}
