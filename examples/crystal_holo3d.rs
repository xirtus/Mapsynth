// SPDX-License-Identifier: MPL-2.0
//! True 15-degree grazing-angle macro comparison:
//!   Top row    — Flat 2.5D normal map only (single intersection at z = 0)
//!   Bottom row — True Holographic 3D mode:
//!                  * bounded 24-step jittered adaptive `height_only` parallax ray-march + 5-step binary refinement
//!                  * smooth cleavage-face wall shading (zero vertical comb striping)
//!                  * bounded 12-step `height_only` horizon self-shadow ray toward the low sun (z_max early-out)
//!                  * shared `mapsynth::optics` Airy thin-film iridescence, Schlick Fresnel,
//!                    height-correlated GGX specular, and subsurface edge scatter
//!                  * sky-dome GGX specular & grazing Fresnel reflections
//!
//! Zero extra dependencies: uses only `mapsynth::{crystal, holo, optics, material}` + `image`.
//!
//! Output: `docs/amok/holo-beyond-nanite/assets/crystal_holo3d_compare.png` (`1600 x 1000`).

use mapsynth::crystal::{height_only, look, CrystalKind, CrystalParams};
use mapsynth::holo::{cross3, dot3, norm3, ss, unit_f32, HoloSample};
use mapsynth::material::to_srgb;
use mapsynth::optics::{fresnel_schlick, ggx_specular, subsurface_wrap, thin_film_rgb};
use std::path::PathBuf;
use std::time::Instant;

const IMG_W: usize = 1600;
const IMG_H: usize = 1000;

const OUTER_X: usize = 22;
const COL_GAP: usize = 16;
const PANEL_W: usize = 508; // 22*2 + 16*2 + 508*3 = 1600
const PANEL_H: usize = 392;

const HEADER_H: usize = 76;
const ROW_LABEL_H: usize = 28;
const MID_GAP_H: usize = 24;
const FOOTER_H: usize = 44;
// 76 + 28 + 392 + 24 + 28 + 392 + 44 + 16 = 1000

const MARCH_STEPS: usize = 24;
const REFINE_STEPS: usize = 5;
const SHADOW_STEPS: usize = 12;

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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
fn reflect3(i: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let d = dot3(i, n);
    [i[0] - 2.0 * d * n[0], i[1] - 2.0 * d * n[1], i[2] - 2.0 * d * n[2]]
}

#[inline]
fn aces_tonemap(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

#[inline]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Vivid chroma lift around shared `mapsynth::optics::thin_film_rgb` Airy reflectance.
#[inline]
fn film_sheen_rgb(cos_i: f32, d_nm: f32, n_film: f32, n_sub: f32) -> [f32; 3] {
    let out = thin_film_rgb(cos_i, d_nm, n_film, n_sub);
    let min_c = out[0].min(out[1]).min(out[2]) * 0.42;
    [
        (out[0] - min_c).max(0.0) * 1.95,
        (out[1] - min_c).max(0.0) * 1.95,
        (out[2] - min_c).max(0.0) * 1.95,
    ]
}

/// Smooth analytical sky dome evaluated along reflection ray `r` with a low warm sun.
fn sample_sky_dome(r: [f32; 3], sun_dir: [f32; 3], sun_col: [f32; 3]) -> [f32; 3] {
    let rz = r[2].clamp(-1.0, 1.0);
    let up = rz.max(0.0);
    let horizon = (1.0 - rz.abs()).powf(4.5);
    let zenith_col = [0.14f32, 0.25, 0.48];
    let mid_col = [0.44f32, 0.56, 0.74];
    let hor_col = [1.05f32, 0.76, 0.52];
    let ground_col = [0.025f32, 0.030, 0.040];

    let mut col = if rz >= 0.0 {
        let t = up.powf(0.55);
        [
            mid_col[0] + (zenith_col[0] - mid_col[0]) * t + hor_col[0] * horizon * 0.52,
            mid_col[1] + (zenith_col[1] - mid_col[1]) * t + hor_col[1] * horizon * 0.52,
            mid_col[2] + (zenith_col[2] - mid_col[2]) * t + hor_col[2] * horizon * 0.52,
        ]
    } else {
        let g = (-rz).clamp(0.0, 1.0);
        [
            ground_col[0] + hor_col[0] * horizon * 0.25 * (1.0 - g),
            ground_col[1] + hor_col[1] * horizon * 0.25 * (1.0 - g),
            ground_col[2] + hor_col[2] * horizon * 0.25 * (1.0 - g),
        ]
    };

    let softbox = (r[0] * -0.35 + r[1] * 0.28 + r[2] * 0.88).max(0.0).powf(9.0);
    let sun_glow = dot3(r, sun_dir).max(0.0);
    let sun_halo = sun_glow.powf(28.0) * 0.85 + sun_glow.powf(180.0) * 4.2;
    for c in 0..3 {
        col[c] += softbox * [0.85, 0.92, 1.08][c] + sun_col[c] * sun_halo * 0.42;
    }
    col
}

#[derive(Clone, Copy)]
struct ColumnSpec {
    kind: CrystalKind,
    title: &'static str,
    subtitle: &'static str,
    labradorite_mode: bool,
    params: CrystalParams,
    exposure: f32,
    height_boost: f32,
    f0_base: f32,
}

#[derive(Clone, Copy)]
struct Camera {
    pos: [f32; 3],
    fwd: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    tan_half_v: f32,
    aspect: f32,
    pixel_angle: f32,
}

impl Camera {
    fn grazing_15deg(aspect: f32) -> Self {
        let elev_rad = 15.0f32.to_radians();
        let dist = 0.245f32;
        let target = [0.0f32, 0.014, 0.002];
        let pos = [
            target[0],
            target[1] - dist * elev_rad.cos(),
            target[2] + dist * elev_rad.sin(),
        ];
        let fwd = norm3(sub3(target, pos));
        let world_up = [0.0, 0.0, 1.0];
        let right = norm3(cross3(fwd, world_up));
        let up = norm3(cross3(right, fwd));
        let vfov_rad = 15.2f32.to_radians();
        let tan_half_v = (vfov_rad * 0.5).tan();
        let pixel_angle = vfov_rad / PANEL_H as f32;
        Self {
            pos,
            fwd,
            right,
            up,
            tan_half_v,
            aspect,
            pixel_angle,
        }
    }

    #[inline]
    fn ray_dir(&self, px: usize, py: usize) -> [f32; 3] {
        let ndc_x = ((px as f32 + 0.5) / PANEL_W as f32) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((py as f32 + 0.5) / PANEL_H as f32) * 2.0;
        let sx = ndc_x * self.tan_half_v * self.aspect;
        let sy = ndc_y * self.tan_half_v;
        norm3(add3(
            self.fwd,
            add3(mul3(self.right, sx), mul3(self.up, sy)),
        ))
    }
}

#[inline]
fn eval_crystal(spec: &ColumnSpec, x: f32, y: f32, px: f32) -> HoloSample {
    let mut s = look(spec.kind, [x, y, 0.0], [0.0, 0.0, 1.0], px, &spec.params);
    s.height *= spec.height_boost;
    s
}

#[inline]
fn eval_height(spec: &ColumnSpec, x: f32, y: f32, px: f32) -> f32 {
    height_only(spec.kind, [x, y, 0.0], px, &spec.params) * spec.height_boost
}

/// Smooth macro slope and gradient direction from `height_only` (zero detail noise).
/// Used to detect extruded steep cleavage walls and shade them smoothly with the
/// grain's cleavage face normal rather than noisy top-down 2.5D normal derivatives.
#[inline]
fn macro_wall_slope(spec: &ColumnSpec, x: f32, y: f32, hz: f32, fp: f32) -> ([f32; 2], f32) {
    let eps = (fp * 2.2).clamp(0.0006, 0.0020);
    let hx1 = eval_height(spec, x + eps, y, fp);
    let hy1 = eval_height(spec, x, y + eps, fp);
    let dx = (hx1 - hz) / eps;
    let dy = (hy1 - hz) / eps;
    let slope = (dx * dx + dy * dy).sqrt();
    if slope > 1e-4 {
        ([dx / slope, dy / slope], slope)
    } else {
        ([0.0, 0.0], 0.0)
    }
}

struct PanelOutput {
    pixels: Vec<[u8; 3]>,
    render_ms: f64,
    hit_rate: f64,
    shadow_occ_pct: f64,
    rms_contrast: f64,
    p95_p05_ratio: f64,
    mean_lum: f64,
}

fn compute_luminance_stats(lums: &mut [f32]) -> (f64, f64, f64) {
    let n = lums.len().max(1) as f64;
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    for &v in lums.iter() {
        let vf = v as f64;
        sum += vf;
        sq += vf * vf;
    }
    let mean = sum / n;
    let var = (sq / n - mean * mean).max(0.0);
    let rms = if mean > 1e-6 { var.sqrt() / mean } else { 0.0 };
    lums.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i05 = ((lums.len() - 1) as f64 * 0.05) as usize;
    let i95 = ((lums.len() - 1) as f64 * 0.95) as usize;
    let p05 = (lums[i05] as f64).max(0.008);
    let p95 = lums[i95] as f64;
    (mean, rms, p95 / p05)
}

fn render_panel(spec: &ColumnSpec, cam: &Camera, holo3d: bool) -> PanelOutput {
    let t0 = Instant::now();
    let relief_eff = spec.params.relief_m * spec.height_boost;
    // Upper bound covers full cleavage peak (macro_h <= 1.05 * relief => height <= 0.70 * relief)
    // so tall TealMineral crystals are never flat-sliced by z_max.
    let z_max = 0.72 * relief_eff;
    let z_min = -0.36 * relief_eff;

    // Dramatic low-angle side-raking sun (13.5 deg elevation) for deep cleavage shadows & rim SSS.
    let sun_dir = norm3([0.84, 0.49, 0.23]);
    let sun_col = [4.05f32, 3.42, 2.68];
    let fill_dir = norm3([-0.72, -0.35, 0.59]);
    let sky_fill = [0.36f32, 0.48, 0.68];

    let mut pixels = vec![[0u8; 3]; PANEL_W * PANEL_H];
    let mut row_stats = vec![(0usize, 0usize); PANEL_H];
    let mut lum_buf = vec![0.0f32; PANEL_W * PANEL_H];

    let threads = std::thread::available_parallelism()
        .map(|c| c.get())
        .unwrap_or(4);
    let rows_per = PANEL_H.div_ceil(threads).max(1);

    std::thread::scope(|sc| {
        for (ci, ((px_chunk, lm_chunk), st_chunk)) in pixels
            .chunks_mut(rows_per * PANEL_W)
            .zip(lum_buf.chunks_mut(rows_per * PANEL_W))
            .zip(row_stats.chunks_mut(rows_per))
            .enumerate()
        {
            sc.spawn(move || {
                for (ri, ((px_row, lm_row), st_slot)) in px_chunk
                    .chunks_mut(PANEL_W)
                    .zip(lm_chunk.chunks_mut(PANEL_W))
                    .zip(st_chunk.iter_mut())
                    .enumerate()
                {
                    let py = ci * rows_per + ri;
                    let mut local_hits = 0usize;
                    let mut local_occ = 0usize;

                    for px in 0..PANEL_W {
                        let rd = cam.ray_dir(px, py);
                        let view_dir = [-rd[0], -rd[1], -rd[2]];
                        let inv_rz = 1.0 / rd[2].min(-0.02);

                        let (hit_x, hit_y, hit_z, hit_t, n_eff, s, shadow, hit_slope, wall_blend) = if !holo3d {
                            let t_plane = ((0.0 - cam.pos[2]) * inv_rz).max(0.02);
                            let hx = cam.pos[0] + rd[0] * t_plane;
                            let hy = cam.pos[1] + rd[1] * t_plane;
                            let fp = (t_plane * cam.pixel_angle).clamp(0.00018, 0.012);
                            let sample = eval_crystal(spec, hx, hy, fp);
                            (hx, hy, 0.0, t_plane, sample.normal, sample, 1.0f32, 0.0f32, 0.0f32)
                        } else {
                            let t_enter = ((z_max - cam.pos[2]) * inv_rz).max(0.02);
                            let t_exit = ((z_min - cam.pos[2]) * inv_rz).max(t_enter + 0.002);
                            let span_t = t_exit - t_enter;
                            let march_fp = ((0.5 * (t_enter + t_exit)) * cam.pixel_angle).clamp(0.00022, 0.010);

                            // Deterministic per-pixel sub-step jitter breaks coherent slice contours on TealMineral ledges.
                            let h_jit = (px as u32)
                                .wrapping_mul(0x8da6_b343)
                                .wrapping_add((py as u32).wrapping_mul(0xd816_3841))
                                .wrapping_add(spec.params.seed.wrapping_mul(0x9e37_79b9));
                            let jitter = unit_f32(h_jit ^ (h_jit >> 13));

                            // Bounded 24-step jittered adaptive height-only ray-march (finer near tall crowns).
                            let mut prev_t = t_enter;
                            let mut curr_t = t_enter;
                            let mut hit_h = z_min;
                            let mut hit = false;
                            for i in 1..=MARCH_STEPS {
                                let u = ((i as f32 - 0.5 + 0.22 * (jitter - 0.5)) / MARCH_STEPS as f32).clamp(0.0, 1.0);
                                let u_adapt = 0.72 * u + 0.28 * u * u;
                                curr_t = t_enter + span_t * u_adapt;
                                let rx = cam.pos[0] + rd[0] * curr_t;
                                let ry = cam.pos[1] + rd[1] * curr_t;
                                let rz = cam.pos[2] + rd[2] * curr_t;
                                let h = eval_height(spec, rx, ry, march_fp);
                                if rz <= h {
                                    hit = true;
                                    hit_h = h;
                                    break;
                                }
                                prev_t = curr_t;
                            }

                            // 5-step binary refinement via fast height_only (exact sub-pixel wall landing).
                            let (final_t, hz) = if hit {
                                let mut lo = prev_t;
                                let mut hi = curr_t;
                                let mut hi_h = hit_h;
                                for _ in 0..REFINE_STEPS {
                                    let mid = 0.5 * (lo + hi);
                                    let rx = cam.pos[0] + rd[0] * mid;
                                    let ry = cam.pos[1] + rd[1] * mid;
                                    let rz = cam.pos[2] + rd[2] * mid;
                                    let h = eval_height(spec, rx, ry, march_fp);
                                    if rz <= h {
                                        hi = mid;
                                        hi_h = h;
                                    } else {
                                        lo = mid;
                                    }
                                }
                                (hi.max(0.02), hi_h)
                            } else {
                                (t_exit.max(0.02), eval_height(spec, cam.pos[0] + rd[0] * t_exit, cam.pos[1] + rd[1] * t_exit, march_fp))
                            };

                            let hx = cam.pos[0] + rd[0] * final_t;
                            let hy = cam.pos[1] + rd[1] * final_t;
                            let fp = (final_t * cam.pixel_angle).clamp(0.00018, 0.010);

                            // Single full look() evaluation per pixel!
                            let mut sample = eval_crystal(spec, hx, hy, fp);

                            // Detect steep extruded cleavage walls via 2-tap smooth macro height gradient.
                            // Shade steep walls smoothly with the grain's nearest cleavage face normal
                            // (inward-biased slightly away from the Voronoi bevel seam) instead of noisy
                            // top-down 2.5D normal derivatives, eliminating vertical comb striping.
                            let (grad_dir, slope) = macro_wall_slope(spec, hx, hy, hz, fp);
                            let wb = ss(0.75, 2.35, slope);
                            let n_blended = if wb > 0.05 {
                                let inset = (fp * 2.4).clamp(0.0008, 0.0028);
                                let ix = hx + grad_dir[0] * inset;
                                let iy = hy + grad_dir[1] * inset;
                                let inner = eval_crystal(spec, ix, iy, fp * 1.4);
                                // Gently orient cleavage face outward toward the smooth macro wall direction
                                // with fixed elevation so vertical cliffs stay volume-lit and stripe-free.
                                let wall_out = norm3([-grad_dir[0] * 0.62, -grad_dir[1] * 0.62, 0.78]);
                                let smooth_wall_n = norm3(lerp3(inner.normal, wall_out, 0.42));
                                // Also smooth albedo slightly on steep extruded walls so edge seams don't barcode.
                                sample.albedo = lerp3(sample.albedo, inner.albedo, wb * 0.75);
                                sample.rough = sample.rough + (inner.rough - sample.rough) * (wb * 0.65);
                                sample.glint *= 1.0 - 0.85 * wb;
                                norm3(lerp3(sample.normal, smooth_wall_n, wb * 0.90))
                            } else {
                                sample.normal
                            };

                            // Bounded 12-step horizon self-shadow ray toward the low sun via height_only.
                            // Early-out immediately when the ray climbs above z_max (zero possible occluders).
                            let bias = 0.00060 * (relief_eff / 0.012) * (1.0 + 1.15 * wb);
                            let max_dist = 0.072;
                            let mut occ = 0.0f32;
                            for step in 1..=SHADOW_STEPS {
                                let u = step as f32 / SHADOW_STEPS as f32;
                                let st = max_dist * u.powf(1.28);
                                let ray_z = hz + bias + sun_dir[2] * st;
                                if ray_z >= z_max {
                                    break;
                                }
                                let sx = hx + sun_dir[0] * st;
                                let sy = hy + sun_dir[1] * st;
                                let sh = eval_height(spec, sx, sy, march_fp * 1.2);
                                let diff = sh - ray_z;
                                if diff > 0.0 {
                                    let soft = 0.0014 + 0.0026 * u;
                                    let pen = (diff / soft).clamp(0.0, 1.0) * (1.0 - 0.10 * u);
                                    occ = occ.max(pen);
                                    if occ > 0.96 {
                                        break;
                                    }
                                }
                            }
                            let sh_factor = 1.0 - 0.92 * occ;
                            if occ > 0.25 {
                                local_occ += 1;
                            }
                            if hit {
                                local_hits += 1;
                            }
                            (hx, hy, hz, final_t, n_blended, sample, sh_factor, slope, wb)
                        };

                        let face_mask = 1.0 - ss(1.4, 3.8, hit_slope);

                        let n = n_eff;
                        let ndl = dot3(n, sun_dir).max(0.0);
                        let ndf = dot3(n, fill_dir).max(0.0);
                        let ndv = dot3(n, view_dir).clamp(0.001, 1.0);
                        let rough = s.rough;

                        // Normalized elevation inside crystal relief bed [0, 1].
                        let h_norm = ((hit_z - z_min) / (z_max - z_min).max(1e-5)).clamp(0.0, 1.0);
                        let depth_ao = if holo3d {
                            (0.20 + 0.80 * ss(0.04, 0.84, h_norm)) * s.open
                        } else {
                            0.58 + 0.42 * s.open
                        };

                        let f0 = spec.f0_base;
                        let f0_rgb = [f0, f0, f0];
                        let fresnel = fresnel_schlick(ndv, f0_rgb)[0];
                        let spec_sun = ggx_specular(n, view_dir, sun_dir, rough, f0_rgb);
                        let spec_fill = ggx_specular(n, view_dir, fill_dir, (rough + 0.10).min(1.0), f0_rgb);
                        let refl_dir = reflect3([-view_dir[0], -view_dir[1], -view_dir[2]], n);

                        let mut lin = [0.0f32; 3];
                        let diff_k = 1.0 - s.metal;

                        if !holo3d {
                            // Flat 2.5D baseline: standard normal-mapped diffuse + basic GGX + flat ambient.
                            for c in 0..3 {
                                let sun_d = s.albedo[c] * diff_k * ndl * sun_col[c];
                                let amb_d = s.albedo[c] * (sky_fill[c] * (0.48 + 0.45 * ndf) + 0.08) * depth_ao;
                                let sp = spec_sun[c] * sun_col[c] * ndl * 0.72 + spec_fill[c] * sky_fill[c] * 0.34;
                                let basic_env = fresnel * (1.0 - rough * 0.72) * 0.28 * [0.55, 0.65, 0.78][c];
                                lin[c] = sun_d + amb_d + sp + basic_env;
                            }
                        } else {
                            let sky_env = sample_sky_dome(refl_dir, sun_dir, sun_col);
                            let h_vec = norm3(add3(view_dir, sun_dir));
                            let glint_lobe = dot3(n, h_vec).max(0.0).powf(36.0);
                            let glint_pow = s.glint * (0.14 + 4.8 * glint_lobe) * shadow * ndl.max(0.10);

                            // Spectral single-layer Airy thin-film iridescence per archetype.
                            let g_hash = unit_f32(s.layer_id.wrapping_mul(0x9e37_79b1));
                            let g_hash2 = unit_f32(s.layer_id.wrapping_mul(0x27d4_eb2d) ^ 0x51a7_31d3);
                            let mut film_add = [0.0f32; 3];
                            let mut film_spec_tint = [1.0f32; 3];
                            let mut base_alb = s.albedo;

                            match spec.kind {
                                CrystalKind::Obsidian => {
                                    // Sleek jet-black volcanic glass with localized swirling oil-slick iridescent bands.
                                    base_alb = mul3(base_alb, 0.26);
                                    let wave = (hit_x * 58.0 + hit_y * 44.0 + g_hash * 6.28).sin() * 0.5 + 0.5;
                                    let wave2 = (hit_x * 118.0 - hit_y * 86.0 + hit_z * 140.0 + g_hash2 * 6.28).sin() * 0.5 + 0.5;
                                    let d_nm = 210.0 + 390.0 * (0.68 * wave + 0.32 * wave2);
                                    let iri = film_sheen_rgb(ndv, d_nm, 1.48, 2.55);
                                    let patch = ss(0.32, 0.86, wave * 0.55 + g_hash * 0.45);
                                    let grazing = 0.28 + 0.72 * (1.0 - ndv).powf(1.85);
                                    let oil_mask = patch
                                        * grazing
                                        * face_mask
                                        * (1.0 - rough * 0.65)
                                        * (0.22 + 0.78 * shadow)
                                        * (0.22 + 0.78 * depth_ao);
                                    let gain = 1.85 * oil_mask;
                                    for c in 0..3 {
                                        film_add[c] = iri[c] * gain * (0.34 + 0.66 * (sky_env[c] + 0.25));
                                        film_spec_tint[c] = 0.62 + 1.55 * iri[c] * oil_mask;
                                    }
                                }
                                CrystalKind::TealMineral => {
                                    // Deep gemmy aquamarine-emerald crystals so shadows hold crisp depth & SSS edges blaze.
                                    base_alb = [
                                        base_alb[0] * 0.28,
                                        base_alb[1] * 0.56,
                                        base_alb[2] * 0.62,
                                    ];
                                    let d_nm = 230.0 + 190.0 * g_hash + 45.0 * (hit_z / relief_eff.max(1e-4));
                                    let iri = film_sheen_rgb(ndv, d_nm, 1.50, 2.25);
                                    let sheen = (0.24 + 0.76 * (1.0 - ndv).powf(1.6))
                                        * face_mask
                                        * (1.0 - rough * 0.55)
                                        * (0.25 + 0.75 * depth_ao);
                                    for c in 0..3 {
                                        film_add[c] = iri[c] * sheen * (0.30 + 0.70 * sky_env[c]) * 0.36;
                                        film_spec_tint[c] = 0.80 + 0.75 * iri[c];
                                    }
                                }
                                CrystalKind::Basalt if spec.labradorite_mode => {
                                    // Authentic dark charcoal basalt punctuated by oriented peacock-blue & gold Schiller facets!
                                    base_alb = mul3(base_alb, 0.42);
                                    let lam_phase = hit_x * 46.0 + hit_y * 34.0 + g_hash * 7.1;
                                    let lam_band = (lam_phase.sin() * 0.5 + 0.5).powf(0.95);
                                    let plane_angle = g_hash2 * std::f32::consts::TAU;
                                    let schiller_axis = norm3([plane_angle.cos() * 0.54, plane_angle.sin() * 0.54, 0.84]);
                                    let align = dot3(n, schiller_axis).max(0.0);
                                    let view_flash = dot3(h_vec, schiller_axis).max(0.0).powf(2.0);
                                    let grain_on = ss(0.32, 0.62, g_hash);
                                    // Tightly tuned peacock-blue/cyan (315..410nm) & molten amber-gold (515..585nm) bands.
                                    let (d_nm, band_tint) = if g_hash2 > 0.28 {
                                        (310.0 + 98.0 * lam_band + 48.0 * ndv, [0.42f32, 0.96, 1.25])
                                    } else {
                                        (518.0 + 68.0 * lam_band + 36.0 * ndv, [1.22f32, 0.92, 0.36])
                                    };
                                    let iri = film_sheen_rgb(ndv, d_nm, 1.56, 2.65);
                                    let flash = grain_on
                                        * face_mask
                                        * (0.30 + 0.70 * view_flash)
                                        * (0.42 + 0.58 * align)
                                        * (0.50 + 0.50 * lam_band)
                                        * (0.24 + 0.76 * shadow)
                                        * (0.24 + 0.76 * depth_ao);
                                    for c in 0..3 {
                                        film_add[c] = iri[c] * band_tint[c] * flash * (2.85 + 1.15 * sky_env[c]);
                                        film_spec_tint[c] = 0.60 + 2.40 * iri[c] * band_tint[c] * flash;
                                    }
                                }
                                _ => {}
                            }

                            // Subsurface edge scatter via shared `mapsynth::optics::subsurface_wrap`.
                            let sss = if matches!(spec.kind, CrystalKind::TealMineral | CrystalKind::Quartz) {
                                let thin_edge = 1.0 - ss(0.0003, 0.0058, s.edge_sdf);
                                let crest_lift = ss(0.32, 0.90, h_norm);
                                let mask = (0.12 + 0.88 * thin_edge) * (0.18 + 0.82 * crest_lift) * (1.0 - 0.55 * wall_blend);
                                let thick = (1.0 - mask).clamp(0.0, 1.0);
                                let tint = if matches!(spec.kind, CrystalKind::TealMineral) {
                                    [0.05, 0.98, 0.86]
                                } else {
                                    [1.00, 0.91, 0.72]
                                };
                                subsurface_wrap(
                                    n,
                                    view_dir,
                                    sun_dir,
                                    tint,
                                    thick,
                                    2.25 * (0.24 + 0.76 * shadow),
                                )
                            } else {
                                [0.0; 3]
                            };

                            let gloss = (1.0 - rough).clamp(0.0, 1.0);
                            let env_weight = match spec.kind {
                                CrystalKind::Obsidian => 1.38,
                                CrystalKind::TealMineral => 0.78,
                                CrystalKind::Basalt if spec.labradorite_mode => 0.76,
                                _ => 0.58,
                            } * fresnel * (0.26 + 0.74 * gloss * gloss) * depth_ao;

                            let glint_tint = match spec.kind {
                                CrystalKind::TealMineral => [0.55, 1.00, 0.96],
                                CrystalKind::Obsidian => [0.92, 0.95, 1.00],
                                CrystalKind::Basalt => [0.76, 0.92, 1.00],
                                CrystalKind::Quartz => [1.00, 0.98, 0.94],
                            };

                            for c in 0..3 {
                                let sun_d = base_alb[c] * diff_k * ndl * sun_col[c] * shadow;
                                let sky_d = base_alb[c] * sky_fill[c] * (0.16 + 0.48 * ndf) * depth_ao;
                                let sp = (spec_sun[c] * sun_col[c] * shadow * ndl * 1.25
                                    + spec_fill[c] * sky_fill[c] * 0.45 * depth_ao)
                                    * film_spec_tint[c];
                                let env_r = sky_env[c] * env_weight;
                                let gl = glint_pow * glint_tint[c] * 0.58;
                                lin[c] = sun_d + sky_d + sp + env_r + film_add[c] + sss[c] + gl;
                            }
                        }

                        // Subtle horizon perspective haze near the far edge of the 15-deg macro bed.
                        let dist_t = ((hit_t - 0.17) / 0.28).clamp(0.0, 1.0);
                        let haze = dist_t * dist_t * if holo3d { 0.14 } else { 0.06 };
                        let haze_col = [0.045f32, 0.062, 0.092];
                        let mapped = [
                            aces_tonemap((lin[0] * (1.0 - haze) + haze_col[0] * haze) * spec.exposure),
                            aces_tonemap((lin[1] * (1.0 - haze) + haze_col[1] * haze) * spec.exposure),
                            aces_tonemap((lin[2] * (1.0 - haze) + haze_col[2] * haze) * spec.exposure),
                        ];
                        lm_row[px] = luma(mapped);
                        px_row[px] = [
                            (to_srgb(mapped[0]) * 255.0 + 0.5) as u8,
                            (to_srgb(mapped[1]) * 255.0 + 0.5) as u8,
                            (to_srgb(mapped[2]) * 255.0 + 0.5) as u8,
                        ];
                    }
                    *st_slot = (local_hits, local_occ);
                }
            });
        }
    });

    let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_px = PANEL_W * PANEL_H;
    let hits: usize = row_stats.iter().map(|v| v.0).sum();
    let occs: usize = row_stats.iter().map(|v| v.1).sum();
    let (mean_lum, rms_contrast, p95_p05_ratio) = compute_luminance_stats(&mut lum_buf);

    PanelOutput {
        pixels,
        render_ms,
        hit_rate: hits as f64 / total_px as f64 * 100.0,
        shadow_occ_pct: occs as f64 / total_px as f64 * 100.0,
        rms_contrast,
        p95_p05_ratio,
        mean_lum,
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00100, 0b01000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        _ => [0; 7],
    }
}

fn draw_text(img: &mut image::RgbImage, x0: i32, y0: i32, text: &str, color: [u8; 3], scale: i32) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + ry as i32 * scale + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                img.put_pixel(px as u32, py as u32, image::Rgb(color));
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn fill_rect(img: &mut image::RgbImage, x0: usize, y0: usize, w: usize, h: usize, col: [u8; 3]) {
    let iw = img.width() as usize;
    let ih = img.height() as usize;
    for y in y0..(y0 + h).min(ih) {
        for x in x0..(x0 + w).min(iw) {
            img.put_pixel(x as u32, y as u32, image::Rgb(col));
        }
    }
}

fn blend_rect(img: &mut image::RgbImage, x0: usize, y0: usize, w: usize, h: usize, bg: [u8; 3], alpha: f32) {
    let iw = img.width() as usize;
    let ih = img.height() as usize;
    let inv = 1.0 - alpha;
    for y in y0..(y0 + h).min(ih) {
        for x in x0..(x0 + w).min(iw) {
            let p = img.get_pixel(x as u32, y as u32);
            let r = (p[0] as f32 * inv + bg[0] as f32 * alpha + 0.5) as u8;
            let g = (p[1] as f32 * inv + bg[1] as f32 * alpha + 0.5) as u8;
            let b = (p[2] as f32 * inv + bg[2] as f32 * alpha + 0.5) as u8;
            img.put_pixel(x as u32, y as u32, image::Rgb([r, g, b]));
        }
    }
}

fn draw_panel_border(img: &mut image::RgbImage, x0: usize, y0: usize, w: usize, h: usize, col: [u8; 3]) {
    for x in x0..(x0 + w) {
        img.put_pixel(x as u32, y0 as u32, image::Rgb(col));
        img.put_pixel(x as u32, (y0 + h - 1) as u32, image::Rgb(col));
    }
    for y in y0..(y0 + h) {
        img.put_pixel(x0 as u32, y as u32, image::Rgb(col));
        img.put_pixel((x0 + w - 1) as u32, y as u32, image::Rgb(col));
    }
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("docs/amok/holo-beyond-nanite/assets/crystal_holo3d_compare.png")
        });

    let specs = [
        ColumnSpec {
            kind: CrystalKind::Obsidian,
            title: "OBSIDIAN",
            subtitle: "VOLCANIC GLASS + IRIDESCENT OIL",
            labradorite_mode: false,
            params: CrystalParams {
                grain_scale_m: 0.024,
                relief_m: 0.015,
                crack_density: 0.62,
                wet: 0.24,
                wear: 0.04,
                seed: 101,
            },
            exposure: 1.02,
            height_boost: 1.04,
            f0_base: 0.068,
        },
        ColumnSpec {
            kind: CrystalKind::TealMineral,
            title: "TEAL MINERAL",
            subtitle: "CLEAVAGE + SSS EDGE GLOW",
            labradorite_mode: false,
            params: CrystalParams {
                grain_scale_m: 0.022,
                relief_m: 0.016,
                crack_density: 0.42,
                wet: 0.20,
                wear: 0.05,
                seed: 303,
            },
            exposure: 1.08,
            height_boost: 1.28,
            f0_base: 0.056,
        },
        ColumnSpec {
            kind: CrystalKind::Basalt,
            title: "LABRADORITE-MODE BASALT",
            subtitle: "SCHILLER THIN-FILM FLASH!",
            labradorite_mode: true,
            params: CrystalParams {
                grain_scale_m: 0.025,
                relief_m: 0.015,
                crack_density: 0.24,
                wet: 0.20,
                wear: 0.12,
                seed: 207,
            },
            exposure: 1.08,
            height_boost: 1.04,
            f0_base: 0.052,
        },
    ];

    let cam = Camera::grazing_15deg(PANEL_W as f32 / PANEL_H as f32);
    let mut img = image::RgbImage::from_pixel(IMG_W as u32, IMG_H as u32, image::Rgb([11, 14, 19]));

    fill_rect(&mut img, OUTER_X, 16, 4, 44, [58, 198, 214]);
    draw_text(
        &mut img,
        (OUTER_X + 16) as i32,
        18,
        "MAPSYNTH M4: 15 DEG GRAZING HOLOGRAPHIC 3D PROOF",
        [236, 242, 248],
        2,
    );
    draw_text(
        &mut img,
        (OUTER_X + 16) as i32,
        40,
        "TOP: FLAT 2.5D NORMAL MAP   |   BOTTOM: 24-STEP PARALLAX + 5-STEP BINARY + HORIZON SHADOW + AIRY THIN-FILM + SSS",
        [142, 164, 190],
        1,
    );
    draw_text(
        &mut img,
        (IMG_W - OUTER_X - 246) as i32,
        24,
        "MPL-2.0  |  ZERO EXTERNAL DEPS",
        [104, 128, 152],
        1,
    );
    draw_text(
        &mut img,
        (IMG_W - OUTER_X - 246) as i32,
        38,
        "1600 X 1000  |  SUN ELEV 13.5 DEG",
        [104, 128, 152],
        1,
    );
    fill_rect(&mut img, OUTER_X, HEADER_H - 4, IMG_W - 2 * OUTER_X, 1, [34, 44, 58]);

    let row1_label_y = HEADER_H;
    let row1_y = row1_label_y + ROW_LABEL_H;
    let row2_label_y = row1_y + PANEL_H + MID_GAP_H;
    let row2_y = row2_label_y + ROW_LABEL_H;
    let footer_y = row2_y + PANEL_H + 8;

    draw_text(
        &mut img,
        OUTER_X as i32,
        (row1_label_y + 10) as i32,
        "TOP ROW - FLAT 2.5D NORMAL MAP ONLY (NO PARALLAX, NO SELF-SHADOW, NO THIN-FILM, NO SSS)",
        [188, 154, 126],
        1,
    );
    draw_text(
        &mut img,
        OUTER_X as i32,
        (row2_label_y + 10) as i32,
        "BOTTOM ROW - TRUE HOLOGRAPHIC 3D (RAY-MARCHED PARALLAX + HORIZON SHADOW + AIRY THIN-FILM + SSS)",
        [96, 224, 212],
        1,
    );

    let t_total = Instant::now();
    let mut flat_stats = Vec::with_capacity(specs.len());
    let mut holo_stats = Vec::with_capacity(specs.len());

    for (ci, spec) in specs.iter().enumerate() {
        let x0 = OUTER_X + ci * (PANEL_W + COL_GAP);

        let flat = render_panel(spec, &cam, false);
        let holo = render_panel(spec, &cam, true);

        for py in 0..PANEL_H {
            for px in 0..PANEL_W {
                img.put_pixel((x0 + px) as u32, (row1_y + py) as u32, image::Rgb(flat.pixels[py * PANEL_W + px]));
                img.put_pixel((x0 + px) as u32, (row2_y + py) as u32, image::Rgb(holo.pixels[py * PANEL_W + px]));
            }
        }

        draw_panel_border(&mut img, x0, row1_y, PANEL_W, PANEL_H, [56, 48, 42]);
        draw_panel_border(&mut img, x0, row2_y, PANEL_W, PANEL_H, [42, 92, 98]);

        let top_badge = format!("{} - FLAT 2.5D", spec.title);
        let bot_badge = format!("{} - {}", spec.title, spec.subtitle);
        let top_bw = (top_badge.len() * 6 + 16).min(PANEL_W - 12);
        let bot_bw = (bot_badge.len() * 6 + 16).min(PANEL_W - 12);

        blend_rect(&mut img, x0 + 8, row1_y + 8, top_bw, 19, [10, 12, 16], 0.72);
        draw_text(&mut img, (x0 + 16) as i32, (row1_y + 14) as i32, &top_badge, [224, 196, 170], 1);

        blend_rect(&mut img, x0 + 8, row2_y + 8, bot_bw, 19, [8, 16, 20], 0.74);
        draw_text(&mut img, (x0 + 16) as i32, (row2_y + 14) as i32, &bot_badge, [160, 245, 236], 1);

        let flat_pill = format!(
            "2.5D  {:.0} MS  |  RMS {:.2}  |  DR {:.1}X",
            flat.render_ms, flat.rms_contrast, flat.p95_p05_ratio
        );
        let holo_pill = format!(
            "HOLO3D  {:.0} MS  |  HIT {:.1}%  |  SHAD {:.1}%  |  RMS {:.2}  |  DR {:.1}X",
            holo.render_ms, holo.hit_rate, holo.shadow_occ_pct, holo.rms_contrast, holo.p95_p05_ratio
        );
        let fpw = (flat_pill.len() * 6 + 14).min(PANEL_W - 16);
        let hpw = (holo_pill.len() * 6 + 14).min(PANEL_W - 16);
        blend_rect(&mut img, x0 + 8, row1_y + PANEL_H - 25, fpw, 17, [10, 12, 16], 0.74);
        draw_text(&mut img, (x0 + 15) as i32, (row1_y + PANEL_H - 20) as i32, &flat_pill, [215, 222, 230], 1);
        blend_rect(&mut img, x0 + 8, row2_y + PANEL_H - 25, hpw, 17, [8, 16, 20], 0.76);
        draw_text(&mut img, (x0 + 15) as i32, (row2_y + PANEL_H - 20) as i32, &holo_pill, [188, 248, 242], 1);

        let mid_tag = format!(
            "DELTA RMS {:+.2}  |  DR {:+.1}X",
            holo.rms_contrast - flat.rms_contrast,
            holo.p95_p05_ratio - flat.p95_p05_ratio
        );
        draw_text(
            &mut img,
            (x0 + PANEL_W - (mid_tag.len() * 6) - 4) as i32,
            (row1_y + PANEL_H + 8) as i32,
            &mid_tag,
            [128, 198, 194],
            1,
        );

        flat_stats.push(flat);
        holo_stats.push(holo);
    }

    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let avg_flat_ms: f64 = flat_stats.iter().map(|s| s.render_ms).sum::<f64>();
    let avg_holo_ms: f64 = holo_stats.iter().map(|s| s.render_ms).sum::<f64>();
    let avg_hit: f64 = holo_stats.iter().map(|s| s.hit_rate).sum::<f64>() / holo_stats.len() as f64;
    let avg_occ: f64 = holo_stats.iter().map(|s| s.shadow_occ_pct).sum::<f64>() / holo_stats.len() as f64;
    let avg_flat_rms: f64 = flat_stats.iter().map(|s| s.rms_contrast).sum::<f64>() / flat_stats.len() as f64;
    let avg_holo_rms: f64 = holo_stats.iter().map(|s| s.rms_contrast).sum::<f64>() / holo_stats.len() as f64;
    let avg_flat_dr: f64 = flat_stats.iter().map(|s| s.p95_p05_ratio).sum::<f64>() / flat_stats.len() as f64;
    let avg_holo_dr: f64 = holo_stats.iter().map(|s| s.p95_p05_ratio).sum::<f64>() / holo_stats.len() as f64;

    fill_rect(&mut img, OUTER_X, footer_y, IMG_W - 2 * OUTER_X, FOOTER_H - 6, [18, 24, 33]);
    draw_panel_border(&mut img, OUTER_X, footer_y, IMG_W - 2 * OUTER_X, FOOTER_H - 6, [38, 52, 68]);

    let summary_line1 = format!(
        "TELEMETRY  |  TOTAL {:.0} MS  (FLAT {:.0} MS, HOLO3D {:.0} MS)  |  AVG HIT RATE {:.1}%  |  AVG SHADOW OCCLUSION {:.1}%",
        total_ms, avg_flat_ms, avg_holo_ms, avg_hit, avg_occ
    );
    let summary_line2 = format!(
        "CONTRAST   |  MEAN RMS: FLAT {:.3} VS HOLO3D {:.3} ({:.2}X)  |  P95/P05 DR: FLAT {:.2}X VS HOLO3D {:.2}X ({:.2}X)",
        avg_flat_rms,
        avg_holo_rms,
        avg_holo_rms / avg_flat_rms.max(1e-6),
        avg_flat_dr,
        avg_holo_dr,
        avg_holo_dr / avg_flat_dr.max(1e-6),
    );
    draw_text(&mut img, (OUTER_X + 14) as i32, (footer_y + 9) as i32, &summary_line1, [224, 234, 244], 1);
    draw_text(&mut img, (OUTER_X + 14) as i32, (footer_y + 22) as i32, &summary_line2, [118, 232, 220], 1);

    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    img.save(&out_path).expect("save crystal_holo3d_compare.png");

    println!("saved {} ({}x{})", out_path.display(), IMG_W, IMG_H);
    println!("total_ms={total_ms:.2} flat_ms={avg_flat_ms:.2} holo3d_ms={avg_holo_ms:.2}");
    for (i, spec) in specs.iter().enumerate() {
        let f = &flat_stats[i];
        let h = &holo_stats[i];
        println!(
            "{}: flat_ms={:.1} holo_ms={:.1} hit_rate={:.2}% shadow_occ={:.2}% flat_lum={:.4} holo_lum={:.4} flat_rms={:.4} holo_rms={:.4} flat_dr={:.2}x holo_dr={:.2}x",
            spec.title,
            f.render_ms,
            h.render_ms,
            h.hit_rate,
            h.shadow_occ_pct,
            f.mean_lum,
            h.mean_lum,
            f.rms_contrast,
            h.rms_contrast,
            f.p95_p05_ratio,
            h.p95_p05_ratio,
        );
    }
    println!(
        "SUMMARY: avg_hit={:.2}% avg_shadow_occ={:.2}% mean_rms_ratio={:.3}x ({:.3} vs {:.3}) mean_dr_ratio={:.3}x ({:.2}x vs {:.2}x)",
        avg_hit,
        avg_occ,
        avg_holo_rms / avg_flat_rms.max(1e-6),
        avg_holo_rms,
        avg_flat_rms,
        avg_holo_dr / avg_flat_dr.max(1e-6),
        avg_holo_dr,
        avg_flat_dr,
    );
}
