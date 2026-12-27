// SPDX-License-Identifier: MPL-2.0
//! Render a 3-zoom × 2-variant showcase sheet of the procedural PCB material.
//!
//! Usage:
//!   `cargo run --release --example pcb -- [OUT.png]`
//! Default output: `docs/amok/sem-micro-holo/assets/pcb_sheet.png`

use mapsynth::holo::{dot3, hash3, lerp3, norm3, ss, three_f32};
use mapsynth::material::to_srgb;
use mapsynth::pcb::{PcbParams, look};
use std::path::Path;

const TILE_PX: usize = 512;
const GAP: usize = 16;
const HEADER_H: usize = 40;
const ROW_LABEL_H: usize = 26;

#[inline]
fn aces(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

#[inline]
fn fresnel_schlick(cos_t: f32, f0: [f32; 3]) -> [f32; 3] {
    let k = (1.0 - cos_t.clamp(0.0, 1.0)).powi(5);
    [
        f0[0] + (1.0 - f0[0]) * k,
        f0[1] + (1.0 - f0[1]) * k,
        f0[2] + (1.0 - f0[2]) * k,
    ]
}

#[inline]
fn d_ggx(ndh: f32, rough: f32) -> f32 {
    let a = (rough * rough).max(0.002);
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * d * d).max(1e-6)
}

#[inline]
fn g_smith(ndv: f32, ndl: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) / 8.0;
    let gv = ndv / (ndv * (1.0 - k) + k).max(1e-5);
    let gl = ndl / (ndl * (1.0 - k) + k).max(1e-5);
    gv * gl
}

/// Studio softbox environment reflection so gold pads & glossy solder-mask bevels read realistically.
fn studio_env(r: [f32; 3]) -> [f32; 3] {
    let z = r[2].max(0.0);
    // Dark rich studio dome with warm-white softbox gradient so metallic gold stays saturated.
    let mut env = lerp3([0.05, 0.06, 0.08], [0.22, 0.24, 0.27], z.powf(0.7));
    // Overhead softbox reflection ribbon (angled slightly for natural roll-off across gold pads)
    let sb1 = ss(0.45, 0.92, dot3(r, norm3([-0.34, 0.44, 0.83])));
    env = [env[0] + sb1 * 0.92, env[1] + sb1 * 0.86, env[2] + sb1 * 0.74];
    // Cool rim strip on opposite quadrant
    let sb2 = ss(0.66, 0.95, dot3(r, norm3([0.65, -0.45, 0.61])));
    env = [env[0] + sb2 * 0.48, env[1] + sb2 * 0.56, env[2] + sb2 * 0.70];
    // Subtle dark band for crisp metallic reflection contrast
    let band = (-((r[2] - 0.16).powi(2)) / 0.018).exp();
    [env[0] + band * 0.12, env[1] + band * 0.14, env[2] + band * 0.18]
}

fn shade_pcb(p: &PcbParams, x: f32, y: f32, px: f32) -> [f32; 3] {
    let s = look(p, x, y, px);
    let n = s.normal;
    let v = norm3([0.0, -0.18, 0.98]); // slightly tilted inspection camera
    let ndv = dot3(n, v).max(1e-4);

    let f0 = lerp3([0.04, 0.04, 0.04], s.albedo, s.metal);
    let diff_col = [
        s.albedo[0] * (1.0 - s.metal),
        s.albedo[1] * (1.0 - s.metal),
        s.albedo[2] * (1.0 - s.metal),
    ];

    let mut color = [0.0_f32; 3];

    // Two balanced studio lights: warm raking key + cool fill/rim.
    let lights = [
        (norm3([-0.62, 0.54, 0.57]), [1.85_f32, 1.72, 1.52]),
        (norm3([0.68, -0.50, 0.54]), [0.55_f32, 0.64, 0.78]),
    ];

    for (l_dir, l_rad) in lights {
        let ndl = dot3(n, l_dir).max(0.0);
        if ndl <= 0.0 {
            continue;
        }
        let h = norm3([l_dir[0] + v[0], l_dir[1] + v[1], l_dir[2] + v[2]]);
        let ndh = dot3(n, h).max(0.0);
        let hdv = dot3(h, v).max(0.0);

        let d = d_ggx(ndh, s.rough);
        let g = g_smith(ndv, ndl, s.rough);
        let f = fresnel_schlick(hdv, f0);
        let denom = (4.0 * ndv * ndl).max(1e-4);

        let spec = [d * g * f[0] / denom, d * g * f[1] / denom, d * g * f[2] / denom];
        let kd = [1.0 - f[0], 1.0 - f[1], 1.0 - f[2]];

        // Subtle solder-mask sheen boost on dielectric bevels + glint sparkle on exposed metal.
        let coat_d = if s.metal < 0.25 { d_ggx(ndh, (s.rough * 0.65).max(0.07)) * 0.06 } else { 0.0 };
        let glint_boost = s.glint * (d_ggx(ndh, 0.14) * 0.04);

        let ao = 0.20 + 0.80 * s.open;
        for c in 0..3 {
            let diff = diff_col[c] * kd[c] / std::f32::consts::PI;
            color[c] += (diff * ao + spec[c] * (0.45 + 0.55 * s.open) + coat_d + glint_boost * f0[c]) * l_rad[c] * ndl;
        }
    }

    // Specular environment reflection (makes ENIG gold & glossy copper bevels shine).
    let r_vec = norm3([
        2.0 * ndv * n[0] - v[0],
        2.0 * ndv * n[1] - v[1],
        2.0 * ndv * n[2] - v[2],
    ]);
    let env_spec = studio_env(r_vec);
    let f_env = fresnel_schlick(ndv, f0);
    let env_att = (1.0 - s.rough * 0.65).clamp(0.12, 1.0) * (0.18 + 0.82 * s.open);
    let env_diff = [0.22, 0.24, 0.28];
    for c in 0..3 {
        let k_spec = f_env[c] * env_att * (0.55 + 0.50 * s.metal);
        color[c] += diff_col[c] * env_diff[c] * s.open * 0.85 + env_spec[c] * k_spec;
    }

    color
}

/// Find the world-space center of a QFP IC macro tile (`tile_kind == 0`) near the origin,
/// returning `(block_cx, block_cy, flip_x, flip_y)`.
fn find_qfp_block(p: &PcbParams) -> (f32, f32, f32, f32) {
    let block_m = p.pitch_m * 8.0;
    let seed_i = p.seed as i32;
    let seed_rot = hash3(seed_i, 71, 13) & 3;
    for my in 0..2 {
        for mx in 0..2 {
            let quad_idx = ((mx & 1) + 2 * (my & 1)) as u32;
            let tile_kind = (quad_idx + seed_rot) & 3;
            if tile_kind == 0 {
                let bh = three_f32(hash3(mx, my, seed_i));
                let flip_x = if bh[0] > 0.5 { 1.0 } else { -1.0 };
                let flip_y = if bh[1] > 0.5 { 1.0 } else { -1.0 };
                let cx = (mx as f32 + 0.5) * block_m;
                let cy = (my as f32 + 0.5) * block_m;
                return (cx, cy, flip_x, flip_y);
            }
        }
    }
    (block_m * 0.5, block_m * 0.5, 1.0, 1.0)
}

fn render_tile(
    canvas: &mut image::RgbImage,
    ox: usize,
    oy: usize,
    p: &PcbParams,
    cx: f32,
    cy: f32,
    width_m: f32,
    scale_bar_m: f32,
    scale_label: &str,
) {
    let px_m = width_m / TILE_PX as f32;
    let half = width_m * 0.5;
    // 2x2 rotated-grid supersampling for crisp edges, bevels, and silkscreen.
    let offsets = [(-0.25_f32, -0.25_f32), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)];
    for j in 0..TILE_PX {
        for i in 0..TILE_PX {
            let mut acc = [0.0_f32; 3];
            for (du, dv) in offsets {
                let x = cx + ((i as f32 + 0.5 + du) / TILE_PX as f32) * width_m - half;
                let y = cy + ((j as f32 + 0.5 + dv) / TILE_PX as f32) * width_m - half;
                let c = shade_pcb(p, x, y, px_m * 0.78);
                acc[0] += c[0];
                acc[1] += c[1];
                acc[2] += c[2];
            }
            let lin = [acc[0] * 0.25 * 0.95, acc[1] * 0.25 * 0.95, acc[2] * 0.25 * 0.95];
            let rgb = [
                (to_srgb(aces(lin[0])) * 255.0 + 0.5) as u8,
                (to_srgb(aces(lin[1])) * 255.0 + 0.5) as u8,
                (to_srgb(aces(lin[2])) * 255.0 + 0.5) as u8,
            ];
            canvas.put_pixel((ox + i) as u32, (oy + j) as u32, image::Rgb(rgb));
        }
    }

    // Subtle crisp 1px border
    let border = image::Rgb([58, 64, 72]);
    for i in 0..TILE_PX {
        canvas.put_pixel((ox + i) as u32, oy as u32, border);
        canvas.put_pixel((ox + i) as u32, (oy + TILE_PX - 1) as u32, border);
        canvas.put_pixel(ox as u32, (oy + i) as u32, border);
        canvas.put_pixel((ox + TILE_PX - 1) as u32, (oy + i) as u32, border);
    }

    // Clean scale bar in bottom-right corner
    let bar_px = ((scale_bar_m / width_m) * TILE_PX as f32).round().max(12.0) as usize;
    let bx1 = ox + TILE_PX - 16;
    let bx0 = bx1.saturating_sub(bar_px);
    let by0 = oy + TILE_PX - 18;
    fill_rect(canvas, bx0.saturating_sub(8), by0.saturating_sub(18), bx1 + 8, by0 + 10, image::Rgb([14, 17, 22]), 0.72);
    fill_rect(canvas, bx0, by0, bx1, by0 + 3, image::Rgb([238, 242, 246]), 1.0);
    fill_rect(canvas, bx0, by0 - 3, bx0 + 2, by0 + 4, image::Rgb([238, 242, 246]), 1.0);
    fill_rect(canvas, bx1 - 2, by0 - 3, bx1, by0 + 4, image::Rgb([238, 242, 246]), 1.0);
    draw_text(canvas, bx0, by0 - 13, scale_label, 1, image::Rgb([235, 240, 245]));
}

fn fill_rect(img: &mut image::RgbImage, x0: usize, y0: usize, x1: usize, y1: usize, col: image::Rgb<u8>, alpha: f32) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    for y in y0..y1.min(h) {
        for x in x0..x1.min(w) {
            if alpha >= 0.999 {
                img.put_pixel(x as u32, y as u32, col);
            } else {
                let p = img.get_pixel(x as u32, y as u32).0;
                let mix = |a: u8, b: u8| ((a as f32) * (1.0 - alpha) + (b as f32) * alpha) as u8;
                img.put_pixel(x as u32, y as u32, image::Rgb([mix(p[0], col[0]), mix(p[1], col[1]), mix(p[2], col[2])]));
            }
        }
    }
}

fn glyph(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0; 7],
    }
}

fn draw_text(img: &mut image::RgbImage, x: usize, y: usize, text: &str, scale: usize, col: image::Rgb<u8>) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph(ch);
        for (ry, row) in g.iter().enumerate() {
            for rx in 0..5 {
                if (row >> (4 - rx)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y + ry * scale + sy;
                            if px < w && py < h {
                                img.put_pixel(px as u32, py as u32, col);
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "docs/amok/sem-micro-holo/assets/pcb_sheet.png".to_string());
    if let Some(parent) = Path::new(&out_path).parent() {
        std::fs::create_dir_all(parent).expect("create output directory");
    }

    let variants = [
        (
            "EMERALD GREEN + ENIG GOLD",
            PcbParams {
                defect_rate: 0.24,
                wear: 0.12,
                ..PcbParams::emerald_enig(42)
            },
        ),
        (
            "MATTE BLACK + ENIG GOLD",
            PcbParams {
                defect_rate: 0.20,
                wear: 0.10,
                ..PcbParams::matte_black_enig(137)
            },
        ),
    ];

    let col_labels = [
        ("OVERVIEW 8 CM", 0.08_f32, 0.02_f32, "2 CM"),
        ("ROUTING ZONE 2 CM", 0.02_f32, 0.005_f32, "5 MM"),
        ("MACRO 4 MM", 0.004_f32, 0.001_f32, "1 MM"),
    ];

    let width = GAP * 4 + TILE_PX * 3;
    let height = HEADER_H + GAP + variants.len() * (ROW_LABEL_H + TILE_PX + GAP);
    let mut canvas = image::RgbImage::from_pixel(width as u32, height as u32, image::Rgb([18, 21, 26]));

    for (ci, (label, _, _, _)) in col_labels.iter().enumerate() {
        let ox = GAP + ci * (TILE_PX + GAP);
        draw_text(&mut canvas, ox + 4, 14, label, 2, image::Rgb([205, 214, 224]));
    }

    for (ri, (vlabel, params)) in variants.iter().enumerate() {
        let row_y = HEADER_H + GAP + ri * (ROW_LABEL_H + TILE_PX + GAP);
        draw_text(&mut canvas, GAP + 4, row_y + 4, vlabel, 2, image::Rgb([238, 198, 112]));

        let (qcx, qcy, fx, fy) = find_qfp_block(params);
        let p = params.pitch_m;
        // Center choices tailored per zoom:
        // 1) Overview (8 cm): centered near the 4x4 block cluster
        // 2) Routing (2 cm): centered near the QFP/bus seam showing traces, vias, pour, pads
        // 3) Macro (4 mm): centered right on SMD gull-wing pads + teardrop fanout + via + FR-4 weave + silk
        let centers = [
            (qcx + p * 8.0, qcy + p * 8.0),
            (qcx + fx * p * 3.1, qcy + fy * p * 1.4),
            (qcx + fx * (-p * 2.22), qcy + fy * (-p * 0.25)),
        ];

        let tile_y = row_y + ROW_LABEL_H;
        for (ci, ((_, zoom_m, bar_m, bar_label), (cx, cy))) in col_labels.iter().zip(centers.iter()).enumerate() {
            let ox = GAP + ci * (TILE_PX + GAP);
            render_tile(&mut canvas, ox, tile_y, params, *cx, *cy, *zoom_m, *bar_m, bar_label);
        }
    }

    canvas.save(&out_path).expect("save pcb showcase sheet");
    println!("Wrote {out_path} ({width}x{height})");
}
