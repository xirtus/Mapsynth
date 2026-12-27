// SPDX-License-Identifier: MPL-2.0
//! Render a crisp 3-zoom Bedouin multi-ply yarn macro showcase + weave comparison sheet.
//!
//! Run:
//! `cargo run --release --example weave_micro`
//! Optional output path argument:
//! `cargo run --release --example weave_micro -- path/to/out.png`

use mapsynth::field::par_rows;
use mapsynth::holo::{HoloSample, dot3, lerp3, norm3};
use mapsynth::material::to_srgb;
use mapsynth::weave_micro::{WeaveParams, WeavePattern, look};
use std::path::Path;

const TOP_SIZE: usize = 420;
const BOT_W: usize = 420;
const BOT_H: usize = 260;
const PAD: usize = 16;
const HEADER_H: usize = 36;
const LABEL_H: usize = 24;

fn glyph(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x11, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        _ => [0x00; 7],
    }
}

fn draw_text(img: &mut image::RgbImage, x0: usize, y0: usize, s: &str, scale: usize, color: [u8; 3]) {
    let mut cx = x0;
    for ch in s.chars() {
        let rows = glyph(ch.to_ascii_uppercase());
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + ry * scale + sy;
                            if px < img.width() as usize && py < img.height() as usize {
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

/// Charlie / Conty-Kulla-inspired grazing wool sheen + soft angled window + warm key light.
fn shade(s: HoloSample, shadow: f32, v: [f32; 3], l_key: [f32; 3], l_win: [f32; 3]) -> [f32; 3] {
    let n = s.normal;
    let ndv = dot3(n, v).clamp(0.02, 1.0);
    let r = s.rough.clamp(0.18, 0.99);
    let a = r * r;
    let a2 = a * a;

    // Warm key light (raking from upper-right to sculpt every twisted ply)
    let ndl_k = dot3(n, l_key).max(0.0);
    let h_k = norm3([l_key[0] + v[0], l_key[1] + v[1], l_key[2] + v[2]]);
    let ndh_k = dot3(n, h_k).max(0.0);
    let denom_k = ndh_k * ndh_k * (a2 - 1.0) + 1.0;
    let d_k = a2 / (std::f32::consts::PI * denom_k * denom_k).max(1e-5);
    let fres_k = 0.022 + 0.978 * (1.0 - dot3(v, h_k).max(0.0)).powi(5);
    let spec_k = (d_k * fres_k * 0.13 * ndl_k).clamp(0.0, 0.36);

    // Cool angled window fill (soft overhead-left)
    let ndl_w = dot3(n, l_win).max(0.0);
    let wrap_w = (dot3(n, l_win) * 0.55 + 0.45).max(0.0);
    let wrap_k = (dot3(n, l_key) * 0.85 + 0.15).max(0.0);

    // Dye-tinted wool cuticle specular & soft grazing fuzzy wool halo (no chalky white outlines)
    let max_c = s.albedo[0].max(s.albedo[1]).max(s.albedo[2]).max(1e-4);
    let dye_hue = [
        (s.albedo[0] / max_c).clamp(0.0, 1.0),
        (s.albedo[1] / max_c).clamp(0.0, 1.0),
        (s.albedo[2] / max_c).clamp(0.0, 1.0),
    ];
    let spec_tint = lerp3([1.0, 1.0, 1.0], dye_hue, 0.42);
    let grazing = (1.0 - ndv).powf(2.15);
    let sheen = grazing * (0.18 + 0.88 * s.glint) * (0.34 + 0.66 * s.open);
    let sheen_col = lerp3(s.albedo, dye_hue, 0.28);
    let sheen_soft = lerp3(sheen_col, [0.90, 0.86, 0.78], 0.10);

    let key_rgb = [1.75, 1.54, 1.30];
    let win_rgb = [0.50, 0.58, 0.74];
    let amb_rgb = [0.10, 0.11, 0.13];

    let ao = 0.10 + 0.90 * s.open;
    let lit_k = wrap_k * (0.18 + 0.82 * shadow);
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let diff = s.albedo[c]
            * (key_rgb[c] * lit_k * (0.28 + 0.72 * s.open)
                + win_rgb[c] * (wrap_w * 0.55 + ndl_w * 0.25) * ao
                + amb_rgb[c] * ao);
        let sp = key_rgb[c] * spec_k * spec_tint[c] * shadow;
        let sh = sheen_soft[c] * sheen * (0.58 * key_rgb[c] + 0.42 * win_rgb[c]);
        let lin = (diff + sp + sh).max(0.0);
        // Balanced ACES-style curve preserving deep indigo, crimson, and creamy wool contrast
        let tm = (lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14);
        out[c] = to_srgb(tm.clamp(0.0, 1.0));
    }
    out
}

fn render_panel(
    pattern: WeavePattern,
    params: &WeaveParams,
    center: [f32; 2],
    width_m: f32,
    pw: usize,
    ph: usize,
) -> Vec<[u8; 3]> {
    let px = width_m / pw as f32;
    let height_m = px * ph as f32;
    let x0 = center[0] - 0.5 * width_m;
    let y0 = center[1] - 0.5 * height_m;

    let l_key = norm3([0.74, -0.32, 0.59]);
    let l_win = norm3([-0.58, -0.38, 0.72]);
    let v = [0.0, 0.0, 1.0];

    let mut samples = vec![HoloSample::default(); pw * ph];
    par_rows(&mut samples, pw, |y, row| {
        let wy = y0 + (y as f32 + 0.5) * px;
        for (x, out) in row.iter_mut().enumerate() {
            let wx = x0 + (x as f32 + 0.5) * px;
            // Light 2x2 sub-pixel supersampling for silky crisp twisted yarn edges
            let o = 0.25 * px;
            let s0 = look(pattern, [wx - o, wy - o], px, params);
            let s1 = look(pattern, [wx + o, wy - o], px, params);
            let s2 = look(pattern, [wx - o, wy + o], px, params);
            let s3 = look(pattern, [wx + o, wy + o], px, params);
            *out = HoloSample {
                albedo: [
                    0.25 * (s0.albedo[0] + s1.albedo[0] + s2.albedo[0] + s3.albedo[0]),
                    0.25 * (s0.albedo[1] + s1.albedo[1] + s2.albedo[1] + s3.albedo[1]),
                    0.25 * (s0.albedo[2] + s1.albedo[2] + s2.albedo[2] + s3.albedo[2]),
                ],
                normal: norm3([
                    s0.normal[0] + s1.normal[0] + s2.normal[0] + s3.normal[0],
                    s0.normal[1] + s1.normal[1] + s2.normal[1] + s3.normal[1],
                    s0.normal[2] + s1.normal[2] + s2.normal[2] + s3.normal[2],
                ]),
                rough: 0.25 * (s0.rough + s1.rough + s2.rough + s3.rough),
                metal: 0.0,
                height: 0.25 * (s0.height + s1.height + s2.height + s3.height),
                edge_sdf: 0.25 * (s0.edge_sdf + s1.edge_sdf + s2.edge_sdf + s3.edge_sdf),
                open: 0.25 * (s0.open + s1.open + s2.open + s3.open),
                glint: 0.25 * (s0.glint + s1.glint + s2.glint + s3.glint),
                layer_id: s0.layer_id,
            };
        }
    });

    // Fast screen-space self-shadow march along key light direction
    let mut rgb = vec![[0_u8; 3]; pw * ph];
    let step_dx = l_key[0] / l_key[2].max(0.25);
    let step_dy = l_key[1] / l_key[2].max(0.25);
    par_rows(&mut rgb, pw, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let s = samples[y * pw + x];
            let mut sh = 1.0_f32;
            let march_steps = 8;
            for k in 1..=march_steps {
                let t = k as f32 * 1.4;
                let sx = x as f32 + step_dx * t;
                let sy = y as f32 + step_dy * t;
                let ix = sx.round() as i32;
                let iy = sy.round() as i32;
                if ix < 0 || ix >= pw as i32 || iy < 0 || iy >= ph as i32 {
                    break;
                }
                let ray_h = s.height + (t * px) * (l_key[2] / (l_key[0] * l_key[0] + l_key[1] * l_key[1]).sqrt().max(0.1));
                let surf_h = samples[iy as usize * pw + ix as usize].height;
                let occ = (surf_h - ray_h) / (0.18 * params.yarn_pitch_m).max(1e-5);
                if occ > 0.0 {
                    sh = sh.min((1.0 - occ * 0.72).clamp(0.18, 1.0));
                }
            }
            let c = shade(s, sh, v, l_key, l_win);
            *out = [
                (c[0] * 255.0 + 0.5) as u8,
                (c[1] * 255.0 + 0.5) as u8,
                (c[2] * 255.0 + 0.5) as u8,
            ];
        }
    });
    rgb
}

fn blit(
    canvas: &mut image::RgbImage,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    pixels: &[[u8; 3]],
    label: &str,
    scale_text: &str,
    bar_px: usize,
) {
    // Crisp 1 px subtle border frame
    for x in 0..pw + 2 {
        canvas.put_pixel((x0 + x - 1) as u32, (y0 - 1) as u32, image::Rgb([70, 74, 82]));
        canvas.put_pixel((x0 + x - 1) as u32, (y0 + ph) as u32, image::Rgb([70, 74, 82]));
    }
    for y in 0..ph {
        canvas.put_pixel((x0 - 1) as u32, (y0 + y) as u32, image::Rgb([70, 74, 82]));
        canvas.put_pixel((x0 + pw) as u32, (y0 + y) as u32, image::Rgb([70, 74, 82]));
        for x in 0..pw {
            canvas.put_pixel((x0 + x) as u32, (y0 + y) as u32, image::Rgb(pixels[y * pw + x]));
        }
    }
    // Minimalist scale bar bottom-right of each panel
    let bx1 = x0 + pw - 12;
    let bx0 = bx1.saturating_sub(bar_px.min(pw / 2));
    let by = y0 + ph - 12;
    for x in bx0..=bx1 {
        for dy in -1..=2 {
            let py = (by as i32 + dy) as u32;
            let col = if dy == 0 || dy == 1 { [242, 238, 228] } else { [20, 22, 28] };
            canvas.put_pixel(x as u32, py, image::Rgb(col));
        }
    }
    draw_text(canvas, x0 + 2, y0 + ph + 7, label, 2, [226, 224, 218]);
    let st_w = scale_text.len() * 12;
    draw_text(canvas, x0 + pw.saturating_sub(st_w), y0 + ph + 7, scale_text, 2, [158, 166, 178]);
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "docs/amok/sem-micro-holo/assets/weave_micro_sheet.png".to_string());
    if let Some(parent) = Path::new(&out_path).parent() {
        std::fs::create_dir_all(parent).expect("create output directory");
    }

    let cw = PAD * 4 + TOP_SIZE * 3;
    let ch = HEADER_H + TOP_SIZE + LABEL_H + PAD + BOT_H + LABEL_H + PAD;
    let mut canvas = image::RgbImage::from_pixel(cw as u32, ch as u32, image::Rgb([22, 24, 29]));

    draw_text(
        &mut canvas,
        PAD,
        12,
        "MAPSYNTH WEAVE MICRO-CT  3-PLY TWISTED YARN ENGINE",
        2,
        [232, 228, 216],
    );

    let bedouin_params = WeaveParams {
        yarn_pitch_m: 0.004,
        ply_count: 3,
        twist_turns_per_m: 180.0,
        wear: 0.12,
        wet: 0.0,
        fuzz: 0.45,
        seed: 7,
    };

    // Center right on a diamond medallion (tile 48x56 pitches = 0.192 x 0.224 m)
    let tile_cx = 24.0 * bedouin_params.yarn_pitch_m;
    let tile_cy = 28.0 * bedouin_params.yarn_pitch_m;
    // Macro view targets the stepped ivory/navy/madder-red diagonal border
    let macro_cx = (24.0 + 7.5) * bedouin_params.yarn_pitch_m;
    let macro_cy = (28.0 + 7.5) * bedouin_params.yarn_pitch_m;

    let top_panels: [(&str, &str, [f32; 2], f32, f32); 3] = [
        ("BEDOUIN RUG", "0.40M", [tile_cx, tile_cy], 0.40, 0.10),
        ("MOTIF CLOSE-UP", "0.12M", [tile_cx, tile_cy], 0.12, 0.02),
        ("3-PLY MACRO", "0.025M", [macro_cx, macro_cy], 0.025, 0.005),
    ];

    for (idx, (lbl, st, center, width, bar_m)) in top_panels.iter().enumerate() {
        let px_buf = render_panel(
            WeavePattern::BedouinDiamond,
            &bedouin_params,
            *center,
            *width,
            TOP_SIZE,
            TOP_SIZE,
        );
        let bar_px = ((*bar_m / *width) * TOP_SIZE as f32).round() as usize;
        blit(
            &mut canvas,
            PAD + idx * (TOP_SIZE + PAD),
            HEADER_H,
            TOP_SIZE,
            TOP_SIZE,
            &px_buf,
            lbl,
            st,
            bar_px,
        );
    }

    let bot_y = HEADER_H + TOP_SIZE + LABEL_H + PAD;
    let bot_specs: [(WeavePattern, WeaveParams, &str, &str, [f32; 2], f32, f32); 3] = [
        (
            WeavePattern::HerringboneWool,
            WeaveParams { yarn_pitch_m: 0.0028, ply_count: 3, twist_turns_per_m: 220.0, fuzz: 0.50, seed: 11, ..bedouin_params },
            "HERRINGBONE WOOL",
            "0.05M",
            [0.022, 0.015],
            0.05,
            0.01,
        ),
        (
            WeavePattern::TwillDenim,
            WeaveParams { yarn_pitch_m: 0.0022, ply_count: 3, twist_turns_per_m: 280.0, fuzz: 0.25, wear: 0.22, seed: 23, ..bedouin_params },
            "TWILL DENIM",
            "0.04M",
            [0.020, 0.012],
            0.04,
            0.01,
        ),
        (
            WeavePattern::KilimStripe,
            WeaveParams { yarn_pitch_m: 0.0036, ply_count: 3, twist_turns_per_m: 190.0, fuzz: 0.42, seed: 31, ..bedouin_params },
            "KILIM STRIPE",
            "0.08M",
            [0.032, 0.046],
            0.08,
            0.02,
        ),
    ];

    for (idx, (pat, prm, lbl, st, center, width, bar_m)) in bot_specs.iter().enumerate() {
        let px_buf = render_panel(*pat, prm, *center, *width, BOT_W, BOT_H);
        let bar_px = ((*bar_m / *width) * BOT_W as f32).round() as usize;
        blit(
            &mut canvas,
            PAD + idx * (BOT_W + PAD),
            bot_y,
            BOT_W,
            BOT_H,
            &px_buf,
            lbl,
            st,
            bar_px,
        );
    }

    canvas.save(&out_path).expect("save showcase PNG");
    println!("Saved {out_path} ({cw}x{ch})");
}
