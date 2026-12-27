// SPDX-License-Identifier: MPL-2.0
//! Render a crisp 4x3 multi-zoom terrain micro-geometry showcase sheet.
//!
//! Rows: WindSand, FissuredBasalt, CrackedPlaya, GravelAlluvium.
//! Columns: 2.00 m (far), 0.50 m (mid), 0.12 m (macro).
//!
//! Run:
//! `cargo run --release --example terrain_micro`
//! Optional output path:
//! `cargo run --release --example terrain_micro -- path/to/out.png`

use mapsynth::field::par_rows;
use mapsynth::holo::{HoloSample, dot3, norm3};
use mapsynth::material::to_srgb;
use mapsynth::terrain_micro::{TerrainMicroKind, TerrainMicroParams, look};
use std::path::Path;

const PANEL_W: usize = 360;
const PANEL_H: usize = 270;
const PAD: usize = 16;
const HEADER_H: usize = 42;
const COL_HDR_H: usize = 24;
const ROW_LABEL_W: usize = 152;
const SCALE_LBL_H: usize = 18;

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
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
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

fn shade(s: HoloSample, shadow: f32, v: [f32; 3], l_key: [f32; 3], l_sky: [f32; 3]) -> [f32; 3] {
    let n = s.normal;
    let ndl_k = dot3(n, l_key).max(0.0);
    let ndl_s = (dot3(n, l_sky) * 0.55 + 0.45).max(0.0);

    let r = s.rough.clamp(0.14, 0.99);
    let a = r * r;
    let a2 = a * a;
    let h = norm3([l_key[0] + v[0], l_key[1] + v[1], l_key[2] + v[2]]);
    let ndh = dot3(n, h).max(0.0);
    let vdh = dot3(v, h).max(0.0);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (std::f32::consts::PI * denom * denom).max(1.0e-5);
    let om = 1.0 - vdh;
    let om2 = om * om;
    let fres = 0.04 + 0.96 * (om2 * om2 * om);
    let spec = (d_ggx * fres * 0.22 * ndl_k).clamp(0.0, 1.2);

    // Subtle quartz/cleavage sparkle glint
    let sparkle = s.glint * (0.25 + 0.75 * ndl_k) * shadow * 0.55;

    let key_rgb = [1.85, 1.56, 1.22];
    let sky_rgb = [0.36, 0.44, 0.58];
    let amb_rgb = [0.09, 0.10, 0.12];

    let ao = 0.10 + 0.90 * s.open;
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let diff = s.albedo[c]
            * (key_rgb[c] * ndl_k * shadow * (0.35 + 0.65 * s.open)
                + sky_rgb[c] * ndl_s * ao
                + amb_rgb[c] * ao);
        let sp = key_rgb[c] * (spec * shadow + sparkle);
        let lin = (diff + sp).max(0.0);
        // ACES filmic tone curve
        let tm = (lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14);
        out[c] = to_srgb(tm.clamp(0.0, 1.0));
    }
    out
}

fn render_panel(
    kind: TerrainMicroKind,
    params: &TerrainMicroParams,
    center: [f32; 2],
    width_m: f32,
) -> Vec<[u8; 3]> {
    let px = width_m / PANEL_W as f32;
    let height_m = px * PANEL_H as f32;
    let x0 = center[0] - 0.5 * width_m;
    let y0 = center[1] - 0.5 * height_m;

    // Low grazing desert sun (sculpts wind ripples, basalt fissures, curled playa rims, wet pebbles)
    let l_key = norm3([0.82, -0.34, 0.45]);
    let l_sky = norm3([-0.38, 0.45, 0.81]);
    let v = [0.0, 0.0, 1.0];

    let mut samples = vec![HoloSample::default(); PANEL_W * PANEL_H];
    par_rows(&mut samples, PANEL_W, |y, row| {
        let py = y0 + (y as f32 + 0.5) * px;
        for (x, out) in row.iter_mut().enumerate() {
            let pxx = x0 + (x as f32 + 0.5) * px;
            *out = look(kind, [pxx, py], px, params);
        }
    });

    // Ray-marched horizon shadows across the height buffer
    let horiz_len = (l_key[0] * l_key[0] + l_key[1] * l_key[1]).sqrt().max(1.0e-4);
    let dir_x = l_key[0] / horiz_len;
    let dir_y = l_key[1] / horiz_len;
    let slope_sun = l_key[2] / horiz_len;
    let max_steps = 28;
    let soft_h = (params.relief_m * 0.25).max(0.002);

    let mut rgb = vec![[0_u8; 3]; PANEL_W * PANEL_H];
    par_rows(&mut rgb, PANEL_W, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let s = samples[y * PANEL_W + x];
            let mut sh = 1.0_f32;
            for k in 1..=max_steps {
                let dist_px = k as f32 * 1.35;
                let ix = (x as f32 + dir_x * dist_px).round() as i32;
                let iy = (y as f32 + dir_y * dist_px).round() as i32;
                if ix < 0 || ix >= PANEL_W as i32 || iy < 0 || iy >= PANEL_H as i32 {
                    break;
                }
                let ray_h = s.height + (dist_px * px) * slope_sun;
                let surf_h = samples[iy as usize * PANEL_W + ix as usize].height;
                let occ = (surf_h - ray_h) / soft_h;
                if occ > 0.0 {
                    sh = sh.min((1.0 - occ * 0.72).clamp(0.14, 1.0));
                }
            }
            let c = shade(s, sh, v, l_key, l_sky);
            *out = [
                (c[0] * 255.0 + 0.5) as u8,
                (c[1] * 255.0 + 0.5) as u8,
                (c[2] * 255.0 + 0.5) as u8,
            ];
        }
    });
    rgb
}

fn blit_panel(
    canvas: &mut image::RgbImage,
    x0: usize,
    y0: usize,
    pixels: &[[u8; 3]],
    bar_px: usize,
    scale_text: &str,
) {
    for x in 0..PANEL_W + 2 {
        canvas.put_pixel((x0 + x - 1) as u32, (y0 - 1) as u32, image::Rgb([72, 76, 84]));
        canvas.put_pixel((x0 + x - 1) as u32, (y0 + PANEL_H) as u32, image::Rgb([72, 76, 84]));
    }
    for y in 0..PANEL_H {
        canvas.put_pixel((x0 - 1) as u32, (y0 + y) as u32, image::Rgb([72, 76, 84]));
        canvas.put_pixel((x0 + PANEL_W) as u32, (y0 + y) as u32, image::Rgb([72, 76, 84]));
        for x in 0..PANEL_W {
            canvas.put_pixel((x0 + x) as u32, (y0 + y) as u32, image::Rgb(pixels[y * PANEL_W + x]));
        }
    }
    // Crisp scale bar bottom-right
    let bx1 = x0 + PANEL_W - 10;
    let bx0 = bx1.saturating_sub(bar_px.min(PANEL_W / 2));
    let by = y0 + PANEL_H - 10;
    for x in bx0..=bx1 {
        for dy in -1..=2 {
            let py = (by as i32 + dy) as u32;
            let col = if dy == 0 || dy == 1 { [244, 240, 232] } else { [18, 20, 24] };
            canvas.put_pixel(x as u32, py, image::Rgb(col));
        }
    }
    let st_w = scale_text.len() * 6;
    draw_text(canvas, bx1.saturating_sub(st_w), y0 + PANEL_H + 5, scale_text, 1, [168, 176, 188]);
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "docs/amok/sem-micro-holo/assets/terrain_micro_sheet.png".to_string());
    if let Some(parent) = Path::new(&out_path).parent() {
        std::fs::create_dir_all(parent).expect("create output directory");
    }

    let cw = PAD + ROW_LABEL_W + (PANEL_W + PAD) * 3;
    let ch = HEADER_H + COL_HDR_H + (PANEL_H + SCALE_LBL_H + PAD) * 4;
    let mut canvas = image::RgbImage::from_pixel(cw as u32, ch as u32, image::Rgb([20, 22, 27]));

    draw_text(
        &mut canvas,
        PAD,
        14,
        "MAPSYNTH TERRAIN MICRO  MULTI-ZOOM SHOWCASE (W4-D)",
        2,
        [236, 232, 222],
    );

    let zooms: [(&str, f32, f32, &str); 3] = [
        ("2.00 M FAR", 2.00, 0.50, "50 CM"),
        ("0.50 M MID", 0.50, 0.10, "10 CM"),
        ("0.12 M MACRO", 0.12, 0.02, "2 CM"),
    ];

    for (col, (hdr, _, _, _)) in zooms.iter().enumerate() {
        let px_x = PAD + ROW_LABEL_W + col * (PANEL_W + PAD);
        draw_text(&mut canvas, px_x, HEADER_H + 4, hdr, 2, [205, 210, 218]);
    }

    let rows: [(TerrainMicroKind, &str, &str, [f32; 2]); 4] = [
        (TerrainMicroKind::WindSand, "WIND SAND", "ROUGH 0.95", [0.42, 0.31]),
        (TerrainMicroKind::FissuredBasalt, "FISSURED BASALT", "KURT > 15", [0.22, 0.28]),
        (TerrainMicroKind::CrackedPlaya, "CRACKED PLAYA", "CUPPED PLATES", [0.24, 0.19]),
        (TerrainMicroKind::GravelAlluvium, "GRAVEL ALLUVIUM", "WET RIMS", [0.15, 0.11]),
    ];

    for (row_idx, (kind, title, sub, center)) in rows.iter().enumerate() {
        let pr = TerrainMicroParams::preset(*kind);
        let y0 = HEADER_H + COL_HDR_H + row_idx * (PANEL_H + SCALE_LBL_H + PAD);
        draw_text(&mut canvas, PAD, y0 + 18, title, 1, [238, 232, 220]);
        draw_text(&mut canvas, PAD, y0 + 36, sub, 1, [146, 158, 174]);
        draw_text(
            &mut canvas,
            PAD,
            y0 + 54,
            &format!("SCALE {:.2} M", pr.scale_m),
            1,
            [118, 128, 142],
        );

        for (col_idx, (_, width_m, bar_m, bar_lbl)) in zooms.iter().enumerate() {
            let x0 = PAD + ROW_LABEL_W + col_idx * (PANEL_W + PAD);
            let buf = render_panel(*kind, &pr, *center, *width_m);
            let bar_px = ((*bar_m / *width_m) * PANEL_W as f32).round() as usize;
            blit_panel(&mut canvas, x0, y0, &buf, bar_px, bar_lbl);
        }
    }

    canvas.save(&out_path).expect("save showcase PNG");
    println!("Saved {out_path} ({cw}x{ch})");
}
