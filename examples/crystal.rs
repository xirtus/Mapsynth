// SPDX-License-Identifier: MPL-2.0
//! Render a 4x3 multi-zoom contact sheet (1.00 m far, 0.25 m mid, 0.06 m SEM-macro)
//! for Obsidian, Basalt, TealMineral, and Quartz using pure CPU ray-height shading.

use mapsynth::crystal::{look, CrystalKind, CrystalParams};
use mapsynth::field::par_rows;
use mapsynth::holo::{dot3, norm3, HoloSample};
use mapsynth::material::to_srgb;
use std::path::PathBuf;

const PANEL: usize = 320;
const GAP: usize = 8;
const HEADER: usize = 46;
const COLS: usize = 3;
const ROWS: usize = 4;

fn aces_tonemap(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

fn ggx_spec(n: [f32; 3], v: [f32; 3], l: [f32; 3], rough: f32, f0: f32) -> f32 {
    let h = norm3([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
    let ndh = dot3(n, h).max(0.0);
    let ndl = dot3(n, l).max(0.001);
    let ndv = dot3(n, v).max(0.001);
    let vdh = dot3(v, h).max(0.0);

    let a = (rough * rough).max(0.002);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (std::f32::consts::PI * denom * denom).max(1e-6);

    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let g1 = ndl / (ndl * (1.0 - k) + k);
    let g2 = ndv / (ndv * (1.0 - k) + k);

    let f = f0 + (1.0 - f0) * (1.0 - vdh).powi(5);
    (d * g1 * g2 * f) / (4.0 * ndl * ndv).max(1e-5)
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
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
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

fn shade_panel(kind: CrystalKind, span_m: f32) -> Vec<[u8; 3]> {
    let params = CrystalParams::preset(kind);
    let px = span_m / PANEL as f32;
    // Slight margin so shadow rays stay meaningful inside the evaluated heightfield.
    let mut samples = vec![HoloSample::default(); PANEL * PANEL];
    par_rows(&mut samples, PANEL, |y, row| {
        let py = (y as f32 + 0.5) * px;
        for (x, dst) in row.iter_mut().enumerate() {
            let ptx = (x as f32 + 0.5) * px;
            *dst = look(kind, [ptx, py, 0.0], [0.0, 0.0, 1.0], px, &params);
        }
    });

    // Balanced sunlit key + cool-neutral sky dome + authentic dielectric Fresnel reflections.
    let sun_dir = norm3([0.52, -0.38, 0.76]);
    let sun_col = [2.65f32, 2.50, 2.34];
    let fill_dir = norm3([-0.55, 0.65, 0.52]);
    let sky_col = [0.64f32, 0.72, 0.84];
    let bounce_col = match kind {
        CrystalKind::TealMineral => [0.05, 0.18, 0.18],
        CrystalKind::Quartz => [0.22, 0.21, 0.20],
        CrystalKind::Obsidian => [0.03, 0.035, 0.045],
        CrystalKind::Basalt => [0.10, 0.10, 0.10],
    };
    let view_dir = norm3([0.0, 0.08, 0.996]);
    let f0 = match kind {
        CrystalKind::Obsidian => 0.060,
        CrystalKind::TealMineral => 0.052,
        CrystalKind::Quartz => 0.046,
        CrystalKind::Basalt => 0.040,
    };

    let mut out = vec![[0u8; 3]; PANEL * PANEL];
    let step_xy = (sun_dir[0] / sun_dir[2].max(0.2), sun_dir[1] / sun_dir[2].max(0.2));

    par_rows(&mut out, PANEL, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let s = samples[y * PANEL + x];
            let h0 = s.height;

            // Physical horizon shadow raymarch through the baked height grid (soft penumbra).
            let mut occ = 0.0f32;
            let march_steps = 14;
            for step in 1..=march_steps {
                let d_px = step as f32 * 1.45;
                let sx = x as f32 + step_xy.0 * d_px;
                let sy = y as f32 + step_xy.1 * d_px;
                let ix = sx.round() as i32;
                let iy = sy.round() as i32;
                if ix < 0 || ix >= PANEL as i32 || iy < 0 || iy >= PANEL as i32 {
                    break;
                }
                let sh = samples[iy as usize * PANEL + ix as usize].height;
                let ray_h = h0 + d_px * px * sun_dir[2];
                let diff = sh - ray_h;
                if diff > 0.0 {
                    let soft = 0.0040 + 0.0005 * step as f32;
                    occ = occ.max((diff / soft).clamp(0.0, 1.0));
                }
            }
            let shadow = 1.0 - 0.68 * occ;

            let ndl = dot3(s.normal, sun_dir).max(0.0);
            let ndf = dot3(s.normal, fill_dir).max(0.0);
            let spec = ggx_spec(s.normal, view_dir, sun_dir, s.rough, f0);
            let fill_spec = ggx_spec(s.normal, view_dir, fill_dir, (s.rough + 0.08).min(1.0), f0);

            // Crisp micro-facet glint sparks (strictly aligned with sun/view + `s.glint`).
            let h_vec = norm3([view_dir[0] + sun_dir[0], view_dir[1] + sun_dir[1], view_dir[2] + sun_dir[2]]);
            let glint_lobe = dot3(s.normal, h_vec).max(0.0).powf(28.0);
            let glint_pow = s.glint * (0.24 + 3.6 * glint_lobe) * shadow * ndl.max(0.18);

            // Smooth procedural sky-dome Fresnel reflection so glassy facets separate via sheen.
            let ndv = dot3(s.normal, view_dir).clamp(0.0, 1.0);
            let refl_z = (2.0 * ndv * s.normal[2] - view_dir[2]).clamp(-1.0, 1.0);
            let refl_x = 2.0 * ndv * s.normal[0] - view_dir[0];
            let sky_t = (refl_z * 0.5 + 0.5).clamp(0.0, 1.0);
            let softbox = ((refl_x * 0.6 + refl_z * 0.7).max(0.0)).powf(5.0);
            let fresnel = f0 + (1.0 - f0) * (1.0 - ndv).powi(5);
            let gloss = (1.0 - s.rough).clamp(0.0, 1.0);
            let env_k = match kind {
                CrystalKind::Obsidian => 1.75,
                CrystalKind::TealMineral => 0.85,
                CrystalKind::Quartz => 0.60,
                CrystalKind::Basalt => 0.25,
            } * fresnel * (0.25 + 0.75 * gloss * gloss) * s.open;

            let diff_k = 1.0 - s.metal;
            let mut lin = [0.0f32; 3];
            for c in 0..3 {
                let sun_d = s.albedo[c] * diff_k * ndl * sun_col[c] * shadow;
                let sky_d = s.albedo[c] * (sky_col[c] * (0.50 + 0.50 * ndf) + bounce_col[c]) * s.open;
                let sp = (spec * sun_col[c] * shadow * ndl + fill_spec * sky_col[c] * 0.65 * s.open) * (1.0 + 0.4 * s.metal);
                let env_col = match c {
                    0 => 0.28 + 0.52 * sky_t + 0.90 * softbox,
                    1 => 0.32 + 0.56 * sky_t + 0.92 * softbox,
                    _ => 0.40 + 0.64 * sky_t + 0.98 * softbox,
                };
                let env_r = env_k * env_col * match kind {
                    CrystalKind::TealMineral => [0.55, 0.95, 0.92][c],
                    CrystalKind::Obsidian => [0.82, 0.86, 0.96][c],
                    _ => [0.90, 0.92, 0.96][c],
                };
                let gl = glint_pow * match kind {
                    CrystalKind::TealMineral => [0.55, 1.0, 0.96][c],
                    CrystalKind::Quartz => [1.0, 0.99, 0.96][c],
                    _ => [1.0, 0.96, 0.90][c],
                };
                lin[c] = sun_d + sky_d + sp + env_r + gl;
            }

            // Balanced exposure for authentic jet obsidian & deep basalt vs glowing teal & bright quartz.
            let exposure = match kind {
                CrystalKind::Obsidian => 0.86,
                CrystalKind::Basalt => 0.96,
                CrystalKind::TealMineral => 1.22,
                CrystalKind::Quartz => 0.90,
            };
            *dst = [
                (to_srgb(aces_tonemap(lin[0] * exposure)) * 255.0 + 0.5) as u8,
                (to_srgb(aces_tonemap(lin[1] * exposure)) * 255.0 + 0.5) as u8,
                (to_srgb(aces_tonemap(lin[2] * exposure)) * 255.0 + 0.5) as u8,
            ];
        }
    });
    out
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/amok/sem-micro-holo/assets/crystal_sheet.png"));

    let width = COLS * PANEL + (COLS + 1) * GAP;
    let height = HEADER + ROWS * PANEL + (ROWS + 1) * GAP;
    let mut img = image::RgbImage::from_pixel(width as u32, height as u32, image::Rgb([13, 16, 22]));

    draw_text(
        &mut img,
        GAP as i32 + 4,
        14,
        "MAPSYNTH S2: 3D CLEAVAGE CRYSTAL & GRAVEL HOLO-ENGINE",
        [226, 232, 240],
        2,
    );
    draw_text(
        &mut img,
        GAP as i32 + 4,
        32,
        "RESOLUTION-INVARIANT PHYSICAL METRES: FAR 1.00 M  /  MID 0.25 M  /  SEM-MACRO 0.06 M",
        [140, 160, 184],
        1,
    );

    let spans = [(1.00f32, "FAR 1.00 M"), (0.25, "MID 0.25 M"), (0.06, "SEM 0.06 M")];
    for (row, &kind) in CrystalKind::ALL.iter().enumerate() {
        for (col, &(span_m, tag)) in spans.iter().enumerate() {
            let pixels = shade_panel(kind, span_m);
            let x0 = GAP + col * (PANEL + GAP);
            let y0 = HEADER + GAP + row * (PANEL + GAP);

            for py in 0..PANEL {
                for px in 0..PANEL {
                    let c = pixels[py * PANEL + px];
                    img.put_pixel((x0 + px) as u32, (y0 + py) as u32, image::Rgb(c));
                }
            }

            // Crisp translucent dark label pill in bottom-left corner.
            let label = format!("{} - {}", kind.name().replace('_', " ").to_ascii_uppercase(), tag);
            let pill_w = (label.len() * 6 + 14).min(PANEL - 8);
            let pill_y = y0 + PANEL - 20;
            for py in pill_y..(pill_y + 15) {
                for px in (x0 + 6)..(x0 + 6 + pill_w) {
                    let p = img.get_pixel(px as u32, py as u32);
                    img.put_pixel(
                        px as u32,
                        py as u32,
                        image::Rgb([p[0] / 3, p[1] / 3, p[2] / 3]),
                    );
                }
            }
            draw_text(&mut img, (x0 + 12) as i32, (pill_y + 4) as i32, &label, [235, 240, 246], 1);
        }
    }

    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    img.save(&out_path).expect("save crystal contact sheet");
    println!("saved {}", out_path.display());
}
