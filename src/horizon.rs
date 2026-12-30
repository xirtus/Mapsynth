//! Light memory for a relief: bake, once, how high the surface blocks the sky in a ring of
//! directions around every texel (a horizon map, Max 1988), then answer "is this texel in
//! the sun?" for any sun with two reads and a compare. No rays at run time.
//!
//! What it holds: the surface's shadows on itself, for every light direction. What it cannot
//! hold: anything that is not in the surface when it is baked. A ball rolling over the tile
//! needs its own answer (`ball_blocks` here, an analytic occluder), and a dug hole needs the
//! horizons around it baked again (`rebake`).
//!
//! How the bake walks the rays: a ray from a texel along a rational direction (px, py) runs
//! through texel (x, y), then (x + px, y + py), then (x + 2 px, y + 2 py) and so on: the tile
//! is cut into n closed lines of that direction, n texels on each (a lattice, wrapping). Every
//! texel sees the same line, so the line is sampled once at most a texel per step, the heights
//! along it are turned into an upper convex hull by one stack pass, and each texel's horizon is
//! the steepest slope to any later sample on its line. Baking all n lines of a direction costs
//! one pass over them, not one march per texel; per texel every ray is sampled, and the hull
//! answers every texel of the line at once. The direction stored for azimuth bin k is the
//! cheapest primitive (px, py) within one degree of `k / dirs` of a turn, and samples lie at
//! most one texel apart. `rebake` walks the same line, sample by sample, from a single texel.
use crate::field::{par_rows, Field};

/// Horizon heights as 8-bit sines of elevation: `dirs` bytes per texel, azimuths spaced
/// evenly from +x towards +y (down the image), each stored along the nearest primitive lattice
/// direction (within one degree of its bin).
#[derive(Debug, Clone)]
pub struct Horizon {
    /// Side in texels.
    pub n: usize,
    /// Azimuths per texel.
    pub dirs: usize,
    /// Row-major, `dirs` bytes per texel; 0 = flat horizon, 255 = straight up.
    pub sin: Vec<u8>,
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// Cheapest primitive lattice direction `(px, py)` within one degree of `azim`, and `g =
/// ceil(|(px, py)|)` so that samples along the line, taken every `(px, py) / g` texels, are at
/// most one texel apart. Prefers the fewest samples per lattice step, then the smaller angle
/// error.
pub fn lattice_dir(azim: f32) -> (i32, i32, i32) {
    let (c, s) = (azim.cos(), azim.sin());
    let mut best = (1i32, 0i32, 1i32);
    let mut key = (i32::MAX, f32::MAX);
    let mut any = (1i32, 0i32, 1i32);
    let mut any_err = f32::MAX;
    for p in -64i32..=64 {
        for q in -64i32..=64 {
            if (p == 0 && q == 0) || gcd(p.abs(), q.abs()) != 1 {
                continue;
            }
            let norm = ((p * p + q * q) as f32).sqrt();
            let g = norm.ceil().max(1.0) as i32;
            let dot = (p as f32 * c + q as f32 * s) / norm;
            let err = dot.clamp(-1.0, 1.0).acos().to_degrees();
            if err < any_err {
                any_err = err;
                any = (p, q, g);
            }
            if err <= 1.0 && (g < key.0 || (g == key.0 && err < key.1)) {
                key = (g, err);
                best = (p, q, g);
            }
        }
    }
    if key.0 == i32::MAX { any } else { best }
}

fn encode(tan: f32) -> u8 {
    (tan / (1.0 + tan * tan).sqrt() * 255.0 + 0.5) as u8
}

/// Advance the rational sample position `(ix, rx)` by `(px, py) / g` texels, wrapping `ix`
/// into `0..n`; `rx` stays in `0..g`.
#[inline(always)]
fn step(ix: &mut i32, rx: &mut i32, d: i32, g: i32, n: i32) {
    *rx += d;
    while *rx >= g { *rx -= g; *ix += 1; }
    while *rx < 0 { *rx += g; *ix -= 1; }
    while *ix >= n { *ix -= n; }
    while *ix < 0 { *ix += n; }
}

/// Bilinear height at rational position `(ix + rx / g, iy + ry / g)`, wrapping.
#[inline(always)]
fn at_q(h: &Field, n: i32, g: i32, ix: i32, rx: i32, iy: i32, ry: i32) -> f32 {
    let ix1 = if ix + 1 == n { 0 } else { ix + 1 };
    let iy1 = if iy + 1 == n { 0 } else { iy + 1 };
    let wx = rx as f32 / g as f32;
    let wy = ry as f32 / g as f32;
    let (i0, i1, i2, i3) = ((iy * n + ix) as usize, (iy * n + ix1) as usize, (iy1 * n + ix) as usize, (iy1 * n + ix1) as usize);
    let a = h.d[i0] + (h.d[i1] - h.d[i0]) * wx;
    let b = h.d[i2] + (h.d[i3] - h.d[i2]) * wx;
    a + (b - a) * wy
}

/// Bake the whole tile (height in metres, tile `size_m` wide, wrapping).
pub fn bake(h: &Field, size_m: f32, dirs: usize) -> Horizon {
    let n = h.n;
    let ni = n as i32;
    let texel = size_m / n as f32;
    let mut sin = vec![0u8; n * n * dirs];
    for k in 0..dirs {
        let azim = k as f32 / dirs as f32 * std::f32::consts::TAU;
        let (px, py, g) = lattice_dir(azim);
        let norm = ((px * px + py * py) as f32).sqrt();
        let ds = norm / g as f32;
        let nn = n * g as usize;
        let big = 2 * nn;
        // The closed lines of direction (px, py): n cosets of n texels each.
        let mut vis = vec![false; n * n];
        let mut leaders: Vec<(i32, i32)> = Vec::new();
        for y in 0..ni {
            for x in 0..ni {
                if vis[(y * ni + x) as usize] {
                    continue;
                }
                leaders.push((x, y));
                let (mut cx, mut cy) = (x, y);
                for _ in 0..ni {
                    vis[(cy * ni + cx) as usize] = true;
                    cx = (cx + px).rem_euclid(ni);
                    cy = (cy + py).rem_euclid(ni);
                }
            }
        }
        debug_assert_eq!(leaders.len(), n);
        let mut out = vec![0u8; n * n];
        par_rows(&mut out, n, |li, row| {
            let (x0, y0) = leaders[li];
            // heights along the line, at most a texel apart, doubled for the closed wrap
            let mut a = vec![0.0f32; big];
            let (mut ix, mut iy) = (x0, y0);
            let (mut rx, mut ry) = (0i32, 0i32);
            for t in 0..nn {
                a[t] = at_q(h, ni, g, ix, rx, iy, ry);
                step(&mut ix, &mut rx, px, g, ni);
                step(&mut iy, &mut ry, py, g, ni);
            }
            for t in 0..nn {
                a[t + nn] = a[t];
            }
            // Upper convex hull, scanning backwards: the top of the stack is the steepest
            // slope from i to any later sample on the line.
            let mut stack: Vec<usize> = Vec::with_capacity(big);
            let inv = 1.0 / (ds * texel);
            for i in (0..big).rev() {
                while stack.len() >= 2 {
                    let j = stack[stack.len() - 1];
                    let l = stack[stack.len() - 2];
                    let s1 = (a[j] - a[i]) * (l - j) as f32;
                    let s2 = (a[l] - a[j]) * (j - i) as f32;
                    if s1 <= s2 {
                        stack.pop();
                    } else {
                        break;
                    }
                }
                if let Some(&j) = stack.last() {
                    if i < nn && i % g as usize == 0 {
                        let tan = (a[j] - a[i]) * inv / (j - i) as f32;
                        row[i / g as usize] = encode(tan.max(0.0));
                    }
                }
                stack.push(i);
            }
        });
        for (li, (x0, y0)) in leaders.iter().enumerate() {
            let (mut cx, mut cy) = (*x0, *y0);
            for m in 0..n {
                sin[((cy as usize) * n + cx as usize) * dirs + k] = out[li * n + m];
                cx = (cx + px).rem_euclid(ni);
                cy = (cy + py).rem_euclid(ni);
            }
        }
    }
    Horizon { n, dirs, sin }
}

/// Highest tangent of elevation seen from texel `(x, y)` along the closed lattice line of
/// direction `(px, py)`, sampled by [`step`] every `ds` texels. Stops once even the tallest
/// point of the tile could not beat the best slope so far, which is the max the hull finds.
fn line_tan(h: &Field, texel: f32, top: f32, x: i32, y: i32, px: i32, py: i32, g: i32) -> f32 {
    let n = h.n as i32;
    let norm = ((px * px + py * py) as f32).sqrt();
    let ds = norm / g as f32;
    let h0 = h.d[(y * n + x) as usize];
    let head = top - h0;
    let inv = 1.0 / (ds * texel);
    let mut best = 0.0f32;
    let (mut ix, mut iy) = (x, y);
    let (mut rx, mut ry) = (0i32, 0i32);
    let mut t = 1i32;
    let last = n * g;
    while t <= last && best * (t as f32 * ds * texel) < head {
        step(&mut ix, &mut rx, px, g, n);
        step(&mut iy, &mut ry, py, g, n);
        let a = at_q(h, n, g, ix, rx, iy, ry);
        let tan = (a - h0) * inv / t as f32;
        if tan > best {
            best = tan;
        }
        t += 1;
    }
    best
}

/// Bake again after the surface changed inside the square `(x0, y0)` to `(x1, y1)` (texels,
/// may run past the edge: the tile wraps), including every texel within `reach` texels whose
/// horizon the change can touch. Texels further off keep a horizon wrong by at most
/// `relief / (reach * texel)` in tangent. Returns how many texels were baked.
pub fn rebake(hz: &mut Horizon, h: &Field, size_m: f32, lo: (i32, i32), hi: (i32, i32), reach: i32) -> usize {
    let n = h.n as i32;
    let texel = size_m / n as f32;
    let top = h.range().1;
    let (w, rows) = (((hi.0 - lo.0) + 2 * reach + 1).min(n) as usize, ((hi.1 - lo.1) + 2 * reach + 1).min(n) as usize);
    let dirs = hz.dirs;
    let lines: Vec<(i32, i32, i32)> = (0..dirs).map(|k| lattice_dir(k as f32 / dirs as f32 * std::f32::consts::TAU)).collect();
    let mut patch = vec![0u8; w * rows * dirs];
    par_rows(&mut patch, w * dirs, |j, row| {
        let y = (lo.1 - reach + j as i32).rem_euclid(n);
        for (i, o) in row.chunks_mut(dirs).enumerate() {
            let x = (lo.0 - reach + i as i32).rem_euclid(n);
            for (k, b) in o.iter_mut().enumerate() {
                let (px, py, g) = lines[k];
                *b = encode(line_tan(h, texel, top, x, y, px, py, g));
            }
        }
    });
    for j in 0..rows {
        let y = (lo.1 - reach + j as i32).rem_euclid(n) as usize;
        for i in 0..w {
            let x = (lo.0 - reach + i as i32).rem_euclid(n) as usize;
            let (d, s) = ((y * hz.n + x) * dirs, (j * w + i) * dirs);
            hz.sin[d..d + dirs].copy_from_slice(&patch[s..s + dirs]);
        }
    }
    w * rows
}

/// A light direction: azimuth (radians, +x towards +y down the image) and sine of elevation.
#[derive(Debug, Clone, Copy)]
pub struct Sun {
    /// Azimuth, radians.
    pub azim: f32,
    /// Sine of the elevation.
    pub sin: f32,
}

impl Horizon {
    /// Sunlight reaching a texel, 0..1. `soft` is the sine width of the penumbra (the real
    /// sun is about 0.009 wide; larger looks like haze).
    #[inline]
    pub fn sun(&self, x: usize, y: usize, s: Sun, soft: f32) -> f32 {
        let f = (s.azim / std::f32::consts::TAU).rem_euclid(1.0) * self.dirs as f32;
        let k = f as usize % self.dirs;
        let t = f - f.floor();
        let i = (y * self.n + x) * self.dirs;
        let a = self.sin[i + k] as f32 / 255.0;
        let b = self.sin[i + (k + 1) % self.dirs] as f32 / 255.0;
        let hz = a + (b - a) * t;
        ((s.sin - hz) / soft + 0.5).clamp(0.0, 1.0)
    }
}

/// The truth to judge against: march the height field towards the sun in quarter-texel steps.
pub fn traced(h: &Field, size_m: f32, top: f32, x: usize, y: usize, s: Sun) -> bool {
    let texel = size_m / h.n as f32;
    let tan = s.sin / (1.0 - s.sin * s.sin).sqrt();
    let (dx, dy) = (s.azim.cos(), s.azim.sin());
    let h0 = h.sample(x as f32, y as f32);
    let mut t = 0.5f32;
    while h0 + tan * t * texel < top {
        if h.sample(x as f32 + dx * t, y as f32 + dy * t) > h0 + tan * t * texel {
            return false;
        }
        t += 0.25;
    }
    true
}

/// Does a ball (centre and radius in metres, tile coordinates, y down the image) block the
/// sun from a surface point? The live part a bake cannot hold.
pub fn ball_blocks(p: [f32; 3], centre: [f32; 3], r: f32, s: Sun) -> bool {
    let c = (1.0 - s.sin * s.sin).sqrt();
    let l = [s.azim.cos() * c, s.azim.sin() * c, s.sin];
    let o = [centre[0] - p[0], centre[1] - p[1], centre[2] - p[2]];
    let along = o[0] * l[0] + o[1] * l[1] + o[2] * l[2];
    let d2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - along * along;
    along > 0.0 && d2 < r * r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(n: usize) -> Field {
        Field::from_fn(n, |x, y| if (x / 16) % 2 == 0 && (y / 16) % 2 == 0 { 0.02 } else { 0.0 })
    }

    #[test]
    fn matches_traced_shadows() {
        let h = blocks(128);
        let hz = bake(&h, 1.0, 16);
        let mut wrong = 0;
        let mut total = 0;
        for k in 0..12 {
            let s = Sun { azim: 0.3 + k as f32 * 0.52, sin: 0.17 + 0.05 * k as f32 };
            for y in 0..128 {
                for x in 0..128 {
                    let t = traced(&h, 1.0, 0.02, x, y, s);
                    wrong += (t != (hz.sun(x, y, s, 1e-4) > 0.5)) as usize;
                    total += 1;
                }
            }
        }
        let e = wrong as f32 / total as f32;
        assert!(e < 0.08, "{:.1}% of texels wrong", e * 100.0);
    }

    #[test]
    fn local_rebake_equals_full_bake() {
        let mut h = blocks(128);
        let mut hz = bake(&h, 1.0, 8);
        for y in 60..68 {
            for x in 60..68 {
                h.d[y * 128 + x] -= 0.01;
            }
        }
        // A 2 cm block seen from beyond the 40-texel reach stands 0.064 above flat: 16 steps
        // of 255 is the most a texel left alone can be off.
        rebake(&mut hz, &h, 1.0, (60, 60), (67, 67), 40);
        let full = bake(&h, 1.0, 8);
        let worst = hz.sin.iter().zip(&full.sin).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 16, "worst byte difference {worst}");
    }
}
