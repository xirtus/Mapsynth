// Bakes light memory (see horizon.rs) for a rectangle of texels: each texel walks its closed
// lattice line of a direction sample by sample, one invocation per texel, four azimuths
// packed in each u32. The direction table holds the same primitive (px, py, g) the CPU uses.
struct Params {
    n: u32,        // side of the tile in texels
    dirs: u32,     // azimuths per texel, a multiple of 4
    texel: f32,    // metres per texel
    top: f32,      // highest height in the tile, metres
    x0: i32, y0: i32,   // first texel (may be negative: the tile wraps)
    w: u32, h: u32,     // rectangle size
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> height: array<f32>;
@group(0) @binding(2) var<storage, read_write> horizon: array<u32>;
@group(0) @binding(3) var<storage, read> lines: array<vec4<i32>>; // px, py, samples per step, 0

fn wrap(v: i32) -> u32 {
    let n = i32(p.n);
    return u32(((v % n) + n) % n);
}

fn at(x: i32, y: i32) -> f32 { return height[wrap(y) * p.n + wrap(x)]; }

fn sample(x: f32, y: f32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let a = at(ix, iy) + (at(ix + 1, iy) - at(ix, iy)) * (x - fx);
    let b = at(ix, iy + 1) + (at(ix + 1, iy + 1) - at(ix, iy + 1)) * (x - fx);
    return a + (b - a) * (y - fy);
}

fn horizon_sin(x: i32, y: i32, h0: f32, d: vec4<i32>) -> u32 {
    let px = d.x;
    let py = d.y;
    let g = d.z;
    let n = i32(p.n);
    let norm = sqrt(f32(px * px + py * py));
    let ds = norm / f32(g);
    let head = p.top - h0;
    var best = 0.0;
    var fx = f32(x);
    var fy = f32(y);
    let dx = f32(px) / f32(g);
    let dy = f32(py) / f32(g);
    let nf = f32(n);
    var t = 1;
    let last = n * g;
    loop {
        if (t > last || best * (f32(t) * ds * p.texel) >= head) { break; }
        fx += dx;
        fy += dy;
        if (fx >= nf) { fx -= nf; }
        if (fx < 0.0) { fx += nf; }
        if (fy >= nf) { fy -= nf; }
        if (fy < 0.0) { fy += nf; }
        let a = sample(fx, fy);
        best = max(best, (a - h0) / (f32(t) * ds * p.texel));
        t += 1;
    }
    return u32(best / sqrt(1.0 + best * best) * 255.0 + 0.5);
}

@compute @workgroup_size(8, 8)
fn bake(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= p.w || id.y >= p.h) { return; }
    let x = wrap(p.x0 + i32(id.x));
    let y = wrap(p.y0 + i32(id.y));
    let h0 = height[y * p.n + x];
    let words = p.dirs / 4u;
    for (var w = 0u; w < words; w++) {
        var word = 0u;
        for (var b = 0u; b < 4u; b++) {
            word |= horizon_sin(i32(x), i32(y), h0, lines[w * 4u + b]) << (8u * b);
        }
        horizon[(y * p.n + x) * words + w] = word;
    }
}
