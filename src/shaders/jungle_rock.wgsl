// SPDX-License-Identifier: MPL-2.0
// Decoupled "Height-Softened" Jungle Rock Face surface evaluator.
// Self-contained WGSL exact twin of src/jungle_rock.rs (zero bindings, `jr_` prefix).
// Coordinate convention: p.x = horizontal along cliff (m), p.y = vertical up toward sky (m),
// outward cliff face normal = +Z.

const JR_TAU: f32 = 6.28318531;
const JR_COORD_WRAP_LIM: f32 = 1.0e5;
const JR_COORD_HARD_LIM: f32 = 1.0e10;
const JR_COORD_WRAP_PERIOD: f32 = 4096.0;
const JR_COORD_WRAP_HALF: f32 = 2048.0;

const JR_LAYER_BASE_ROCK: u32 = 1u;
const JR_LAYER_SEDIMENT: u32 = 2u;
const JR_LAYER_WET_RUNOFF: u32 = 4u;
const JR_LAYER_MOSS: u32 = 8u;
const JR_LAYER_ALL: u32 = 15u;

struct JrHoloSample {
    albedo: vec3f,
    normal: vec3f,
    rough: f32,
    metal: f32,
    height: f32,
    edge_sdf: f32,
    open: f32,
    glint: f32,
    layer_id: u32,
};

struct JrParams {
    seed: u32,
    wetness: f32,
    moss_cover: f32,
    sediment: f32,
    strata_tilt_rad: f32,
    relief_m: f32,
    layer_mask: u32,
};

struct JrSample {
    holo: JrHoloSample,
    base_height: f32,
    base_normal: vec3f,
    crevice_ao: f32,
    moisture: f32,
    sediment_mask: f32,
    moss_mask: f32,
    strata_band: f32,
};

struct JrVoronoi {
    edge_dist: f32,
    mr_x: f32,
    mr_y: f32,
    cell_x: i32,
    cell_y: i32,
};

struct JrRockCore {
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
};

struct JrBaseEval {
    height: f32,
    ao_core: f32,
    full_core: f32,
    q_w: vec2f,
    q_j: vec2f,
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
};

fn jr_is_finite(v: f32) -> bool {
    return v == v && abs(v) <= 3.402823e38;
}

fn jr_clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if (!jr_is_finite(v)) {
        return fallback;
    }
    return clamp(v, lo, hi);
}

fn jr_wrap_angle(a: f32) -> f32 {
    if (!jr_is_finite(a) || abs(a) > JR_COORD_HARD_LIM) {
        return 0.38;
    }
    let r = a - floor(a / JR_TAU) * JR_TAU;
    return jr_clamp_finite(r, 0.0, JR_TAU, 0.38);
}

fn jr_wrap_coord(v: f32) -> f32 {
    if (!jr_is_finite(v) || abs(v) > JR_COORD_HARD_LIM) {
        return 0.0;
    }
    if (abs(v) > JR_COORD_WRAP_LIM) {
        let q = floor(v / JR_COORD_WRAP_PERIOD);
        let r = (v - q * JR_COORD_WRAP_PERIOD) - JR_COORD_WRAP_HALF;
        return jr_clamp_finite(r, -JR_COORD_WRAP_HALF, JR_COORD_WRAP_HALF, 0.0);
    }
    return v;
}

fn jr_wrap_vec2(p: vec2f) -> vec2f {
    return vec2f(jr_wrap_coord(p.x), jr_wrap_coord(p.y));
}

fn jr_ss(a: f32, b: f32, x: f32) -> f32 {
    let denom = b - a;
    if (abs(denom) < 1e-12) {
        return select(0.0, 1.0, x >= b);
    }
    let t = clamp((x - a) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn jr_keep(w: f32, px: f32) -> f32 {
    return jr_ss(1.0, 3.0, w / max(px, 1e-7));
}

fn jr_lerp3(a: vec3f, b: vec3f, t: f32) -> vec3f {
    return a + (b - a) * t;
}

fn jr_norm3(v: vec3f) -> vec3f {
    let len_sq = dot(v, v);
    if (!jr_is_finite(len_sq) || len_sq < 1e-12) {
        return vec3f(0.0, 0.0, 1.0);
    }
    let inv_l = 1.0 / sqrt(len_sq);
    return vec3f(v.x * inv_l, v.y * inv_l, v.z * inv_l);
}

fn jr_hash3(x: i32, y: i32, z: i32) -> u32 {
    var h: u32 = bitcast<u32>(x) * 0x8da6b343u
        + bitcast<u32>(y) * 0xd8163841u
        + bitcast<u32>(z) * 0xcb1ab31fu;
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    h = h * 0x297a2d39u;
    return h ^ (h >> 15u);
}

fn jr_unit_f32(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

fn jr_three_f32(h: u32) -> vec3f {
    return vec3f(
        f32(h & 1023u) / 1023.0,
        f32((h >> 10u) & 1023u) / 1023.0,
        f32((h >> 20u) & 1023u) / 1023.0,
    );
}

fn jr_rot2(p: vec2f, c: f32, s: f32) -> vec2f {
    return vec2f(p.x * c - p.y * s, p.x * s + p.y * c);
}

fn jr_vnoise(p: vec2f, seed: i32) -> f32 {
    let fx = floor(p.x);
    let fy = floor(p.y);
    let ix = i32(fx);
    let iy = i32(fy);
    let ux = p.x - fx;
    let uy = p.y - fy;
    let sx = ux * ux * (3.0 - 2.0 * ux);
    let sy = uy * uy * (3.0 - 2.0 * uy);

    let h00 = jr_unit_f32(jr_hash3(ix, iy, seed));
    let h10 = jr_unit_f32(jr_hash3(ix + 1, iy, seed));
    let h01 = jr_unit_f32(jr_hash3(ix, iy + 1, seed));
    let h11 = jr_unit_f32(jr_hash3(ix + 1, iy + 1, seed));

    let a = h00 + (h10 - h00) * sx;
    let b = h01 + (h11 - h01) * sx;
    return a + (b - a) * sy;
}

fn jr_fbm2(p: vec2f, seed: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm_acc = 0.0;
    var q = p;
    for (var i = 0; i < 2; i = i + 1) {
        acc = acc + amp * jr_vnoise(q, seed + i * 31);
        norm_acc = norm_acc + amp;
        q = vec2f(q.x * 0.80 - q.y * 0.60, q.x * 0.60 + q.y * 0.80) * 2.09
            + vec2f(11.3, 7.1);
        amp = amp * 0.5;
    }
    return acc / norm_acc;
}

fn jr_fbm3(p: vec2f, seed: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm_acc = 0.0;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        acc = acc + amp * jr_vnoise(q, seed + i * 31);
        norm_acc = norm_acc + amp;
        q = vec2f(q.x * 0.80 - q.y * 0.60, q.x * 0.60 + q.y * 0.80) * 2.09
            + vec2f(11.3, 7.1);
        amp = amp * 0.5;
    }
    return acc / norm_acc;
}

fn jr_fbm4(p: vec2f, seed: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm_acc = 0.0;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        acc = acc + amp * jr_vnoise(q, seed + i * 31);
        norm_acc = norm_acc + amp;
        q = vec2f(q.x * 0.80 - q.y * 0.60, q.x * 0.60 + q.y * 0.80) * 2.09
            + vec2f(11.3, 7.1);
        amp = amp * 0.5;
    }
    return acc / norm_acc;
}

// 2-octave rotated ridge noise in [0, 1] for lean angular detail.
fn jr_rfbm2(p: vec2f, seed: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm_acc = 0.0;
    var q = p;
    for (var i = 0; i < 2; i = i + 1) {
        let n = jr_vnoise(q, seed + i * 43);
        let r = 1.0 - abs(2.0 * n - 1.0);
        acc = acc + amp * r * r;
        norm_acc = norm_acc + amp;
        q = vec2f(q.x * 0.76 - q.y * 0.65, q.x * 0.65 + q.y * 0.76) * 2.13
            + vec2f(5.7, 13.9);
        amp = amp * 0.52;
    }
    return acc / norm_acc;
}

// 3-octave rotated ridge noise in [0, 1] for craggy rock facets and moss tufts.
fn jr_rfbm3(p: vec2f, seed: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm_acc = 0.0;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        let n = jr_vnoise(q, seed + i * 43);
        let r = 1.0 - abs(2.0 * n - 1.0);
        acc = acc + amp * r * r;
        norm_acc = norm_acc + amp;
        q = vec2f(q.x * 0.76 - q.y * 0.65, q.x * 0.65 + q.y * 0.76) * 2.13
            + vec2f(5.7, 13.9);
        amp = amp * 0.52;
    }
    return acc / norm_acc;
}

// 4-octave rotated ridge noise in [0, 1] for craggy angular rock fracture planes.
fn jr_rfbm4(p: vec2f, seed: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm_acc = 0.0;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        let n = jr_vnoise(q, seed + i * 43);
        let r = 1.0 - abs(2.0 * n - 1.0);
        acc = acc + amp * r * r;
        norm_acc = norm_acc + amp;
        q = vec2f(q.x * 0.76 - q.y * 0.65, q.x * 0.65 + q.y * 0.76) * 2.13
            + vec2f(5.7, 13.9);
        amp = amp * 0.52;
    }
    return acc / norm_acc;
}

// Fast single-pass 3x3 cellular F1 distance for moss tuft clumps and rock pitting.
fn jr_vor_f1(p: vec2f, seed: i32, jitter: f32) -> f32 {
    let fx = floor(p.x);
    let fy = floor(p.y);
    let ix = i32(fx);
    let iy = i32(fy);
    let ux = p.x - fx;
    let uy = p.y - fy;

    var d1 = 100.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let cx = ix + ox;
            let cy = iy + oy;
            let h = jr_three_f32(jr_hash3(cx, cy, seed));
            let rx = f32(ox) + 0.5 + (h.x - 0.5) * jitter - ux;
            let ry = f32(oy) + 0.5 + (h.y - 0.5) * jitter - uy;
            let d = rx * rx + ry * ry;
            if (d < d1) {
                d1 = d;
            }
        }
    }
    return min(sqrt(max(d1, 0.0)), 1.5);
}

fn jr_voronoi(p: vec2f, seed: i32, jitter: f32) -> JrVoronoi {
    let fx = floor(p.x);
    let fy = floor(p.y);
    let ix = i32(fx);
    let iy = i32(fy);
    let ux = p.x - fx;
    let uy = p.y - fy;

    var d1 = 100.0;
    var mr_x = 0.0;
    var mr_y = 0.0;
    var best_cx = ix;
    var best_cy = iy;

    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let cx = ix + ox;
            let cy = iy + oy;
            let h = jr_three_f32(jr_hash3(cx, cy, seed));
            let rx = f32(ox) + 0.5 + (h.x - 0.5) * jitter - ux;
            let ry = f32(oy) + 0.5 + (h.y - 0.5) * jitter - uy;
            let d = rx * rx + ry * ry;
            if (d < d1) {
                d1 = d;
                mr_x = rx;
                mr_y = ry;
                best_cx = cx;
                best_cy = cy;
            }
        }
    }

    // Perpendicular distance to nearest Voronoi border (exact SDF-like metric).
    var edge_d = 100.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let cx = ix + ox;
            let cy = iy + oy;
            if (cx == best_cx && cy == best_cy) {
                continue;
            }
            let h = jr_three_f32(jr_hash3(cx, cy, seed));
            let rx = f32(ox) + 0.5 + (h.x - 0.5) * jitter - ux;
            let ry = f32(oy) + 0.5 + (h.y - 0.5) * jitter - uy;
            let dx = rx - mr_x;
            let dy = ry - mr_y;
            let dl = sqrt(dx * dx + dy * dy);
            if (dl > 1e-5) {
                let mid_x = 0.5 * (mr_x + rx);
                let mid_y = 0.5 * (mr_y + ry);
                let proj = (mid_x * dx + mid_y * dy) / dl;
                edge_d = min(edge_d, proj);
            }
        }
    }

    var res: JrVoronoi;
    res.edge_dist = max(edge_d, 0.0);
    res.mr_x = mr_x;
    res.mr_y = mr_y;
    res.cell_x = best_cx;
    res.cell_y = best_cy;
    return res;
}

// Asymmetric stepped slate bedding shelf wave in [0, 1].
// Rising edge (0.00..0.14) creates overhang undersides (dh/dy > 0 -> normal.y < 0).
// Flat face (0.14..0.55) holds sheer angular slate slabs.
// Falling edge (0.55..0.95) creates upward-facing mossy shelves (dh/dy < 0 -> normal.y > 0).
fn jr_shelf_wave(phase: f32) -> f32 {
    let f = phase - floor(phase);
    let rise = jr_ss(0.0, 0.14, f);
    let fall = 1.0 - jr_ss(0.55, 0.95, f);
    return rise * fall;
}

// Shared cleavage-fracture & strata topology core evaluated in warped bedding space.
// When include_v3 is false (used by macro AO taps), skips tertiary micro-chip Voronoi.
fn jr_eval_rock_core(
    q_w: vec2f,
    q_j: vec2f,
    wx: f32,
    wy: f32,
    jy: f32,
    thick_mod: f32,
    cw_noise: f32,
    s_base: i32,
    include_v3: bool,
) -> JrRockCore {
    // Primary tectonic fault blocks (elongated parallel to diagonal bedding).
    let v1 = jr_voronoi(vec2f(q_j.x * 0.92, q_j.y * 1.48), s_base + 307, 0.90);
    let c1_h = jr_three_f32(jr_hash3(v1.cell_x, v1.cell_y, s_base + 409));
    let fault_shift = (c1_h.z - 0.5) * 0.42;

    // Secondary angular cleavage fractures (rotated ~17 deg off bedding to break grid symmetry).
    let q2 = jr_rot2(q_j, 0.956, 0.292);
    let v2 = jr_voronoi(
        vec2f(q2.x * 2.15 + c1_h.x * 3.7, q2.y * 2.85 + c1_h.y * 3.7),
        s_base + 503,
        0.88,
    );
    let c2_h = jr_three_f32(jr_hash3(v2.cell_x, v2.cell_y, s_base + 613));

    // Tertiary tight slate chip fractures (skipped for macro AO taps).
    var crack3 = 0.0;
    var edge_sdf = min(v1.edge_dist * 0.72, v2.edge_dist * 0.38);
    if (include_v3) {
        let q3 = jr_rot2(q_j, 0.940, -0.342);
        let v3 = jr_voronoi(
            vec2f(q3.x * 4.30 + c2_h.x * 2.3, q3.y * 5.20 + c2_h.y * 2.3),
            s_base + 677,
            0.86,
        );
        crack3 = (1.0 - jr_ss(0.0015, 0.018, v3.edge_dist)) * 0.38 * cw_noise;
        edge_sdf = min(edge_sdf, v3.edge_dist * 0.22);
    }

    // Variable-thickness diagonal bedding strata shifted across fault blocks.
    let s_major = q_w.y * 1.38 + thick_mod + fault_shift + jy * 0.95;
    let s_minor = q_w.y * 3.05 + fault_shift * 0.65 + wy * 0.85 + jy * 1.35;
    let shelf_major = jr_shelf_wave(s_major);
    let shelf_minor = jr_shelf_wave(s_minor);
    let bed_var = 0.5 + 0.5 * sin(s_major * JR_TAU * 0.5 + wx * 2.4);

    let strata_h = shelf_major * 0.64 + shelf_minor * 0.24 + bed_var * 0.12;
    let strata_band = clamp(shelf_major * 0.62 + shelf_minor * 0.18 + bed_var * 0.20, 0.0, 1.0);
    let seam = jr_ss(0.11, 0.012, abs((s_major - floor(s_major)) - 0.04));

    // Narrow, pinched, variable-width fissures (avoid wide uniform pillow frames).
    let cw1 = mix(0.007, 0.038, cw_noise);
    let crack1 = 1.0 - jr_ss(0.002, cw1, v1.edge_dist);
    let lip1 = jr_ss(0.002, cw1 * 1.65, v1.edge_dist);

    let sec_weight = 0.35 + 0.65 * jr_ss(0.25, 0.85, c1_h.z * 0.7 + cw_noise * 0.3);
    let cw2 = mix(0.006, 0.028, cw_noise);
    let crack2 = (1.0 - jr_ss(0.002, cw2, v2.edge_dist)) * sec_weight;

    // Flat-faceted angular cleavage planes (zero multiplicative dome/pillow inflation).
    let lx1 = clamp(-v1.mr_x, -0.7, 0.7);
    let ly1 = clamp(-v1.mr_y, -0.7, 0.7);
    let lx2 = clamp(-v2.mr_x, -0.6, 0.6);
    let block_step = (c1_h.x - 0.5) * 0.34;
    let plane_tilt = ((c1_h.y - 0.5) * 0.20) * lx1 + ((c1_h.z - 0.5) * 0.14) * ly1;
    let chip_step = (c2_h.y - 0.5) * 0.13;
    let chip_tilt = ((c2_h.x - 0.5) * 0.10) * lx2;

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

    var res: JrRockCore;
    res.full_core = full_core;
    res.ao_core = ao_core;
    res.strata_band = strata_band;
    res.crack1 = clamp(crack1, 0.0, 1.0);
    res.crack2 = clamp(crack2, 0.0, 1.0);
    res.crack3 = clamp(crack3, 0.0, 1.0);
    res.edge_sdf = edge_sdf;
    res.cell_hash = c1_h.x * 0.55 + c2_h.z * 0.45;
    res.plate_tint = c1_h.y;
    res.seam = seam;
    return res;
}

// Pure macro height & angular cleavage fracture evaluation.
// Strictly decoupled: NEVER reads wetness, moss_cover, sediment, or layer_mask.
fn jr_eval_base_fields(p_raw: vec2f, params: JrParams) -> JrBaseEval {
    let p = jr_wrap_vec2(p_raw);
    let s_base = bitcast<i32>(params.seed & 0x00ffffffu);
    let tilt = jr_wrap_angle(params.strata_tilt_rad);
    let relief = jr_clamp_finite(params.relief_m, 0.0, 2.0, 0.16);

    let ct = cos(tilt);
    let st = sin(tilt);
    let q = jr_rot2(p, ct, st);

    // Full jagged multi-octave domain warp at center (4 octaves fBM + 4 octaves ridge noise).
    let wx = (jr_fbm4(q * 0.72 + vec2f(3.7, 9.2), s_base + 101) - 0.5) * 0.34
        + (jr_rfbm4(q * 1.65 + vec2f(14.1, 2.8), s_base + 211) - 0.5) * 0.20;
    let wy = (jr_fbm4(q * 0.72 + vec2f(19.3, 4.7), s_base + 137) - 0.5) * 0.26
        + (jr_rfbm4(q * 1.65 + vec2f(6.2, 17.5), s_base + 251) - 0.5) * 0.16;
    let q_w = q + vec2f(wx, wy);

    // Sharper fracture-edge warp breaks smooth bowed Voronoi lines into craggy slate edges.
    let jx = (jr_rfbm4(q_w * 3.4 + vec2f(2.3, 8.9), s_base + 283) - 0.5) * 0.11;
    let jy = (jr_rfbm4(q_w * 3.4 + vec2f(11.7, 1.4), s_base + 293) - 0.5) * 0.095;
    let q_j = q_w + vec2f(jx, jy);

    // Low-frequency bedding thickness & crack-width modulators (2 octaves suffice).
    let thick_mod = 0.22 * (jr_fbm2(vec2f(q_w.x * 0.35 + 8.1, q_w.y * 0.55 + 3.4), s_base + 709) - 0.5);
    let cw_noise = jr_fbm2(q_j * 2.6 + vec2f(5.5, 13.2), s_base + 733);

    let core = jr_eval_rock_core(q_w, q_j, wx, wy, jy, thick_mod, cw_noise, s_base, true);
    let crag_ridge = (jr_rfbm3(q_w * 2.2 + vec2f(4.1, 11.8), s_base + 761) - 0.5) * 0.18;
    let broad_roll = (jr_fbm2(q * 0.45 + vec2f(5.3, 1.9), s_base + 701) - 0.5) * 0.20;

    var res: JrBaseEval;
    res.height = (core.full_core + broad_roll + crag_ridge) * relief;
    res.ao_core = core.ao_core * relief;
    res.full_core = core.full_core * relief;
    res.q_w = q_w;
    res.q_j = q_j;
    res.wy = wy;
    res.jy = jy;
    res.ct = ct;
    res.st = st;
    res.thick_mod = thick_mod;
    res.cw_noise = cw_noise;
    res.strata_band = core.strata_band;
    res.crack1 = core.crack1;
    res.crack2 = core.crack2;
    res.crack3 = core.crack3;
    res.edge_sdf = core.edge_sdf;
    res.cell_hash = core.cell_hash;
    res.plate_tint = core.plate_tint;
    res.seam = core.seam;
    return res;
}

fn jr_eval_base_height(p: vec2f, params: JrParams) -> f32 {
    return jr_eval_base_fields(p, params).height;
}

// Lean primary-crack drainage tap (2-octave warp + primary Voronoi fault only).
fn jr_eval_drain_crack(p_raw: vec2f, ct: f32, st: f32, s_base: i32) -> f32 {
    let p = jr_wrap_vec2(p_raw);
    let q = jr_rot2(p, ct, st);
    let wx = (jr_fbm2(q * 0.72 + vec2f(3.7, 9.2), s_base + 101) - 0.5) * 0.34
        + (jr_rfbm2(q * 1.65 + vec2f(14.1, 2.8), s_base + 211) - 0.5) * 0.20;
    let wy = (jr_fbm2(q * 0.72 + vec2f(19.3, 4.7), s_base + 137) - 0.5) * 0.26
        + (jr_rfbm2(q * 1.65 + vec2f(6.2, 17.5), s_base + 251) - 0.5) * 0.16;
    let v1 = jr_voronoi(vec2f((q.x + wx) * 0.92, (q.y + wy) * 1.48), s_base + 307, 0.90);
    return 1.0 - jr_ss(0.002, 0.026, v1.edge_dist);
}

fn jr_crack_drainage(p: vec2f, ct: f32, st: f32, s_base: i32) -> f32 {
    let c_up1 = jr_eval_drain_crack(p + vec2f(0.0, 0.22), ct, st, s_base);
    let c_up2 = jr_eval_drain_crack(p + vec2f(0.0, 0.52), ct, st, s_base);
    return clamp(c_up1 * 0.65 + c_up2 * 0.45, 0.0, 1.0);
}

fn jr_eval_jungle_rock(p_raw: vec2f, px_raw: f32, params: JrParams) -> JrSample {
    let p = jr_wrap_vec2(p_raw);
    let px = jr_clamp_finite(px_raw, 1e-5, 100.0, 0.002);
    let wetness = jr_clamp_finite(params.wetness, 0.0, 1.0, 0.45);
    let moss_cover = jr_clamp_finite(params.moss_cover, 0.0, 1.0, 0.62);
    let sediment_amt = jr_clamp_finite(params.sediment, 0.0, 1.0, 0.55);
    let relief = jr_clamp_finite(params.relief_m, 0.0, 2.0, 0.16);
    let mask = params.layer_mask;
    let s_base = bitcast<i32>(params.seed & 0x00ffffffu);

    let has_base = (mask & JR_LAYER_BASE_ROCK) != 0u;
    let has_sediment = (mask & JR_LAYER_SEDIMENT) != 0u;
    let has_wet = (mask & JR_LAYER_WET_RUNOFF) != 0u;
    let has_moss = (mask & JR_LAYER_MOSS) != 0u;

    // 1. Decoupled base macro strata height & normal (reusing center warp for 2 FD taps).
    let base_c = jr_eval_base_fields(p, params);
    let eps = 0.012;
    let dq_x = vec2f(base_c.ct * eps, base_c.st * eps);
    let dq_y = vec2f(-base_c.st * eps, base_c.ct * eps);
    let wx_c = base_c.q_w.x - (p.x * base_c.ct - p.y * base_c.st);
    let h_xp = jr_eval_rock_core(
        base_c.q_w + dq_x,
        base_c.q_j + dq_x,
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        true,
    ).full_core * relief;
    let h_yp = jr_eval_rock_core(
        base_c.q_w + dq_y,
        base_c.q_j + dq_y,
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        true,
    ).full_core * relief;
    let dh_dx = (h_xp - base_c.full_core) / eps;
    let dh_dy = (h_yp - base_c.full_core) / eps;
    let base_normal = jr_norm3(vec3f(-dh_dx, -dh_dy, 1.0));

    // 2. Tight macro cavity AO via 3-tap equilateral Laplacian reusing center warp (no v3).
    let r_ao = 0.075;
    let ao_d0 = vec2f(r_ao, 0.0);
    let ao_d1 = vec2f(-0.5 * r_ao, 0.8660254 * r_ao);
    let ao_d2 = vec2f(-0.5 * r_ao, -0.8660254 * r_ao);
    let ao_0 = jr_eval_rock_core(
        base_c.q_w + ao_d0,
        base_c.q_j + ao_d0,
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        false,
    ).ao_core;
    let ao_1 = jr_eval_rock_core(
        base_c.q_w + ao_d1,
        base_c.q_j + ao_d1,
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        false,
    ).ao_core;
    let ao_2 = jr_eval_rock_core(
        base_c.q_w + ao_d2,
        base_c.q_j + ao_d2,
        wx_c,
        base_c.wy,
        base_c.jy,
        base_c.thick_mod,
        base_c.cw_noise,
        s_base,
        false,
    ).ao_core;
    let h_avg = ((ao_0 + ao_1 + ao_2) * (1.0 / 3.0)) * relief;
    let relief_norm = max(relief, 0.02);
    let curvature = (base_c.ao_core - h_avg) / (relief_norm * 0.14);
    let cavity = jr_ss(-0.85, 0.55, curvature);
    let crack_occ = 1.0 - max(base_c.crack1 * 0.92, max(base_c.crack2 * 0.72, base_c.crack3 * 0.42));
    let seam_occ = 1.0 - base_c.seam * 0.44;
    let sky_occ = 0.74 + 0.26 * jr_ss(-0.65, 0.65, base_normal.y);
    let crevice_ao = jr_clamp_finite(crack_occ * (0.40 + 0.60 * cavity) * seam_occ * sky_occ, 0.0, 1.0, 1.0);
    let crevice_factor = 1.0 - crevice_ao;

    // 3. Narrow vertical water-erosion streaks & downward crack drainage.
    let streak_warp = jr_fbm2(p * 1.35 + vec2f(4.2, 8.7), s_base + 809) - 0.5;
    let streak_n1 = jr_fbm3(vec2f(p.x * 5.6 + streak_warp * 1.25, p.y * 0.38), s_base + 907);
    let streak_n2 = jr_fbm3(vec2f(p.x * 12.8 + streak_warp * 1.9, p.y * 0.72), s_base + 971);
    var drain_up = 0.0;
    if (has_wet || has_sediment || has_moss) {
        drain_up = jr_crack_drainage(p, base_c.ct, base_c.st, s_base);
    }
    let runoff_raw = clamp((streak_n1 * 0.60 + streak_n2 * 0.40) * 0.80 + drain_up * 0.66, 0.0, 1.0);
    let runoff_ch = jr_ss(0.38, 0.84, runoff_raw);

    // Overhang shelter reduces direct rain hit on exposed faces while tight crevices retain seepage.
    let shelter = 1.0 - 0.56 * jr_ss(-0.08, -0.52, base_normal.y) * (1.0 - crevice_factor * 0.65);
    let retention = crevice_factor * 0.56 + runoff_ch * 0.44;
    let raw_moist = clamp(
        wetness * (0.64 * shelter + 0.36 * retention)
            + wetness * wetness * 0.30 * shelter
            + (0.12 * crevice_factor + 0.10 * runoff_ch) * sqrt(wetness),
        0.0,
        1.0,
    );
    let moisture = select(0.0, raw_moist, has_wet);

    // 4. Tightly tucked burnt-umber / rust-ochre crevice sediment (never washes exposed slabs).
    var sed_noise = 0.0;
    var sed_detail = 0.0;
    var sediment_mask = 0.0;
    if (has_sediment && sediment_amt > 0.0) {
        sed_noise = jr_fbm3(p * 4.8 + vec2f(2.1, 6.4), s_base + 1103);
        sed_detail = jr_rfbm2(p * 11.5 + vec2f(7.2, 3.1), s_base + 1151);
        let under_pocket = jr_ss(-0.08, -0.45, base_normal.y) * 0.28 * crevice_factor;
        let streak_silt = runoff_ch * crevice_factor * 0.40;
        let sed_pocket = crevice_factor * 0.88
            + base_c.crack1 * 0.62
            + base_c.crack2 * 0.42
            + base_c.seam * 0.48
            + under_pocket
            + streak_silt * 1.15;
        let raw_sed = jr_ss(0.38, 0.72, sed_pocket * (0.58 + 0.46 * sed_noise + 0.28 * sed_detail)) * sediment_amt;
        sediment_mask = clamp(raw_sed, 0.0, 1.0);
    }

    // 5. Feathered clumpy dark-forest moss + Moss Burn Height edge breakup (zero Voronoi cells).
    // Strictly zero moss on downward-facing overhangs (base_normal.y <= -0.02).
    let up_mask = jr_ss(-0.02, 0.36, base_normal.y);
    var burn_noise = 0.0;
    var tuft_rfbm = 0.0;
    var clump_cell = 0.0;
    var moss_mask = 0.0;
    if (has_moss && base_normal.y > -0.02 && moss_cover > 0.0) {
        burn_noise = jr_fbm3(p * 5.2 + vec2f(9.3, 1.7), s_base + 1217);
        tuft_rfbm = jr_rfbm3(p * 15.0 + vec2f(5.1, 12.6), s_base + 1301);
        let cw_mx = (jr_vnoise(p * 9.5 + vec2f(1.4, 6.2), s_base + 1319) - 0.5) * 0.45;
        let cw_my = (jr_vnoise(p * 9.5 + vec2f(8.3, 2.7), s_base + 1321) - 0.5) * 0.45;
        let clump_raw = jr_fbm2(
            vec2f(p.x * 19.0 + cw_mx + 3.4, p.y * 16.5 + cw_my + 7.9),
            s_base + 1327,
        );
        clump_cell = jr_ss(0.24, 0.78, clump_raw);
        let moss_damp = 0.58 + 0.42 * max(crevice_factor, runoff_ch) + 0.20 * wetness;
        let moss_drive = up_mask
            * (0.54 + 0.46 * moss_damp)
            * (0.16 + 0.58 * burn_noise + 0.36 * clump_cell + 0.26 * tuft_rfbm);
        let moss_thresh = mix(1.34, 0.32, moss_cover);
        let moss_edge = jr_ss(moss_thresh - 0.14, moss_thresh + 0.18, moss_drive);
        let raw_moss = moss_edge * jr_ss(-0.02, 0.08, base_normal.y) * jr_ss(0.0, 0.05, moss_cover);
        moss_mask = clamp(raw_moss, 0.0, 1.0);
    }

    // 6. Resolution-invariant multi-scale rock grit, pitted porosity & velvet moss fuzz bump.
    let k_chip = jr_keep(0.024, px);
    let k_med = jr_keep(0.011, px);
    let k_fine = jr_keep(0.004, px);
    let k_moss = jr_keep(0.006, px);

    let chip_eps = 0.0075;
    let ch_c = jr_rfbm2(p * 11.5 + vec2f(3.1, 6.7), s_base + 1381);
    var ch_dx = 0.0;
    var ch_dy = 0.0;
    if (k_chip > 0.001) {
        let ch_x = jr_rfbm2((p + vec2f(chip_eps, 0.0)) * 11.5 + vec2f(3.1, 6.7), s_base + 1381);
        let ch_y = jr_rfbm2((p + vec2f(0.0, chip_eps)) * 11.5 + vec2f(3.1, 6.7), s_base + 1381);
        ch_dx = (ch_x - ch_c) / chip_eps;
        ch_dy = (ch_y - ch_c) / chip_eps;
    }

    let grain_eps = 0.0038;
    let g_c = jr_fbm2(p * 28.0 + vec2f(1.3, 8.1), s_base + 1409);
    var g_dx = 0.0;
    var g_dy = 0.0;
    if (k_med > 0.001) {
        let g_x = jr_fbm2((p + vec2f(grain_eps, 0.0)) * 28.0 + vec2f(1.3, 8.1), s_base + 1409);
        let g_y = jr_fbm2((p + vec2f(0.0, grain_eps)) * 28.0 + vec2f(1.3, 8.1), s_base + 1409);
        g_dx = (g_x - g_c) / grain_eps;
        g_dy = (g_y - g_c) / grain_eps;
    }

    let fine_eps = 0.0016;
    let f_c = jr_vnoise(p * 74.0 + vec2f(7.4, 3.2), s_base + 1499);
    var f_dx = 0.0;
    var f_dy = 0.0;
    var pit_mask = 0.0;
    if (k_fine > 0.001) {
        let f_x = jr_vnoise((p + vec2f(fine_eps, 0.0)) * 74.0 + vec2f(7.4, 3.2), s_base + 1499);
        let f_y = jr_vnoise((p + vec2f(0.0, fine_eps)) * 74.0 + vec2f(7.4, 3.2), s_base + 1499);
        f_dx = (f_x - f_c) / fine_eps;
        f_dy = (f_y - f_c) / fine_eps;
        if (moss_mask < 0.98) {
            let pit_c = jr_ss(0.18, 0.56, jr_vor_f1(p * 48.0 + vec2f(9.1, 2.5), s_base + 1543, 0.90));
            pit_mask = (1.0 - pit_c) * (1.0 - moss_mask);
        }
    }

    // Domain-warped anisotropic multi-octave fBM velvet moss fuzz (skipped when moss_mask < 0.02).
    var mc_c = 0.5;
    var mf_c = 0.5;
    var mc_dx = 0.0;
    var mc_dy = 0.0;
    var mf_dx = 0.0;
    var mf_dy = 0.0;
    if (moss_mask >= 0.02 && (k_moss > 0.001 || k_fine > 0.001)) {
        let m_base = jr_rot2(vec2f(p.x * 44.0, p.y * 33.0), 0.966, 0.259);
        let m_wx = (jr_vnoise(vec2f(p.x * 21.0 + 4.3, p.y * 18.0 + 8.7), s_base + 1597) - 0.5) * 1.15;
        let m_wy = (jr_vnoise(vec2f(p.x * 21.0 + 13.1, p.y * 18.0 + 2.9), s_base + 1601) - 0.5) * 1.15;
        let m_w = m_base + vec2f(m_wx + 4.3, m_wy + 8.7);
        let moss_eps = 0.0020;
        mc_c = jr_fbm3(m_w, s_base + 1607);
        if (k_moss > 0.001) {
            let dmx = jr_rot2(vec2f(moss_eps * 44.0, 0.0), 0.966, 0.259);
            let dmy = jr_rot2(vec2f(0.0, moss_eps * 33.0), 0.966, 0.259);
            let mc_x = jr_fbm3(m_w + dmx, s_base + 1607);
            let mc_y = jr_fbm3(m_w + dmy, s_base + 1607);
            mc_dx = (mc_x - mc_c) / moss_eps;
            mc_dy = (mc_y - mc_c) / moss_eps;
        }
        let mf_eps = 0.0013;
        let m_fine_w = vec2f(p.x * 112.0 + m_wx * 1.6 + 2.2, p.y * 94.0 + m_wy * 1.6 + 11.4);
        mf_c = jr_vnoise(m_fine_w, s_base + 1663);
        if (k_fine > 0.001) {
            let mf_x = jr_vnoise(m_fine_w + vec2f(mf_eps * 112.0, 0.0), s_base + 1663);
            let mf_y = jr_vnoise(m_fine_w + vec2f(0.0, mf_eps * 94.0), s_base + 1663);
            mf_dx = (mf_x - mf_c) / mf_eps;
            mf_dy = (mf_y - mf_c) / mf_eps;
        }
    }

    let rock_scale = 1.0 - 0.72 * moss_mask;
    let ch_amp = 0.022 * k_chip * rock_scale;
    let g_amp = 0.012 * k_med * rock_scale;
    let f_amp = 0.0062 * k_fine * rock_scale;
    let moss_bump_fade = jr_ss(0.02, 0.08, moss_mask);
    let m_amp = 0.020 * k_moss * moss_mask * moss_bump_fade;
    let mf_amp = 0.0065 * k_fine * moss_mask * moss_bump_fade;

    let det_dx = ch_dx * ch_amp + g_dx * g_amp + f_dx * f_amp + mc_dx * m_amp + mf_dx * mf_amp;
    let det_dy = ch_dy * ch_amp + g_dy * g_amp + f_dy * f_amp + mc_dy * m_amp + mf_dy * mf_amp;
    let detail_normal = jr_norm3(vec3f(-dh_dx - det_dx, -dh_dy - det_dy, 1.0));

    // 7. Photoreal dark volcanic/slate-olive linear RGB albedo layering.
    let rock_deep = vec3f(0.032, 0.031, 0.030);
    let rock_dark = vec3f(0.055, 0.052, 0.048);
    let rock_mid = vec3f(0.105, 0.098, 0.088);
    let rock_light = vec3f(0.190, 0.175, 0.150);
    let band_t = clamp(base_c.strata_band * 0.62 + base_c.cell_hash * 0.24 + ch_c * 0.14, 0.0, 1.0);
    var rock_col = jr_lerp3(rock_deep, rock_dark, jr_ss(0.05, 0.34, band_t));
    rock_col = jr_lerp3(rock_col, rock_mid, jr_ss(0.30, 0.68, band_t));
    rock_col = jr_lerp3(rock_col, rock_light, jr_ss(0.66, 0.98, band_t) * 0.85);
    // Subtle mineral variation per cleavage plate (cool slate vs warm basalt-olive).
    let cool_mul = jr_lerp3(vec3f(0.92, 0.97, 1.06), vec3f(1.06, 1.00, 0.91), base_c.plate_tint);
    let rock_mod = (0.80 + 0.42 * g_c)
        * (1.0 - 0.30 * pit_mask * k_fine)
        * (0.56 + 0.44 * crevice_ao)
        * (1.0 - 0.26 * runoff_ch * (0.35 + 0.65 * moisture));
    let base_col = select(vec3f(0.10, 0.10, 0.10), rock_col * cool_mul * rock_mod, has_base);

    // Tightly tucked burnt-umber / rust-ochre mineral clay sediment.
    let sed_deep = vec3f(0.078, 0.038, 0.014);
    let sed_mid = vec3f(0.140, 0.072, 0.028);
    let sed_rust = vec3f(0.185, 0.090, 0.030);
    var sed_raw = jr_lerp3(sed_deep, sed_mid, jr_ss(0.18, 0.72, sed_noise));
    sed_raw = jr_lerp3(sed_raw, sed_rust, jr_ss(0.58, 0.94, sed_detail) * 0.55);
    let sed_col = sed_raw * (0.82 + 0.18 * crevice_ao);
    let rock_sed_col = jr_lerp3(base_col, sed_col, sediment_mask * 0.92);

    // Porous volcanic slate & clay wet darkening.
    let wet_darken_k = mix(0.56, 0.62, sediment_mask);
    let wet_rock_col = rock_sed_col * (1.0 - wet_darken_k * moisture);

    // Dark rich forest-green velvet moss with granular clump self-shading.
    let moss_deep = vec3f(0.022, 0.048, 0.014);
    let moss_mid = vec3f(0.032, 0.068, 0.020);
    let moss_lush = vec3f(0.058, 0.105, 0.025);
    let moss_tip = vec3f(0.110, 0.175, 0.042);
    let clump_ao = 0.62 + 0.38 * (clamp(mc_c, 0.0, 1.0) * k_moss + 0.5 * (1.0 - k_moss));
    var moss_col = jr_lerp3(moss_deep, moss_mid, jr_ss(0.15, 0.52, burn_noise));
    moss_col = jr_lerp3(moss_col, moss_lush, jr_ss(0.45, 0.85, tuft_rfbm * 0.6 + clump_cell * 0.4));
    moss_col = jr_lerp3(
        moss_col,
        moss_tip,
        jr_ss(0.58, 0.94, mf_c * 0.5 + clump_cell * 0.3 + up_mask * 0.2) * 0.68,
    );
    moss_col = moss_col * (1.0 - 0.28 * moisture) * clump_ao;

    let final_albedo = clamp(jr_lerp3(wet_rock_col, moss_col, moss_mask), vec3f(0.0), vec3f(1.0));

    // 8. High-contrast perceptual GGX roughness + Toksvig sub-pixel anti-aliasing.
    let rock_rough_dry = mix(0.68, 0.90, clamp((1.0 - band_t) * 0.42 + g_c * 0.38 + pit_mask * 0.20, 0.0, 1.0));
    let rock_rough_wet = mix(0.14, 0.28, clamp(0.68 - runoff_ch * 0.58 + g_c * 0.24 + pit_mask * 0.14, 0.0, 1.0));
    let rock_rough = mix(rock_rough_dry, rock_rough_wet, jr_ss(0.06, 0.92, moisture));

    let sed_rough_dry = mix(0.86, 0.95, sed_noise);
    let sed_rough_wet = mix(0.28, 0.48, sed_noise);
    let sed_rough = mix(sed_rough_dry, sed_rough_wet, jr_ss(0.08, 0.95, moisture));

    let rock_sed_rough = mix(rock_rough, sed_rough, sediment_mask * 0.88);
    let moss_rough_dry = mix(0.84, 0.97, clump_cell);
    let moss_rough_wet = mix(0.72, 0.88, clump_cell);
    let moss_rough = mix(moss_rough_dry, moss_rough_wet, moisture);
    let pre_aa_rough = mix(rock_sed_rough, moss_rough, moss_mask);

    // Lost fine-detail slope variance folds smoothly into roughness (monotonic in px).
    let lost_var = (1.0 - k_chip) * 0.045
        + (1.0 - k_med) * 0.055
        + (1.0 - k_moss) * 0.025 * moss_mask
        + (1.0 - k_fine) * 0.030;
    let rough_aa = sqrt(pre_aa_rough * pre_aa_rough + lost_var);
    let final_rough = jr_clamp_finite(rough_aa, 0.06, 1.0, 0.78);

    // 9. Sub-pixel mineral glint & slick wet sheen hint.
    let mica_glint = jr_ss(0.93, 0.996, f_c)
        * (1.0 - moss_mask)
        * (1.0 - sediment_mask * 0.85)
        * (1.0 - pit_mask)
        * k_fine
        * 0.42;
    let wet_glint = moisture * runoff_ch * (1.0 - moss_mask) * 0.62;
    let final_glint = clamp(max(mica_glint, wet_glint), 0.0, 1.0);

    var layer_id: u32 = 0u;
    if (moss_mask > 0.42) {
        layer_id = 3u;
    } else if (moisture > 0.52 && runoff_ch > 0.42) {
        layer_id = 2u;
    } else if (sediment_mask > 0.38) {
        layer_id = 1u;
    }

    var holo: JrHoloSample;
    holo.albedo = final_albedo;
    holo.normal = detail_normal;
    holo.rough = final_rough;
    holo.metal = 0.0;
    holo.height = base_c.height;
    holo.edge_sdf = base_c.edge_sdf;
    holo.open = crevice_ao;
    holo.glint = final_glint;
    holo.layer_id = layer_id;

    var out_s: JrSample;
    out_s.holo = holo;
    out_s.base_height = base_c.height;
    out_s.base_normal = base_normal;
    out_s.crevice_ao = crevice_ao;
    out_s.moisture = moisture;
    out_s.sediment_mask = sediment_mask;
    out_s.moss_mask = moss_mask;
    out_s.strata_band = base_c.strata_band;
    return out_s;
}
