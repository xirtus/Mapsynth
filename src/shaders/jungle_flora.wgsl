// SPDX-License-Identifier: MPL-2.0
// Analytic zero-binding botanical card & relief evaluator (exact WGSL twin of
// src/jungle_flora.rs, `jf_` prefix).
//
// Replaces raster leaf/flower alpha atlases with 0 texture bytes, infinite
// macro zoom, and exact `px`-attenuated roughness/subsurface collapse.

const JF_PI: f32 = 3.14159265;
const JF_TAU: f32 = 6.28318531;

struct JfFloraSample {
    albedo: vec3f,
    normal: vec3f,
    rough: f32,
    alpha: f32,
    height: f32,
    sss: f32,
    ao: f32,
};

struct JfHeightEval {
    h: f32,
    sdf: f32,
    albedo: vec3f,
    rough: f32,
    sss: f32,
    ao: f32,
};

struct JfLeafletHit {
    sdf: f32,
    t: f32,
    u: f32,
    w: f32,
    xc: f32,
};

struct JfLeafBParams {
    rot: f32,
    curl_dir: f32,
    curl_amp: f32,
    aspect: f32,
    lobe_depth: f32,
    warmth: f32,
    warp_seed: f32,
};

struct JfFlowerParams {
    rot: f32,
    tilt_x: f32,
    tilt_y: f32,
    squash: f32,
    petal_w: f32,
    ruffle: f32,
    hue_shift: f32,
};

fn jf_ss(a: f32, b: f32, x: f32) -> f32 {
    let denom = b - a;
    if abs(denom) < 1.0e-12 {
        return select(0.0, 1.0, x >= b);
    }
    let t = clamp((x - a) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn jf_keep(w: f32, px: f32) -> f32 {
    return jf_ss(1.0, 3.0, w / max(px, 1.0e-7));
}

fn jf_smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / max(k, 1.0e-5), 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn jf_smax(a: f32, b: f32, k: f32) -> f32 {
    return -jf_smin(-a, -b, k);
}

fn jf_hash2(ix: i32, iy: i32, seed: u32) -> u32 {
    var h = bitcast<u32>(ix) * 0x8da6b343u
        + bitcast<u32>(iy) * 0xd8163841u
        + seed * 0xcb1ab31fu;
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    h = h * 0x297a2d39u;
    return h ^ (h >> 15u);
}

fn jf_unit(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

fn jf_noise2(p: vec2f, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let ix = i32(i.x);
    let iy = i32(i.y);
    let a = jf_unit(jf_hash2(ix, iy, seed));
    let b = jf_unit(jf_hash2(ix + 1, iy, seed));
    let c = jf_unit(jf_hash2(ix, iy + 1, seed));
    let d = jf_unit(jf_hash2(ix + 1, iy + 1, seed));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn jf_fbm2(p: vec2f, seed: u32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        acc = acc + amp * (jf_noise2(q, seed + u32(i) * 19u) - 0.5);
        q = vec2f(0.80 * q.x - 0.60 * q.y, 0.60 * q.x + 0.80 * q.y) * 2.07 + vec2f(1.3, 2.7);
        amp = amp * 0.5;
    }
    return acc;
}

fn jf_rot(p: vec2f, ang: f32) -> vec2f {
    let c = cos(ang);
    let s = sin(ang);
    return vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
}

fn jf_sd_segment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let denom = max(dot(ba, ba), 1.0e-8);
    let h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    return length(pa - ba * h);
}

fn jf_norm3(v: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if l2 < 1.0e-14 {
        return vec3f(0.0, 0.0, 1.0);
    }
    return v * (1.0 / sqrt(l2));
}

fn jf_sanitize_uv(uv: vec2f) -> vec2f {
    let x = select(0.0, uv.x, uv.x >= -1.0e30 && uv.x <= 1.0e30);
    let y = select(0.0, uv.y, uv.y >= -1.0e30 && uv.y <= 1.0e30);
    return clamp(vec2f(x, y), vec2f(-4.0), vec2f(4.0));
}

fn jf_eval_leaflet(
    lp: vec2f,
    len_v: f32,
    half_w: f32,
    curve: f32,
    wave_amp: f32,
    wave_freq: f32,
    seed_f: f32,
) -> JfLeafletHit {
    let t = lp.y / max(len_v, 1.0e-4);
    let tc = clamp(t, 0.0, 1.0);
    let xc = lp.x - curve * tc * tc;

    let env = sin(JF_PI * pow(max(tc, 1.0e-5), 0.70)) * (1.0 - 0.14 * tc);
    let wave = 1.0 + wave_amp * sin(tc * wave_freq * JF_TAU + seed_f) * sin(JF_PI * tc);
    let w = max(half_w * env * wave, 0.0);

    var dy = 0.0;
    if t < 0.0 {
        dy = -t * len_v;
    } else if t > 1.0 {
        dy = (t - 1.0) * len_v;
    }

    var sdf = abs(xc) - w;
    if dy > 0.0 {
        let ex = max(abs(xc) - w, 0.0);
        sdf = sqrt(ex * ex + dy * dy);
    }

    let u = clamp(xc / max(w, 0.025), -1.4, 1.4);
    var hit: JfLeafletHit;
    hit.sdf = sdf;
    hit.t = tc;
    hit.u = u;
    hit.w = w;
    hit.xc = xc;
    return hit;
}

// Leaf A: 3-leaflet radiating palmate cluster joined at a top stem.
fn jf_eval_leaf_a(uv: vec2f, variant: u32, px: f32) -> JfHeightEval {
    let v = variant & 3u;
    let vf = f32(v);
    let card_rot = (vf - 1.5) * 0.08;
    let p = jf_rot(uv, card_rot);

    // Subtle organic domain warp so edges never feel CAD-rigid.
    let warp_x = jf_fbm2(p * 3.1 + vec2f(vf * 1.7, 0.0), 101u + v * 7u) * 0.032;
    let warp_y = jf_fbm2(p * 3.1 + vec2f(3.3, vf * 2.1), 137u + v * 7u) * 0.022;
    let pw = p + vec2f(warp_x, warp_y);

    // Petiole hub at top center; leaflets droop downward.
    let hub = vec2f(0.0, 0.50);
    let stem_sdf = jf_sd_segment(p, vec2f(0.0, 0.44), vec2f(0.02 * (vf - 1.5), 0.88)) - 0.022;

    // Central spear leaflet (longest, pointing down).
    let q0 = pw - hub;
    let lp0 = vec2f(q0.x, -q0.y);
    let h0 = jf_eval_leaflet(lp0, 1.32, 0.255, 0.03 * (vf - 1.5), 0.085, 4.5, 0.4 + vf * 1.3);

    // Left flanking leaflet (angled ~39 deg outward-down).
    let ang_l = 0.68 + 0.05 * sin(vf * 1.9);
    let ql = jf_rot(pw - (hub + vec2f(-0.03, -0.02)), ang_l);
    let lpl = vec2f(ql.x, -ql.y);
    let hl = jf_eval_leaflet(lpl, 0.94, 0.225, -0.045, 0.095, 4.0, 1.8 + vf * 0.9);

    // Right flanking leaflet (angled ~39 deg outward-down).
    let ang_r = -(0.68 + 0.05 * cos(vf * 1.7));
    let qr = jf_rot(pw - (hub + vec2f(0.03, -0.02)), ang_r);
    let lpr = vec2f(qr.x, -qr.y);
    let hr = jf_eval_leaflet(lpr, 0.96, 0.225, 0.045, 0.095, 4.0, 3.1 + vf * 1.1);

    // Pick winning leaflet (highest overlap priority: central spear sits slightly above flanks).
    var best = h0;
    var best_id = 0u;
    var best_z = 0.028 - max(h0.sdf, 0.0) * 0.5;

    let zl = 0.0 - max(hl.sdf, 0.0) * 0.5;
    if hl.sdf < best.sdf && (best.sdf > 0.015 || zl > best_z) {
        best = hl;
        best_id = 1u;
        best_z = zl;
    }
    let zr = 0.010 - max(hr.sdf, 0.0) * 0.5;
    if hr.sdf < best.sdf && (best.sdf > 0.015 || zr > best_z) {
        best = hr;
        best_id = 2u;
        best_z = zr;
    }

    // Union with the top petiole stem.
    let use_stem = stem_sdf < best.sdf;
    let sdf = min(best.sdf, stem_sdf);

    let keep_mid = jf_keep(0.022, px);
    let keep_lat = jf_keep(0.018, px);
    let keep_mic = jf_keep(0.0085, px);

    let t = best.t;
    let au = abs(best.u);

    // Central midrib crease & delicate feather veins.
    let mid_w = 0.075 + 0.045 * (1.0 - t);
    let mid_crease = exp(-(au / max(mid_w, 0.02)) * (au / max(mid_w, 0.02)));

    let vein_wob = jf_noise2(vec2f(t * 7.0, best.u * 4.0), 211u + best_id * 17u) * 0.14;
    let vein_arg = (t - 0.25 * au * (1.0 + 0.20 * t) + vein_wob * 0.08) * 11.5;
    let vf_dist = abs(fract(vein_arg) - 0.5) * 2.0;
    let lat_mask = jf_ss(0.06, 0.22, au) * (1.0 - jf_ss(0.80, 1.0, au)) * jf_ss(0.04, 0.16, t) * (1.0 - jf_ss(0.90, 0.99, t));
    let lv_r = vf_dist / 0.21;
    let lat_vein = exp(-(lv_r * lv_r)) * lat_mask;

    let micro_n = (jf_noise2(p * 32.0 + vec2f(vf * 5.0, 0.0), 307u) - 0.5) * 2.0;

    let edge_undul = 0.018 * sin(t * 9.0 + f32(best_id) * 2.0) * au * au;
    let sr = clamp(1.0 - max(stem_sdf + 0.022, 0.0) / 0.022, 0.0, 1.0);
    let h_stem = 0.055 + 0.024 * sqrt(sr);
    let v_fold = 0.058 * (1.0 - jf_ss(0.0, 0.88, au)) * (1.0 - 0.35 * t);
    let arch = 0.072 * sin(t * JF_PI);
    let layer_lift = select(0.010, 0.024, best_id == 0u);
    let h_blade = layer_lift + v_fold + arch + edge_undul
        - 0.012 * mid_crease * keep_mid
        - 0.0066 * lat_vein * keep_lat
        + 0.003 * micro_n * keep_mic;
    let stem_blend = jf_ss(0.020, -0.020, stem_sdf - best.sdf);
    let h = mix(h_blade, h_stem, stem_blend);

    // Authentic wet tropical jungle greens: deep emerald/olive base -> mid -> warm yellow-olive tip.
    let deep_em = vec3f(0.032, 0.078, 0.022);
    let mid_em = vec3f(0.075, 0.145, 0.038);
    let warm_olive = vec3f(0.140, 0.210, 0.055);
    let vein_col = vec3f(0.135, 0.220, 0.058);
    let stem_col = vec3f(0.082, 0.108, 0.034);

    let blade_grad = clamp(0.15 + 0.65 * t + 0.20 * au + 0.10 * jf_fbm2(pw * 5.0, 401u + v), 0.0, 1.0);
    var col = mix(deep_em, mid_em, jf_ss(0.0, 0.55, blade_grad));
    col = mix(col, warm_olive, jf_ss(0.45, 1.0, blade_grad));
    col = mix(col, vein_col, clamp(mid_crease * 0.36 * keep_mid + lat_vein * 0.20 * keep_lat, 0.0, 0.48));
    col = col * (0.94 + select(0.0, 0.07, best_id == 0u) - select(0.0, 0.04, best_id == 1u));
    col = mix(col, stem_col, select(stem_blend * 0.75, 1.0, use_stem));

    // Crisp waxy sheen rough 0.24..0.44 with sub-pixel vein variance collapse.
    let micro_var = (1.0 - keep_mid) * 0.022 + (1.0 - keep_lat) * 0.048 + (1.0 - keep_mic) * 0.024;
    var rough = clamp(0.25 + 0.058 * au + 0.028 * (1.0 - jf_ss(0.0, 0.35, mid_crease)) + micro_var, 0.24, 0.44);
    if use_stem {
        rough = clamp(0.46 + 0.04 * (1.0 - keep_mic), 0.42, 0.52);
    }

    // Subtle subsurface scattering near thin leaf edges and tips.
    let edge_sss = jf_ss(0.35, 1.0, au);
    var sss = clamp(0.20 + 0.42 * edge_sss + 0.16 * t - 0.12 * mid_crease, 0.10, 0.80);
    if use_stem {
        sss = 0.10;
    }

    // Subtle self-AO near leaflet junction & recessed midrib.
    let hub_ao = jf_ss(0.05, 0.32, length(p - hub));
    let flank_seam = select(1.0, jf_ss(-0.02, 0.06, h0.sdf), best_id != 0u);
    let ao = clamp(0.62 + 0.38 * hub_ao * flank_seam - 0.09 * mid_crease * keep_mid, 0.38, 1.0);

    var res: JfHeightEval;
    res.h = h;
    res.sdf = sdf;
    res.albedo = clamp(col, vec3f(0.0), vec3f(1.0));
    res.rough = clamp(rough, 0.04, 1.0);
    res.sss = clamp(sss, 0.0, 1.0);
    res.ao = clamp(ao, 0.0, 1.0);
    return res;
}

fn jf_leaf_b_params(variant: u32) -> JfLeafBParams {
    var vp: JfLeafBParams;
    let v = variant & 3u;
    if v == 0u {
        vp.rot = -0.14;
        vp.curl_dir = 1.0;
        vp.curl_amp = 0.085;
        vp.aspect = 0.96;
        vp.lobe_depth = 0.23;
        vp.warmth = 0.25;
        vp.warp_seed = 0.7;
    } else if v == 1u {
        vp.rot = 0.20;
        vp.curl_dir = -1.0;
        vp.curl_amp = 0.110;
        vp.aspect = 0.84;
        vp.lobe_depth = 0.31;
        vp.warmth = 0.52;
        vp.warp_seed = 2.3;
    } else if v == 2u {
        vp.rot = -0.28;
        vp.curl_dir = 0.65;
        vp.curl_amp = 0.072;
        vp.aspect = 1.08;
        vp.lobe_depth = 0.26;
        vp.warmth = 0.80;
        vp.warp_seed = 4.1;
    } else {
        vp.rot = 0.26;
        vp.curl_dir = -0.82;
        vp.curl_amp = 0.098;
        vp.aspect = 0.90;
        vp.lobe_depth = 0.34;
        vp.warmth = 0.38;
        vp.warp_seed = 5.9;
    }
    return vp;
}

// Leaf B: 4-variant curled heart-shaped vine leaf with recessed midrib & crisp feather veins.
fn jf_eval_leaf_b(uv: vec2f, variant: u32, px: f32) -> JfHeightEval {
    let v = variant & 3u;
    let vp = jf_leaf_b_params(v);
    let pr = jf_rot(uv, vp.rot);

    // Subtle S-curl domain distortion + organic noise warp.
    let curl_shift = vp.curl_dir * vp.curl_amp * pr.y * pr.y;
    let nwarp = vec2f(
        jf_fbm2(pr * 2.6 + vec2f(vp.warp_seed, 1.1), 503u + v * 13u),
        jf_fbm2(pr * 2.6 + vec2f(2.9, vp.warp_seed), 541u + v * 13u),
    );
    let p = vec2f((pr.x - curl_shift) / vp.aspect, pr.y) + nwarp * 0.048;

    // Cordate (heart-shaped) vine leaf: twin rounded basal lobes dipping clearly
    // below the petiole sinus at x=0, tapering gracefully to a pointed drip tip.
    let lobe_x = 0.260 + 0.030 * vp.lobe_depth;
    let lobe_y = -0.250 - 0.145 * vp.lobe_depth;
    let lobe_rx = 0.268 + 0.030 * vp.lobe_depth;
    let lobe_ry = 0.235 + 0.275 * vp.lobe_depth;
    let lobe_tilt = 0.19;

    // Evaluate symmetric twin basal ear lobes (tilted slightly outward).
    let lp_abs = vec2f(abs(p.x) - lobe_x, p.y - lobe_y);
    let q_lobe = jf_rot(lp_abs, lobe_tilt);
    let lx = q_lobe.x / lobe_rx;
    let ly = q_lobe.y / lobe_ry;
    let l_dnorm = sqrt(lx * lx + ly * ly);
    let lobes_sdf = (l_dnorm - 1.0) * (0.5 * (lobe_rx + lobe_ry));

    // Main tapered blade sweeping from the broad shoulders to an acuminate drip tip.
    let t_body = (p.y + 0.30) / 1.08;
    let tc_body = clamp(t_body, 0.0, 1.0);
    let tip_pow = pow(max(1.0 - tc_body, 1.0e-5), 0.76);
    let shoulder = 0.62 + 0.56 * sin(JF_PI * pow(max(tc_body, 1.0e-5), 0.45));
    let margin_wave = 1.0 + 0.042 * sin(tc_body * 14.0 + vp.warp_seed) * sin(JF_PI * tc_body);
    let half_w = 0.49 * tip_pow * shoulder * margin_wave;

    var dy_body = 0.0;
    if t_body < 0.0 {
        dy_body = -t_body * 1.08;
    } else if t_body > 1.0 {
        dy_body = (t_body - 1.0) * 1.08;
    }
    var main_sdf = abs(p.x) - half_w;
    if dy_body > 0.0 {
        let ex = max(abs(p.x) - half_w, 0.0);
        main_sdf = sqrt(ex * ex + dy_body * dy_body);
    }

    // Union the main blade and twin rounded basal lobes smoothly.
    let raw_blade = jf_smin(main_sdf, lobes_sdf, 0.055);

    // Carve an authentic concave heart-shaped basal sinus rising above the lobe tips.
    let sinus_top_y = -0.20 + 0.10 * vp.lobe_depth;
    let sinus_t = clamp((sinus_top_y - p.y) / 0.54, 0.0, 1.0);
    let sinus_w = 0.024 + (0.145 + 0.145 * vp.lobe_depth) * pow(max(sinus_t, 1.0e-5), 0.85);
    let sinus_dx = abs(p.x) - sinus_w;
    let sinus_dy = p.y - sinus_top_y;
    let sinus_out = vec2f(max(sinus_dx, 0.0), max(sinus_dy, 0.0));
    let sinus_sdf = length(sinus_out) + min(max(sinus_dx, sinus_dy), 0.0);
    let blade_sdf = jf_smax(raw_blade, -sinus_sdf, 0.032);

    // Slender petiole stem entering right inside the basal heart sinus.
    let stem_sdf = jf_sd_segment(p, vec2f(0.0, sinus_top_y - 0.01), vec2f(0.06 * vp.curl_dir, -0.80)) - 0.022;

    let use_stem = stem_sdf < blade_sdf && p.y < sinus_top_y - 0.02;
    let sdf = min(blade_sdf, stem_sdf);

    // Continuous normalized longitudinal/lateral coords spanning lobes + blade.
    let t = (p.y + 0.58) / 1.36;
    let tc = clamp(t, 0.0, 1.0);
    let ly_n = (p.y - lobe_y) / lobe_ry;
    let eff_w = max(max(half_w, lobe_x + lobe_rx * sqrt(max(1.0 - ly_n * ly_n, 0.0))), 0.03);
    let au = clamp(abs(p.x) / eff_w, 0.0, 1.3);
    let keep_mid = jf_keep(0.026, px);
    let keep_lat = jf_keep(0.022, px);
    let keep_ret = jf_keep(0.010, px);

    // Recessed central midrib running from the sinus up into the drip tip.
    let mid_w = max(0.040 + 0.025 * (1.0 - tc_body), 0.015);
    let mr = p.x / mid_w;
    let mid_crease = exp(-(mr * mr)) * jf_ss(sinus_top_y - 0.03, sinus_top_y + 0.08, p.y) * (1.0 - jf_ss(0.95, 1.02, t_body));

    // Soft diagonal feather veins curving gracefully out & up (including basal cordate pair).
    let vein_coord = (tc - 0.31 * abs(p.x) - 0.10 * p.x * p.x) * 8.6 + 0.14 * jf_noise2(p * 6.0, 607u + v);
    let vf_d = abs(fract(vein_coord) - 0.5) * 2.0;
    let lat_env = jf_ss(0.02, 0.12, abs(p.x)) * (1.0 - jf_ss(0.82, 1.0, au)) * jf_ss(0.03, 0.12, tc) * (1.0 - jf_ss(0.92, 1.0, tc));
    let lr = vf_d / 0.21;
    let lat_vein = exp(-(lr * lr)) * lat_env;

    // Fine tertiary reticulate micro-vein network (collapses smoothly with px).
    let cell_a = abs(sin((p.x * 24.0 + p.y * 19.0) + jf_noise2(p * 14.0, 653u + v) * 2.2));
    let cell_b = abs(sin((p.x * 17.0 - p.y * 26.0) + jf_noise2(p * 16.0, 677u + v) * 2.0));
    let retic = (1.0 - jf_ss(0.0, 0.24, min(cell_a, cell_b))) * (1.0 - mid_crease);

    // Organic cupped spoon height + softened veins.
    let spoon_cup = 0.075 * (1.0 - jf_ss(0.0, 0.95, au)) * (0.7 + 0.3 * sin(tc * JF_PI));
    let tip_droop = 0.055 * sin(tc * JF_PI) - 0.038 * tc * tc * tc;
    let curl_z = vp.curl_dir * 0.040 * p.x * (0.3 + 0.7 * tc);

    let sr = clamp(1.0 - max(stem_sdf + 0.022, 0.0) / 0.022, 0.0, 1.0);
    let h_stem = 0.032 + 0.022 * sqrt(sr);
    let h_blade = 0.04 + spoon_cup + tip_droop + curl_z
        - 0.020 * mid_crease * keep_mid
        - 0.012 * lat_vein * keep_lat
        - 0.0045 * retic * keep_ret;
    let stem_blend = jf_ss(0.020, -0.020, stem_sdf - blade_sdf) * jf_ss(sinus_top_y + 0.05, sinus_top_y - 0.07, p.y);
    let h = mix(h_blade, h_stem, stem_blend);

    // Authentic wet tropical jungle greens: deep emerald/olive base -> mid -> warm yellow-olive tip.
    let dark_forest = vec3f(0.030, 0.074, 0.020);
    let mid_jade = vec3f(0.072, 0.140, 0.036);
    let tip_yellow = vec3f(0.142, 0.215, 0.056);
    let vein_hi = vec3f(0.132, 0.212, 0.054);
    let stem_col = vec3f(0.075, 0.104, 0.030);

    let g = clamp(tc * 0.72 + vp.warmth * 0.26 + jf_fbm2(p * 4.5, 701u + v) * 0.16, 0.0, 1.0);
    var col = mix(dark_forest, mid_jade, jf_ss(0.0, 0.58, g));
    col = mix(col, tip_yellow, jf_ss(0.55, 1.0, g));
    col = mix(col, vein_hi, clamp(mid_crease * 0.32 * keep_mid + lat_vein * 0.20 * keep_lat, 0.0, 0.45));
    col = col * (1.0 - 0.09 * mid_crease * keep_mid - 0.05 * lat_vein * keep_lat);
    col = mix(col, stem_col, select(stem_blend * 0.75, 1.0, use_stem));

    // Crisp waxy upper face rough 0.24..0.44 with sub-pixel vein variance collapse.
    let collapsed = (1.0 - keep_mid) * 0.045 + (1.0 - keep_lat) * 0.078 + (1.0 - keep_ret) * 0.042;
    var rough = clamp(0.24 + 0.055 * au + 0.025 * (1.0 - tc) + collapsed, 0.24, 0.44);
    if use_stem {
        rough = clamp(0.46 + 0.04 * (1.0 - keep_ret), 0.42, 0.52);
    }

    let edge_sss = jf_ss(0.42, 1.0, au);
    var sss = clamp(0.16 + 0.38 * edge_sss + 0.15 * tc * vp.warmth - 0.10 * mid_crease, 0.10, 0.78);
    if use_stem {
        sss = 0.10;
    }

    let notch_ao = jf_ss(0.0, 0.22, length(p - vec2f(0.0, -0.22)));
    let ao = clamp(0.68 + 0.32 * notch_ao - 0.11 * mid_crease * keep_mid - 0.06 * lat_vein * keep_lat, 0.38, 1.0);

    var res: JfHeightEval;
    res.h = h;
    res.sdf = sdf;
    res.albedo = clamp(col, vec3f(0.0), vec3f(1.0));
    res.rough = clamp(rough, 0.04, 1.0);
    res.sss = clamp(sss, 0.0, 1.0);
    res.ao = clamp(ao, 0.0, 1.0);
    return res;
}

fn jf_flower_params(variant: u32) -> JfFlowerParams {
    var fp: JfFlowerParams;
    let v = variant & 3u;
    if v == 0u {
        fp.rot = 0.12;
        fp.tilt_x = 0.0;
        fp.tilt_y = 0.0;
        fp.squash = 1.0;
        fp.petal_w = 0.36;
        fp.ruffle = 0.032;
        fp.hue_shift = 0.0;
    } else if v == 1u {
        fp.rot = 0.58;
        fp.tilt_x = 0.05;
        fp.tilt_y = -0.04;
        fp.squash = 0.86;
        fp.petal_w = 0.40;
        fp.ruffle = 0.045;
        fp.hue_shift = 0.35;
    } else if v == 2u {
        fp.rot = 1.05;
        fp.tilt_x = -0.06;
        fp.tilt_y = 0.03;
        fp.squash = 0.91;
        fp.petal_w = 0.34;
        fp.ruffle = 0.038;
        fp.hue_shift = 0.72;
    } else {
        fp.rot = 1.62;
        fp.tilt_x = 0.04;
        fp.tilt_y = 0.05;
        fp.squash = 0.83;
        fp.petal_w = 0.38;
        fp.ruffle = 0.050;
        fp.hue_shift = 1.0;
    }
    return fp;
}

// Flower: 4-variant angled/cupped 5-petal radial red tropical blossom with golden stamens.
fn jf_eval_flower(uv: vec2f, variant: u32, px: f32) -> JfHeightEval {
    let v = variant & 3u;
    let vf = f32(v);
    let fp = jf_flower_params(v);

    // Subtle angled perspective squash on card space.
    var p = uv - vec2f(fp.tilt_x, fp.tilt_y);
    p.y = p.y / fp.squash;

    let keep_stri = jf_keep(0.016, px);
    let keep_dot = jf_keep(0.022, px);

    var best_sdf = 10.0;
    var best_h = -1.0;
    var best_t = 0.0;
    var best_u = 0.0;
    var best_id = 0u;
    var seam_ao = 1.0;

    // Evaluate all 5 overlapping obovate petals individually.
    for (var k = 0; k < 5; k = k + 1) {
        let kf = f32(k);
        let jitter = (jf_unit(jf_hash2(k, i32(v), 811u)) - 0.5) * 0.12;
        let ang = fp.rot + kf * (JF_TAU / 5.0) + jitter;
        let q = jf_rot(p, -ang);

        let p_len = 0.78 + (jf_unit(jf_hash2(k, i32(v), 823u)) - 0.5) * 0.08;
        let t = q.x / p_len;
        let tc = clamp(t, 0.0, 1.0);

        // Obovate petal profile: narrow throat claw, broad rounded outer lobe.
        let lobe = pow(max(tc, 1.0e-5), 0.58) * sqrt(max(1.0 - tc * tc, 0.0));
        let ruf = 1.0 + fp.ruffle * sin(tc * 11.0 + kf * 2.1 + vf) * tc;
        let hw = fp.petal_w * lobe * 1.18 * ruf;

        var dx = 0.0;
        if t < 0.0 {
            dx = -t * p_len;
        } else if t > 1.0 {
            dx = (t - 1.0) * p_len;
        }
        var psdf = abs(q.y) - hw;
        if dx > 0.0 {
            let ey = max(abs(q.y) - hw, 0.0);
            psdf = sqrt(ey * ey + dx * dx);
        }

        let u = clamp(q.y / max(hw, 0.03), -1.3, 1.3);

        // Cupped bowl curvature + slight spiral twist so adjacent petals shingle softly.
        let cup = 0.14 * tc * tc - 0.048 * jf_ss(0.76, 1.0, tc);
        let twist = 0.026 * u * tc;
        let stri = sin(u * 14.0 + kf * 1.7) * jf_ss(0.12, 0.58, tc) * (1.0 - jf_ss(0.84, 1.0, tc));
        let ph = 0.06 + cup + twist + 0.004 * stri * keep_stri + kf * 0.003;

        let inside_better = (psdf < 0.0 && (best_sdf >= 0.0 || ph > best_h));
        let outside_better = (best_sdf >= 0.0 && psdf < best_sdf);
        if inside_better {
            if best_sdf < 0.0 {
                seam_ao = min(seam_ao, 0.76 + 0.24 * jf_ss(0.0, 0.12, ph - best_h));
            }
            best_sdf = psdf;
            best_h = ph;
            best_t = tc;
            best_u = u;
            best_id = u32(k);
        } else if outside_better {
            best_sdf = psdf;
            best_h = ph;
            best_t = tc;
            best_u = u;
            best_id = u32(k);
        } else if psdf < 0.0 {
            seam_ao = min(seam_ao, 0.78 + 0.22 * jf_ss(0.0, 0.12, best_h - ph));
        }
    }

    // Center velvety throat & warm tiny golden stamen cluster.
    let r = length(p);
    let throat_mask = 1.0 - jf_ss(0.08, 0.34, r);
    let core_sdf = r - 0.18;
    let sdf = min(best_sdf, core_sdf);

    var stamen = 0.0;
    var stamen_h = 0.0;
    for (var s = 0; s < 8; s = s + 1) {
        let sf = f32(s);
        let sa = fp.rot * 0.7 + sf * (JF_TAU / 8.0) + 0.25 * sin(sf * 2.3 + vf);
        let sr = 0.056 + 0.044 * jf_unit(jf_hash2(s, i32(v), 911u));
        let sc = vec2f(cos(sa) * sr, sin(sa) * sr);
        let sd = length(p - sc);
        let dot_w = 0.019 + 0.006 * jf_unit(jf_hash2(s, i32(v), 929u));
        let dm = 1.0 - jf_ss(dot_w * 0.5, dot_w + px * 0.8, sd);
        stamen = max(stamen, dm);
        stamen_h = max(stamen_h, dm * 0.032);
    }
    // Central pistil tip.
    let pistil = 1.0 - jf_ss(0.016, 0.029 + px * 0.8, r);
    stamen = max(stamen, pistil * 0.85);
    stamen_h = max(stamen_h, pistil * 0.038);

    // Rich velvety crimson-scarlet gradient: deep throat -> crimson -> scarlet petal edge.
    let maroon = vec3f(0.22, 0.016, 0.014);
    let crimson = mix(vec3f(0.32, 0.025, 0.018), vec3f(0.38, 0.032, 0.022), fp.hue_shift);
    let scarlet = mix(vec3f(0.64, 0.058, 0.032), vec3f(0.70, 0.072, 0.038), fp.hue_shift);
    let gold = vec3f(0.84, 0.56, 0.09);

    let stri_col = 0.028 * sin(best_u * 14.0 + f32(best_id) * 1.7) * keep_stri * jf_ss(0.14, 0.58, best_t);
    var col = mix(maroon, crimson, jf_ss(0.06, 0.42, best_t));
    col = mix(col, scarlet, jf_ss(0.42, 0.94, best_t));
    col = col * (1.0 - 0.14 * throat_mask + stri_col);
    col = col * (0.95 + 0.07 * jf_unit(jf_hash2(i32(best_id), i32(v), 953u)));
    col = mix(col, gold, stamen * (0.65 + 0.35 * keep_dot));

    // Silky velvety matte roughness 0.58..0.76.
    let rough_var = (1.0 - keep_stri) * 0.032 + (1.0 - keep_dot) * 0.018 * throat_mask;
    let rough = clamp(0.60 + 0.10 * throat_mask + 0.03 * abs(best_u) + rough_var, 0.58, 0.76);

    // Translucent crimson petals sss 0.38..0.70.
    let sss = clamp(0.42 + 0.26 * jf_ss(0.18, 0.95, best_t) - 0.12 * throat_mask - 0.18 * stamen, 0.38, 0.70);

    let petal_h = max(best_h, 0.06);
    let h = petal_h + stamen_h * keep_dot - 0.032 * throat_mask;
    let ao = clamp((0.64 + 0.36 * jf_ss(0.02, 0.32, r)) * seam_ao, 0.42, 1.0);

    var res: JfHeightEval;
    res.h = h;
    res.sdf = sdf;
    res.albedo = clamp(col, vec3f(0.0), vec3f(1.0));
    res.rough = clamp(rough, 0.04, 1.0);
    res.sss = clamp(sss, 0.0, 1.0);
    res.ao = clamp(ao, 0.0, 1.0);
    return res;
}

// MossTuft: soft organic irregular velvety bryophyte moss cushion with multi-octave micro-tuft fuzz.
fn jf_eval_moss_tuft(uv: vec2f, variant: u32, px: f32) -> JfHeightEval {
    let v = variant & 3u;
    let vf = f32(v);
    let keep_bump = jf_keep(0.022, px);
    let keep_fuzz = jf_keep(0.0095, px);

    let warp_x = jf_fbm2(uv * 3.8 + vec2f(vf * 1.9, 0.7), 1013u + v * 11u) * 0.092;
    let warp_y = jf_fbm2(uv * 3.8 + vec2f(2.7, vf * 2.3), 1021u + v * 11u) * 0.092;
    let pw = uv + vec2f(warp_x, warp_y);

    let n_soft = jf_fbm2(pw * 5.2 + vec2f(vf * 2.1, vf * 1.3), 1031u + v * 11u);
    let ripple_coarse = jf_fbm2(pw * 7.8 + vec2f(vf * 3.7, 1.3), 1039u + v * 7u) * 0.044;
    let ripple_fine = jf_fbm2(pw * 17.5 + vec2f(vf * 1.9, 4.1), 1043u + v * 13u) * 0.022 * keep_bump;

    let cluster_rot = vf * 1.73 + 0.31;
    let cluster_off = vec2f(
        (jf_unit(jf_hash2(1, i32(v), 1009u)) - 0.5) * 0.16,
        (jf_unit(jf_hash2(2, i32(v), 1009u)) - 0.5) * 0.16,
    );
    let patch_stretch_x = 0.88 + 0.24 * jf_unit(jf_hash2(3, i32(v), 1009u));
    let patch_stretch_y = 0.88 + 0.24 * jf_unit(jf_hash2(4, i32(v), 1009u));

    var comb_sdf = 10.0;
    var comb_h = 0.0;
    var tint_acc = 0.0;
    var tint_w = 0.0;

    // 12 irregular, widely varied overlapping moss pads fused smoothly (zero grape spheres).
    for (var i = 0; i < 12; i = i + 1) {
        let if_v = f32(i);
        let ha = jf_unit(jf_hash2(i, i32(v), 1049u));
        let hb = jf_unit(jf_hash2(i, i32(v), 1063u));
        let hc = jf_unit(jf_hash2(i, i32(v), 1069u));
        let hd = jf_unit(jf_hash2(i, i32(v), 1087u));

        var dist = 0.0;
        var rx = 0.2;
        var ry = 0.2;
        var lh = 0.1;
        if i < 3 {
            dist = 0.04 + 0.18 * hb;
            let r_base = 0.23 + 0.10 * hc;
            let asp = 1.05 + 0.42 * hd;
            rx = r_base * asp;
            ry = r_base;
            lh = 0.115 + 0.045 * hd;
        } else if i < 8 {
            dist = 0.18 + 0.26 * hb;
            let r_base = 0.14 + 0.095 * hc;
            let asp = 1.0 + 0.50 * hd;
            rx = r_base * asp;
            ry = r_base;
            lh = 0.075 + 0.050 * hd;
        } else {
            dist = 0.28 + 0.24 * hb;
            let r_base = 0.085 + 0.075 * hc;
            let asp = 1.0 + 0.46 * hd;
            rx = r_base * asp;
            ry = r_base;
            lh = 0.045 + 0.040 * hd;
        }

        let ang = cluster_rot + if_v * 2.3999632 + (ha - 0.5) * 1.38;
        let center = cluster_off + vec2f(cos(ang) * dist * patch_stretch_x, sin(ang) * dist * patch_stretch_y);
        let lobe_ang = ang + (hc - 0.5) * 2.1;
        let q = jf_rot(pw - center, -lobe_ang);

        let ex = q.x / rx;
        let ey = q.y / ry;
        let d_norm = sqrt(ex * ex + ey * ey);
        let r_eff = 0.5 * (rx + ry);
        let lsdf = (d_norm - 1.0) * r_eff;

        let s_in = clamp(1.0 - d_norm * d_norm * 0.62, 0.0, 1.0);
        let l_height = lh * s_in * sqrt(s_in);

        comb_sdf = jf_smin(comb_sdf, lsdf, 0.135);
        comb_h = jf_smax(comb_h, l_height, 0.058);
        let w_t = max(s_in * s_in, 0.0);
        tint_acc = tint_acc + w_t * hd;
        tint_w = tint_w + w_t;
    }

    let sdf = comb_sdf + ripple_coarse + ripple_fine;
    // Multi-octave organic bryophyte micro-tuft relief (keeps edge normals calm via keep).
    let tuft_macro = jf_fbm2(pw * 10.5 + vec2f(vf * 2.9, 1.1), 1091u + v * 13u);
    let tuft_mid = jf_fbm2(pw * 21.0 + vec2f(vf * 4.7, 3.3), 1097u + v * 17u);
    let tuft_fine = jf_fbm2(uv * 38.0 + vec2f(vf * 3.1, 1.7), 1103u + v * 19u);
    let fuzz_gran = jf_noise2(uv * 48.0 + vec2f(vf * 5.3, 2.7), 1109u + v) - 0.5;
    let h = max(
        comb_h
            + 0.020 * tuft_macro * keep_bump
            + 0.013 * tuft_mid * keep_bump
            + 0.006 * tuft_fine * keep_fuzz
            + 0.003 * fuzz_gran * keep_fuzz,
        0.0,
    );

    let crown = clamp((comb_h + 0.055 * tuft_macro) / 0.155, 0.0, 1.0);
    let lobe_tint = select(0.5, tint_acc / max(tint_w, 1.0e-4), tint_w > 1.0e-4);
    let hollow = (1.0 - jf_ss(0.0, 0.65, crown)) * clamp(0.5 + 0.5 * tuft_macro, 0.0, 1.0);

    // Deep natural matte forest moss tones (zero neon lime, zero grape outlines).
    let deep_moss = vec3f(0.028, 0.060, 0.018);
    let mid_moss = vec3f(0.056, 0.108, 0.028);
    let crown_moss = vec3f(0.094, 0.158, 0.042);
    let tip_moss = vec3f(0.118, 0.172, 0.046);

    let blend = clamp(crown * 0.68 + lobe_tint * 0.16 + n_soft * 0.22 + tuft_mid * 0.14, 0.0, 1.0);
    var col = mix(deep_moss, mid_moss, jf_ss(0.08, 0.52, blend));
    col = mix(col, crown_moss, jf_ss(0.46, 0.88, blend));
    let tip_mask = jf_ss(0.68, 0.98, blend) * clamp(0.45 + 0.55 * (tuft_fine + 0.5), 0.0, 1.0);
    col = mix(col, tip_moss, tip_mask * 0.45 * keep_fuzz);
    let shade = clamp(0.90 + 0.20 * n_soft + 0.10 * tuft_mid * keep_bump + 0.06 * fuzz_gran * keep_fuzz - 0.10 * hollow, 0.74, 1.14);
    col = col * shade;

    // High matte velvety roughness 0.85..0.97.
    let rough = clamp(0.85 + 0.080 * (1.0 - crown) + 0.022 * (1.0 - keep_bump) + 0.018 * (1.0 - keep_fuzz), 0.85, 0.97);
    let sss = clamp(0.08 + 0.18 * crown, 0.06, 0.30);
    let ao = clamp(0.58 + 0.42 * crown - 0.08 * hollow, 0.44, 1.0);

    var res: JfHeightEval;
    res.h = h;
    res.sdf = sdf;
    res.albedo = clamp(col, vec3f(0.0), vec3f(1.0));
    res.rough = clamp(rough, 0.04, 1.0);
    res.sss = clamp(sss, 0.0, 1.0);
    res.ao = clamp(ao, 0.0, 1.0);
    return res;
}

fn jf_eval_kind(kind: u32, uv: vec2f, variant: u32, px: f32) -> JfHeightEval {
    let k = kind & 3u;
    if k == 0u {
        return jf_eval_leaf_a(uv, variant, px);
    } else if k == 1u {
        return jf_eval_leaf_b(uv, variant, px);
    } else if k == 2u {
        return jf_eval_flower(uv, variant, px);
    }
    return jf_eval_moss_tuft(uv, variant, px);
}

fn jf_eval_flora(kind: u32, uv: vec2f, variant: u32, px: f32) -> JfFloraSample {
    let safe_uv = jf_sanitize_uv(uv);
    let safe_px = select(0.002, px, px >= 0.002 && px <= 1.0e30);

    let center = jf_eval_kind(kind, safe_uv, variant, safe_px);
    if center.sdf > max(safe_px * 3.0, 0.04) {
        var empty_out: JfFloraSample;
        empty_out.albedo = vec3f(0.0, 0.0, 0.0);
        empty_out.normal = vec3f(0.0, 0.0, 1.0);
        empty_out.rough = 0.5;
        empty_out.alpha = 0.0;
        empty_out.height = 0.0;
        empty_out.sss = 0.0;
        empty_out.ao = 1.0;
        return empty_out;
    }

    // Analytic central-difference normal matching the px-attenuated height field.
    let eps = safe_px * 0.65;
    let hx0 = jf_eval_kind(kind, safe_uv - vec2f(eps, 0.0), variant, safe_px).h;
    let hx1 = jf_eval_kind(kind, safe_uv + vec2f(eps, 0.0), variant, safe_px).h;
    let hy0 = jf_eval_kind(kind, safe_uv - vec2f(0.0, eps), variant, safe_px).h;
    let hy1 = jf_eval_kind(kind, safe_uv + vec2f(0.0, eps), variant, safe_px).h;
    let inv2e = 1.0 / (2.0 * eps);
    let raw_gx = (hx0 - hx1) * inv2e;
    let raw_gy = (hy0 - hy1) * inv2e;

    // Softly limit internal overlap slopes and blend smoothly toward (0, 0, 1) as
    // center.sdf approaches 0 and outside, eliminating black silhouette outlines.
    let g_mag = sqrt(raw_gx * raw_gx + raw_gy * raw_gy);
    let g_soft = select(0.0, 1.0 / (1.0 + g_mag * 0.35), g_mag > 1.0e-6);
    let edge_margin = max(safe_px * 3.2, 0.042);
    let edge_fade = jf_ss(0.0, edge_margin, -center.sdf);
    let normal = jf_norm3(vec3f(raw_gx * g_soft * edge_fade, raw_gy * g_soft * edge_fade, 1.0));

    // Smooth resolution-invariant alpha edge feathering (never hard aliases).
    let feather = safe_px * 1.15;
    let alpha = clamp(1.0 - jf_ss(-feather, feather, center.sdf), 0.0, 1.0);

    var sample_out: JfFloraSample;
    sample_out.albedo = clamp(center.albedo, vec3f(0.0), vec3f(1.0));
    sample_out.normal = normal;
    sample_out.rough = clamp(center.rough, 0.04, 1.0);
    sample_out.alpha = alpha;
    sample_out.height = center.h;
    sample_out.sss = clamp(center.sss, 0.0, 1.0);
    sample_out.ao = clamp(center.ao, 0.0, 1.0);
    return sample_out;
}
