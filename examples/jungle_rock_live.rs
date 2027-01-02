// SPDX-License-Identifier: MPL-2.0
//! Live Apple M5 Metal / wgpu proof for the decoupled "Height-Softened" Jungle Rock Face
//! moonshot (`jungle_rock` + `jungle_flora` + `jungle_vines` + `32 B` `Grist` epiphytes).
//!
//! Zero texture bytes on GPU. Renders four proof images plus `receipt.json` in
//! `docs/design/jungle-rock-live/`:
//! - `jungle_rock_hero.png` (1280x720): full layered cliff with raking sunlight
//! - `jungle_rock_sequence_strip.png` (1920x720, 3x2): Base Rock -> + Sediment ->
//!   + Wet Runoff -> + Moss -> + 3D Crevice Vines -> + Analytic Flora & Grist Epiphytes
//! - `jungle_rock_wet_ab.png` (1280x360): live `wet = 0.0` (dry) vs `wet = 1.0` (soaked)
//! - `jungle_rock_macro_zoom.png` (1280x720): 0.45 m macro close-up proving zero texelation
//!
//! Run:
//! `cargo run --release --features gpu --example jungle_rock_live`

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("jungle_rock_live requires `--features gpu`");
}

#[cfg(feature = "gpu")]
fn main() {
    if let Err(err) = live::run() {
        eprintln!("jungle_rock_live failed: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "gpu")]
mod live {
    use std::path::PathBuf;
    use std::time::Instant;

    use bytemuck::{Pod, Zeroable};
    use mapsynth::grist_bridge::{GRIST_CRYSTAL_DRAW_WGSL, GRIST_STRIDE};
    use mapsynth::jungle_flora::{build_curved_card_mesh, FloraCardKind, JUNGLE_FLORA_WGSL};
    use mapsynth::jungle_rock::{
        eval_jungle_rock, JungleRockParams, JUNGLE_ROCK_WGSL, LAYER_ALL, LAYER_BASE_ROCK,
        LAYER_SEDIMENT, LAYER_WET_RUNOFF,
    };
    use mapsynth::jungle_vines::{
        build_vine_tube_mesh, grow_jungle_vines, CardAnchor, RockSurfaceProbe, VineParams,
    };
    use mapsynth::optics::OPTICS_WGSL;
    use wgpu::util::DeviceExt;

    const HERO_W: u32 = 1280;
    const HERO_H: u32 = 720;
    const TILE_W: u32 = 640;
    const TILE_H: u32 = 360;
    const CLIFF_W: f32 = 2.6;
    const CLIFF_H: f32 = 1.95;
    const GRID_X: u32 = 160;
    const GRID_Y: u32 = 120;
    const WARMUP_FRAMES: usize = 4;
    const TIMED_FRAMES: usize = 16;

    const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct SceneUniform {
        view_proj: [[f32; 4]; 4],
        eye_pos: [f32; 4],   // xyz world eye, w = time seconds (wind sway)
        light_dir: [f32; 4], // xyz unit dir to sun, w = ambient strength
        rock_a: [f32; 4],    // x=wetness, y=moss_cover, z=sediment, w=strata_tilt_rad
        rock_b: [f32; 4],    // x=relief_m, y=px_scale, z=exposure, w=fog_strength
        rock_u: [u32; 4],    // x=seed, y=layer_mask, z=draw_flags, w=0
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct RockVertex {
        cliff_xy: [f32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct VineVertexGpu {
        pos: [f32; 3],
        hanging: f32,
        normal: [f32; 3],
        u_coord: f32,
        v_coord: f32,
        _pad: [f32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct CardVertGpu {
        pos: [f32; 3],
        uv: [f32; 2],
        normal: [f32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct CardInstGpu {
        pos_scale: [f32; 4],   // xyz world pos, w scale
        normal_hang: [f32; 4], // xyz normal, w hanging
        tangent_var: [f32; 4], // xyz tangent, w variant+kind packed
        meta: [u32; 4],        // x=kind, y=variant, z=seed, w=0
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct GristCamera {
        view_proj: [[f32; 4]; 4],
        eye_pos: [f32; 4],
        light_dir: [f32; 4],
        light_color: [f32; 4],
    }

    const ROCK_SHADE_WGSL: &str = r#"
struct SceneU {
    view_proj: mat4x4f,
    eye_pos: vec4f,
    light_dir: vec4f,
    rock_a: vec4f,
    rock_b: vec4f,
    rock_u: vec4u,
};
@group(0) @binding(0) var<uniform> u: SceneU;

struct RockOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) cliff_xy: vec2f,
};

fn make_jr_params() -> JrParams {
    return JrParams(
        u.rock_u.x,
        u.rock_a.x,
        u.rock_a.y,
        u.rock_a.z,
        u.rock_a.w,
        u.rock_b.x,
        u.rock_u.y,
    );
}

@vertex
fn vs_rock(@location(0) cliff_xy: vec2f) -> RockOut {
    let p = make_jr_params();
    let h = jr_eval_base_height(cliff_xy, p);
    let world = vec3f(cliff_xy.x, cliff_xy.y, h);
    var out: RockOut;
    out.clip = u.view_proj * vec4f(world, 1.0);
    out.world = world;
    out.cliff_xy = cliff_xy;
    return out;
}

fn tonemap_aces(x: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_rock(in: RockOut) -> @location(0) vec4f {
    let p = make_jr_params();
    let px = clamp(max(length(dpdx(in.cliff_xy)), length(dpdy(in.cliff_xy))) * u.rock_b.y, 0.0001, 0.05);
    let s = jr_eval_jungle_rock(in.cliff_xy, px, p);

    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.eye_pos.xyz - in.world);
    let n = normalize(s.holo.normal);
    let ndl = max(dot(n, l), 0.0);
    let sky_hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let ao = mix(0.24, 1.0, s.crevice_ao * s.holo.open);

    // Wet dielectric Fresnel/GGX sheen (real water film raises F0 slightly & sharpens highlights).
    let wet_film = select(0.0, s.moisture, (u.rock_u.y & JR_LAYER_WET_RUNOFF) != 0u);
    let f0 = mix(vec3f(0.036), vec3f(0.055), wet_film * (1.0 - s.moss_mask));
    let sun_col = vec3f(3.2, 2.8, 2.25);
    let sky_col = mix(vec3f(0.06, 0.085, 0.075), vec3f(0.24, 0.36, 0.36), sky_hemi);

    let diff = s.holo.albedo * (sun_col * ndl * mix(0.28, 1.0, ao) + sky_col * ao * u.light_dir.w);
    let spec = opt_ggx_specular(n, v, l, s.holo.rough, f0) * sun_col * ndl * mix(0.45, 1.0, ao) * 1.35;

    // Cool canopy rim specular on wet ledges
    let rim = opt_fresnel_schlick(max(dot(n, v), 0.0), f0) * sky_col * wet_film * (1.0 - s.moss_mask) * (1.0 - s.holo.rough) * 1.45;

    // Tiny mica/water-droplet micro-glint (explicit multiplications, no pow)
    let ndh = max(dot(normalize(l + v), n), 0.0);
    let ndh4 = (ndh * ndh) * (ndh * ndh);
    let ndh16 = (ndh4 * ndh4) * (ndh4 * ndh4);
    let glint = s.holo.glint * (ndh16 * ndh16) * wet_film * 0.65;

    var col = (diff + spec + rim + vec3f(glint)) * u.rock_b.z;
    let dist = length(u.eye_pos.xyz - in.world);
    let fog = clamp((dist - 1.5) * 0.09 * u.rock_b.w, 0.0, 0.35);
    col = mix(col, vec3f(0.05, 0.075, 0.07), fog);
    return vec4f(tonemap_aces(col), 1.0);
}
"#;

    const VINE_WGSL: &str = r#"
struct SceneU {
    view_proj: mat4x4f,
    eye_pos: vec4f,
    light_dir: vec4f,
    rock_a: vec4f,
    rock_b: vec4f,
    rock_u: vec4u,
};
@group(0) @binding(0) var<uniform> u: SceneU;

struct VineOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) hanging: f32,
};

@vertex
fn vs_vine(
    @location(0) pos: vec3f,
    @location(1) hanging: f32,
    @location(2) normal: vec3f,
    @location(3) u_coord: f32,
    @location(4) v_coord: f32,
) -> VineOut {
    let t = u.eye_pos.w;
    let sway_amp = hanging * hanging * 0.022;
    let sway = vec3f(
        sin(t * 1.9 + pos.x * 4.5 + pos.y * 2.2) * sway_amp,
        cos(t * 1.3 + pos.x * 3.1) * sway_amp * 0.22,
        sin(t * 2.3 + pos.y * 5.0) * sway_amp * 0.45,
    );
    let world = pos + sway;
    var out: VineOut;
    out.clip = u.view_proj * vec4f(world, 1.0);
    out.world = world;
    out.normal = normalize(normal);
    out.uv = vec2f(u_coord, v_coord);
    out.hanging = hanging;
    return out;
}

fn tonemap_aces(x: vec3f) -> vec3f {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_vine(in: VineOut) -> @location(0) vec4f {
    let l = normalize(u.light_dir.xyz);
    let v = normalize(u.eye_pos.xyz - in.world);
    let n = normalize(in.normal);

    // Striated fibrous bark micro-grain along vine length
    let stria = sin(in.uv.x * 38.0 + sin(in.uv.y * 14.0) * 1.6) * 0.5 + 0.5;
    let knot = sin(in.uv.y * 24.0 + in.uv.x * 6.0) * 0.5 + 0.5;
    // Rich dark wet jungle umber-brown bark (no pale khaki)
    let dry_bark = mix(vec3f(0.036, 0.024, 0.014), vec3f(0.092, 0.064, 0.038), stria * 0.65 + knot * 0.35);
    // Mossy olive patina on upper bark faces
    let patina = clamp((n.y * 0.5 + 0.5) * 0.38 * u.rock_a.y, 0.0, 0.45);
    var albedo = mix(dry_bark, vec3f(0.055, 0.105, 0.032), patina);
    let wet = u.rock_a.x * 0.85;
    albedo *= 1.0 - 0.38 * wet;

    let rough = mix(0.84, 0.38, wet * (1.0 - patina));
    let ndl = max(dot(n, l), 0.0);
    let sky = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let sun_col = vec3f(3.2, 2.8, 2.25);
    let sky_col = mix(vec3f(0.05, 0.075, 0.06), vec3f(0.22, 0.32, 0.30), sky);
    let diff = albedo * (sun_col * ndl + sky_col * u.light_dir.w);
    let spec = opt_ggx_specular(n, v, l, rough, vec3f(0.04)) * sun_col * ndl;
    return vec4f(tonemap_aces((diff + spec) * u.rock_b.z), 1.0);
}
"#;

    const CARD_SHADE_WGSL: &str = r#"
struct SceneU {
    view_proj: mat4x4f,
    eye_pos: vec4f,
    light_dir: vec4f,
    rock_a: vec4f,
    rock_b: vec4f,
    rock_u: vec4u,
};
@group(0) @binding(0) var<uniform> u: SceneU;

struct CardOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) uv: vec2f,
    @location(2) t_basis: vec3f,
    @location(3) b_basis: vec3f,
    @location(4) n_basis: vec3f,
    @location(5) @interpolate(flat) kind: u32,
    @location(6) @interpolate(flat) variant: u32,
    @location(7) @interpolate(flat) seed: u32,
};

@vertex
fn vs_card(
    @location(0) lpos: vec3f,
    @location(1) luv: vec2f,
    @location(2) lnorm: vec3f,
    @location(3) pos_scale: vec4f,
    @location(4) normal_hang: vec4f,
    @location(5) tangent_var: vec4f,
    @location(6) card_info: vec4u,
) -> CardOut {
    let n = normalize(normal_hang.xyz);
    var t = tangent_var.xyz - n * dot(tangent_var.xyz, n);
    if (dot(t, t) < 1e-6) {
        t = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.8);
        t = normalize(t - n * dot(t, n));
    } else {
        t = normalize(t);
    }
    let b = normalize(cross(n, t));

    let hang = normal_hang.w;
    let time = u.eye_pos.w;
    let phase = f32(card_info.z & 1023u) * 0.017;
    let flutter = sin(time * 2.8 + phase) * (0.004 + hang * 0.016);

    let sc = pos_scale.w;
    let offset = (t * lpos.x + b * lpos.y + n * (lpos.z + flutter * (luv.y * 0.5 + 0.5))) * sc;
    let world = pos_scale.xyz + offset;
    let w_norm = normalize(t * lnorm.x + b * lnorm.y + n * lnorm.z);

    var out: CardOut;
    out.clip = u.view_proj * vec4f(world, 1.0);
    out.world = world;
    out.uv = luv;
    out.t_basis = t;
    out.b_basis = b;
    out.n_basis = w_norm;
    out.kind = card_info.x;
    out.variant = card_info.y;
    out.seed = card_info.z;
    return out;
}

fn tonemap_aces(x: vec3f) -> vec3f {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_card(in: CardOut) -> @location(0) vec4f {
    let px = clamp(max(length(dpdx(in.uv)), length(dpdy(in.uv))), 0.0015, 0.12);
    let s = jf_eval_flora(in.kind, in.uv, in.variant, px);
    if (s.alpha < 0.35) {
        discard;
    }

    let n_base = normalize(in.n_basis);
    let t_b = normalize(in.t_basis);
    let b_b = normalize(in.b_basis);
    var n = normalize(t_b * s.normal.x + b_b * s.normal.y + n_base * s.normal.z);
    let v = normalize(u.eye_pos.xyz - in.world);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let l = normalize(u.light_dir.xyz);
    let ndl = max(dot(n, l), 0.0);
    let sky = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);

    // Subtle per-instance botanical hue/brightness variation
    let jit = (f32((in.seed >> 4u) & 255u) / 255.0 - 0.5);
    let wet = u.rock_a.x * 0.65;
    var albedo = clamp(s.albedo * (1.0 + jit * 0.18), vec3f(0.0), vec3f(1.0));
    albedo *= 1.0 - 0.18 * wet;

    let rough = mix(s.rough, max(s.rough * 0.55, 0.14), wet * select(1.0, 0.25, in.kind == 3u));
    let sun_col = vec3f(3.2, 2.8, 2.25);
    let sky_col = mix(vec3f(0.06, 0.09, 0.07), vec3f(0.26, 0.38, 0.34), sky);
    let diff = albedo * (sun_col * ndl * mix(0.40, 1.0, s.ao) + sky_col * s.ao * u.light_dir.w);
    let spec = opt_ggx_specular(n, v, l, rough, vec3f(0.045)) * sun_col * ndl;
    let sss = opt_subsurface_wrap(n, v, l, albedo * vec3f(1.25, 1.42, 0.70), 0.45, s.sss * 1.1) * sun_col;

    return vec4f(tonemap_aces((diff + spec + sss) * u.rock_b.z), 1.0);
}
"#;

    const BG_WGSL: &str = r#"
struct BgOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f };
@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> BgOut {
    var p = vec2f(-1.0, -1.0);
    if (vid == 1u) { p = vec2f(3.0, -1.0); }
    else if (vid == 2u) { p = vec2f(-1.0, 3.0); }
    var o: BgOut;
    o.clip = vec4f(p, 0.9999, 1.0);
    o.uv = p * 0.5 + 0.5;
    return o;
}
@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4f {
    let low = vec3f(0.018, 0.024, 0.022);
    let high = vec3f(0.052, 0.082, 0.072);
    return vec4f(mix(low, high, clamp(in.uv.y, 0.0, 1.0)), 1.0);
}
"#;

    fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn norm(a: [f32; 3]) -> [f32; 3] {
        let l = dot(a, a).sqrt().max(1e-8);
        [a[0] / l, a[1] / l, a[2] / l]
    }
    fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
        let f = norm(sub(target, eye));
        let s = norm(cross(f, up));
        let u = cross(s, f);
        [
            [s[0], u[0], -f[0], 0.0],
            [s[1], u[1], -f[1], 0.0],
            [s[2], u[2], -f[2], 0.0],
            [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
        ]
    }
    fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
        let f = 1.0 / (fovy * 0.5).tan();
        [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, (far * near) / (near - far), 0.0],
        ]
    }
    fn mul_m4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let mut out = [[0.0; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = (0..4).map(|k| a[k][r] * b[c][k]).sum();
            }
        }
        out
    }
    fn stats_ms(samples: &[f64]) -> (f64, f64, f64) {
        let mut s = samples.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let min = s[0];
        let p50 = s[s.len() / 2];
        let p99 = s[((s.len() - 1) as f64 * 0.99).round() as usize];
        (min, p50, p99)
    }

    fn build_rock_grid() -> (Vec<RockVertex>, Vec<u32>) {
        let mut verts = Vec::with_capacity(((GRID_X + 1) * (GRID_Y + 1)) as usize);
        let mut idx = Vec::with_capacity((GRID_X * GRID_Y * 6) as usize);
        for iy in 0..=GRID_Y {
            let v = iy as f32 / GRID_Y as f32;
            for ix in 0..=GRID_X {
                let u = ix as f32 / GRID_X as f32;
                verts.push(RockVertex { cliff_xy: [(u - 0.5) * CLIFF_W, (v - 0.5) * CLIFF_H] });
            }
        }
        let stride = GRID_X + 1;
        for iy in 0..GRID_Y {
            for ix in 0..GRID_X {
                let a = iy * stride + ix;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                idx.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        (verts, idx)
    }

    fn make_target(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("jr_color"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("jr_depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let cv = color.create_view(&Default::default());
        let dv = depth.create_view(&Default::default());
        (color, cv, dv)
    }

    fn read_rgba(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, w: u32, h: u32) -> Vec<u8> {
        let row = w * 4;
        let pad = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jr_readback"),
            size: u64::from(pad) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pad), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut out = Vec::with_capacity((row * h) as usize);
        if let Ok(view) = buf.slice(..).get_mapped_range() {
            for y in 0..h as usize {
                let s = y * pad as usize;
                out.extend_from_slice(&view[s..s + row as usize]);
            }
        }
        buf.unmap();
        out
    }

    fn mean_luma(rgba: &[u8]) -> f64 {
        let srgb_to_lin = |c: u8| -> f64 {
            let x = f64::from(c) / 255.0;
            if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
        };
        let mut sum = 0.0_f64;
        let n = (rgba.len() / 4).max(1) as f64;
        for px in rgba.chunks_exact(4) {
            sum += 0.2126 * srgb_to_lin(px[0]) + 0.7152 * srgb_to_lin(px[1]) + 0.0722 * srgb_to_lin(px[2]);
        }
        sum / n
    }

    fn draw_label(rgba: &mut [u8], img_w: u32, x0: usize, y0: usize, text: &str) {
        let scale = 2usize;
        let pad_x = 6usize;
        let pad_y = 4usize;
        let bw = text.len() * 6 * scale + pad_x * 2;
        let bh = 7 * scale + pad_y * 2;
        for y in y0..(y0 + bh) {
            for x in x0..(x0 + bw) {
                if x < img_w as usize && y * (img_w as usize) * 4 + x * 4 + 3 < rgba.len() {
                    let i = (y * img_w as usize + x) * 4;
                    rgba[i] = (rgba[i] as u16 * 35 / 100) as u8;
                    rgba[i + 1] = (rgba[i + 1] as u16 * 35 / 100) as u8;
                    rgba[i + 2] = (rgba[i + 2] as u16 * 35 / 100) as u8;
                    rgba[i + 3] = 255;
                }
            }
        }
        let glyph = |ch: char| -> [u8; 7] {
            match ch {
                'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
                'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
                'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
                'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
                'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
                'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
                'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
                'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
                'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
                'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
                'M' => [0x11, 0x1B, 0x15, 0x11, 0x11, 0x11, 0x11],
                'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
                'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
                'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
                'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
                'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
                'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
                'V' => [0x11, 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x04],
                'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
                'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
                '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
                '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
                '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
                '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
                '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
                '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
                '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
                '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
                '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
                '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
                '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
                _ => [0x00; 7],
            }
        };
        let mut cx = x0 + pad_x;
        let cy = y0 + pad_y;
        for ch in text.chars() {
            let bits = glyph(ch.to_ascii_uppercase());
            for (ry, &row) in bits.iter().enumerate() {
                for rx in 0..5 {
                    if (row >> (4 - rx)) & 1 == 1 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                let x = cx + rx * scale + sx;
                                let y = cy + ry * scale + sy;
                                let i = (y * img_w as usize + x) * 4;
                                if i + 3 < rgba.len() {
                                    rgba[i] = 240; rgba[i + 1] = 205; rgba[i + 2] = 115; rgba[i + 3] = 255;
                                }
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    pub fn run() -> Result<(), String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("request_adapter: {e}"))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("jungle_rock_live"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("request_device: {e}"))?;

        // 1. Generate CPU procedural geometry (0 texture bytes!)
        let rock_params = JungleRockParams {
            seed: 1337,
            wetness: 0.72,
            moss_cover: 0.78,
            sediment: 0.65,
            strata_tilt_rad: 0.38,
            relief_m: 0.16,
            layer_mask: LAYER_ALL,
        };
        let (rock_verts, rock_idx) = build_rock_grid();

        // Grow crevice-seeking 3D pipe-model vines sampling the exact centered rock coordinates!
        // Fixes P0-1: rock renders centered at [-CLIFF_W/2..+CLIFF_W/2, -CLIFF_H/2..+CLIFF_H/2].
        let vine_params = VineParams {
            seed: 2027,
            bounds_xy: [CLIFF_W, CLIFF_H],
            root_count: 18,
            max_order: 3,
            max_segments: 1500,
            base_radius_m: 0.020,
            tendril_prob: 0.32,
            flower_density: 0.52,
        };
        let net = grow_jungle_vines(&vine_params, |x, y| {
            let s = eval_jungle_rock([x - CLIFF_W * 0.5, y - CLIFF_H * 0.5], 0.008, &rock_params);
            RockSurfaceProbe {
                height: s.base_height,
                normal: s.base_normal,
                crevice_ao: s.crevice_ao,
                moisture: s.moisture,
                moss_mask: s.moss_mask,
            }
        });
        let vine_mesh = build_vine_tube_mesh(&net, 6);
        let vine_verts_gpu: Vec<VineVertexGpu> = (0..vine_mesh.pos.len())
            .map(|i| VineVertexGpu {
                pos: [
                    vine_mesh.pos[i][0] - CLIFF_W * 0.5,
                    vine_mesh.pos[i][1] - CLIFF_H * 0.5,
                    vine_mesh.pos[i][2],
                ],
                hanging: vine_mesh.hanging[i],
                normal: vine_mesh.normal[i],
                u_coord: vine_mesh.uv[i][0],
                v_coord: vine_mesh.uv[i][1],
                _pad: [0.0; 3],
            })
            .collect();

        // Group botanical card instances by FloraCardKind (0..=3)
        let kinds = [FloraCardKind::LeafA, FloraCardKind::LeafB, FloraCardKind::Flower, FloraCardKind::MossTuft];
        let mut card_meshes = Vec::with_capacity(4);
        let mut card_groups: [Vec<CardInstGpu>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let push_anchor = |groups: &mut [Vec<CardInstGpu>; 4], a: &CardAnchor| {
            let k = (a.kind as usize).min(3);
            // Skip moss tufts on free-hanging tendrils (only nestle moss onto solid rock ledges).
            if k == 3 && a.hanging > 0.15 {
                return;
            }
            let (boost, z_off) = match k {
                0 => (0.94, 0.014),
                1 => (0.86, 0.016),
                2 => (0.80, 0.018),
                _ => (0.64, 0.004),
            };
            let ny = if k == 3 { a.normal[1] } else { a.normal[1] - 0.14 };
            let n = norm([a.normal[0], ny, a.normal[2]]);
            groups[k].push(CardInstGpu {
                pos_scale: [a.pos[0] - CLIFF_W * 0.5, a.pos[1] - CLIFF_H * 0.5, a.pos[2] + z_off, a.scale * boost],
                normal_hang: [n[0], n[1], n[2], a.hanging],
                tangent_var: [a.tangent[0], a.tangent[1], a.tangent[2], a.variant as f32],
                meta: [a.kind.min(3), a.variant & 3, a.seed, 0],
            });
        };
        for a in &net.cards {
            push_anchor(&mut card_groups, a);
        }
        // Pack 32-byte Grist epiphytes at natural 1.0x radius (no sticker inflation!)
        let mut epiphyte_bytes = Vec::with_capacity(net.epiphytes.len() * GRIST_STRIDE);
        for e in &net.epiphytes {
            let mut shifted = *e;
            shifted.at_radius[0] -= CLIFF_W * 0.5;
            shifted.at_radius[1] -= CLIFF_H * 0.5;
            shifted.at_radius[2] += 0.004;
            epiphyte_bytes.extend_from_slice(&shifted.to_bytes());
        }

        // Upload GPU buffers
        let rock_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rock_vb"),
            contents: bytemuck::cast_slice(&rock_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let rock_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rock_ib"),
            contents: bytemuck::cast_slice(&rock_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let vine_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vine_vb"),
            contents: bytemuck::cast_slice(&vine_verts_gpu),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vine_ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vine_ib"),
            contents: bytemuck::cast_slice(&vine_mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let epiphyte_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("epiphyte_grist_vb"),
            contents: &epiphyte_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });

        let mut total_mesh_bytes: u64 = rock_vbuf.size() + rock_ibuf.size() + vine_vbuf.size() + vine_ibuf.size() + epiphyte_buf.size();
        for (idx_k, &kind) in kinds.iter().enumerate() {
            let (cv, ci) = build_curved_card_mesh(kind, 0, 3);
            let cv_gpu: Vec<CardVertGpu> = cv.iter().map(|v| CardVertGpu { pos: v.pos, uv: v.uv, normal: v.normal }).collect();
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("card_vb"), contents: bytemuck::cast_slice(&cv_gpu), usage: wgpu::BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("card_ib"), contents: bytemuck::cast_slice(&ci), usage: wgpu::BufferUsages::INDEX,
            });
            let ib_inst = if card_groups[idx_k].is_empty() {
                None
            } else {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("card_inst"), contents: bytemuck::cast_slice(&card_groups[idx_k]), usage: wgpu::BufferUsages::VERTEX,
                });
                total_mesh_bytes += buf.size();
                Some(buf)
            };
            total_mesh_bytes += vb.size() + ib.size();
            card_meshes.push((vb, ib, ci.len() as u32, ib_inst, card_groups[idx_k].len() as u32));
        }

        let scene_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene_u"),
            size: std::mem::size_of::<SceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grist_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grist_cam_u"),
            size: std::mem::size_of::<GristCamera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        total_mesh_bytes += scene_ubuf.size() + grist_ubuf.size();

        let u_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_bg"),
            layout: &u_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: scene_ubuf.as_entire_binding() }],
        });
        let grist_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grist_bg"),
            layout: &u_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: grist_ubuf.as_entire_binding() }],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jr_pl"),
            bind_group_layouts: &[Some(&u_bgl)],
            immediate_size: 0,
        });

        let bg_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bg"), source: wgpu::ShaderSource::Wgsl(BG_WGSL.into()) });
        let bg_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg_pipe"),
            layout: None,
            vertex: wgpu::VertexState { module: &bg_mod, entry_point: Some("vs_bg"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &bg_mod, entry_point: Some("fs_bg"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: COLOR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let rock_src = format!("{OPTICS_WGSL}\n{JUNGLE_ROCK_WGSL}\n{ROCK_SHADE_WGSL}");
        let rock_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rock"), source: wgpu::ShaderSource::Wgsl(rock_src.into()) });
        let rock_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rock_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &rock_mod, entry_point: Some("vs_rock"), compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &rock_mod, entry_point: Some("fs_rock"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: COLOR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let vine_src = format!("{OPTICS_WGSL}\n{VINE_WGSL}");
        let vine_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("vine"), source: wgpu::ShaderSource::Wgsl(vine_src.into()) });
        let vine_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vine_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &vine_mod, entry_point: Some("vs_vine"), compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<VineVertexGpu>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Float32, 4 => Float32],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &vine_mod, entry_point: Some("fs_vine"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: COLOR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let card_src = format!("{OPTICS_WGSL}\n{JUNGLE_FLORA_WGSL}\n{CARD_SHADE_WGSL}");
        let card_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("card"), source: wgpu::ShaderSource::Wgsl(card_src.into()) });
        let card_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("card_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &card_mod, entry_point: Some("vs_card"), compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<CardVertGpu>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x3],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<CardInstGpu>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Uint32x4],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &card_mod, entry_point: Some("fs_card"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: COLOR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let grist_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("epiphyte_grist"), source: wgpu::ShaderSource::Wgsl(GRIST_CRYSTAL_DRAW_WGSL.into()),
        });
        let grist_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("epiphyte_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &grist_mod, entry_point: Some("vs_main"), compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: GRIST_STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Uint32x4],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &grist_mod, entry_point: Some("fs_main"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: COLOR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let render_view = |cv: &wgpu::TextureView, dv: &wgpu::TextureView, eye: [f32; 3], target: [f32; 3], aspect: f32, fovy: f32, layer_mask: u32, wetness: f32, draw_vines: bool, draw_flora: bool, fog: f32| {
            let vp = mul_m4(perspective(fovy, aspect, 0.05, 25.0), look_at(eye, target, [0.0, 1.0, 0.0]));
            let light = norm([0.62, 0.68, 0.39]);
            let u = SceneUniform {
                view_proj: vp,
                eye_pos: [eye[0], eye[1], eye[2], 0.35],
                light_dir: [light[0], light[1], light[2], 0.66],
                rock_a: [wetness, rock_params.moss_cover, rock_params.sediment, rock_params.strata_tilt_rad],
                rock_b: [rock_params.relief_m, 1.0, 1.24, fog],
                rock_u: [rock_params.seed, layer_mask, 0, 0],
            };
            queue.write_buffer(&scene_ubuf, 0, bytemuck::bytes_of(&u));
            let gc = GristCamera {
                view_proj: vp,
                eye_pos: [eye[0], eye[1], eye[2], 1.0],
                light_dir: [light[0], light[1], light[2], 0.55],
                light_color: [3.2, 2.8, 2.25, 1.0],
            };
            queue.write_buffer(&grist_ubuf, 0, bytemuck::bytes_of(&gc));

            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("jr_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: cv, resolve_target: None, depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.02, g: 0.025, b: 0.022, a: 1.0 }), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: dv,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&bg_pipe);
                pass.draw(0..3, 0..1);

                pass.set_pipeline(&rock_pipe);
                pass.set_bind_group(0, &scene_bg, &[]);
                pass.set_vertex_buffer(0, rock_vbuf.slice(..));
                pass.set_index_buffer(rock_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..rock_idx.len() as u32, 0, 0..1);

                if draw_vines && !vine_mesh.indices.is_empty() {
                    pass.set_pipeline(&vine_pipe);
                    pass.set_bind_group(0, &scene_bg, &[]);
                    pass.set_vertex_buffer(0, vine_vbuf.slice(..));
                    pass.set_index_buffer(vine_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..vine_mesh.indices.len() as u32, 0, 0..1);
                }

                if draw_flora {
                    pass.set_pipeline(&card_pipe);
                    pass.set_bind_group(0, &scene_bg, &[]);
                    for (vb, ib, ic, inst_opt, count) in &card_meshes {
                        if let Some(inst_buf) = inst_opt {
                            pass.set_vertex_buffer(0, vb.slice(..));
                            pass.set_vertex_buffer(1, inst_buf.slice(..));
                            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..*ic, 0, 0..*count);
                        }
                    }
                    if !net.epiphytes.is_empty() {
                        pass.set_pipeline(&grist_pipe);
                        pass.set_bind_group(0, &grist_bg, &[]);
                        pass.set_vertex_buffer(0, epiphyte_buf.slice(..));
                        pass.draw(0..6, 0..net.epiphytes.len() as u32);
                    }
                }
            }
            queue.submit([enc.finish()]);
        };

        let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/design/jungle-rock-live");
        std::fs::create_dir_all(&out_dir).map_err(|e| format!("create_dir_all: {e}"))?;

        let (hero_tex, hero_cv, hero_dv) = make_target(&device, HERO_W, HERO_H);
        let hero_eye = [-0.26, 0.14, 1.54];
        let hero_target = [0.02, 0.0, 0.02];

        // Benchmark hero render (4 warmup / 16 timed, zero readback in hot loop!)
        let mut frame_ms = Vec::with_capacity(TIMED_FRAMES);
        for f in 0..(WARMUP_FRAMES + TIMED_FRAMES) {
            let t0 = Instant::now();
            render_view(&hero_cv, &hero_dv, hero_eye, hero_target, HERO_W as f32 / HERO_H as f32, 0.62, LAYER_ALL, 0.72, true, true, 0.5);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            if f >= WARMUP_FRAMES {
                frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let hero_px = read_rgba(&device, &queue, &hero_tex, HERO_W, HERO_H);
        image::save_buffer(out_dir.join("jungle_rock_hero.png"), &hero_px, HERO_W, HERO_H, image::ColorType::Rgba8)
            .map_err(|e| format!("save hero: {e}"))?;

        // Macro close-up (pick densest flower/leaf cluster anchor near center!)
        let focus_card = net.cards.iter()
            .filter(|c| c.kind == 2 || c.kind == 1)
            .min_by(|a, b| {
                let da = (a.pos[0] - CLIFF_W * 0.5).powi(2) + (a.pos[1] - CLIFF_H * 0.5).powi(2);
                let db = (b.pos[0] - CLIFF_W * 0.5).powi(2) + (b.pos[1] - CLIFF_H * 0.5).powi(2);
                da.total_cmp(&db)
            })
            .map(|c| [c.pos[0] - CLIFF_W * 0.5, c.pos[1] - CLIFF_H * 0.5, c.pos[2]])
            .unwrap_or([0.0, 0.0, 0.05]);
        let macro_eye = add(focus_card, [-0.10, 0.06, 0.44]);
        render_view(&hero_cv, &hero_dv, macro_eye, focus_card, HERO_W as f32 / HERO_H as f32, 0.62, LAYER_ALL, 0.78, true, true, 0.0);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let macro_px = read_rgba(&device, &queue, &hero_tex, HERO_W, HERO_H);
        image::save_buffer(out_dir.join("jungle_rock_macro_zoom.png"), &macro_px, HERO_W, HERO_H, image::ColorType::Rgba8)
            .map_err(|e| format!("save macro: {e}"))?;

        // 3x2 layer progression strip (mirrors Hodgson's breakdown sequence live!)
        let (tile_tex, tile_cv, tile_dv) = make_target(&device, TILE_W, TILE_H);
        let stages: [(&str, u32, f32, bool, bool); 6] = [
            ("1. BASE ROCK", LAYER_BASE_ROCK, 0.0, false, false),
            ("2. + SEDIMENT", LAYER_BASE_ROCK | LAYER_SEDIMENT, 0.0, false, false),
            ("3. + WET RUNOFF", LAYER_BASE_ROCK | LAYER_SEDIMENT | LAYER_WET_RUNOFF, 0.72, false, false),
            ("4. + MOSS", LAYER_ALL, 0.72, false, false),
            ("5. + 3D VINES", LAYER_ALL, 0.72, true, false),
            ("6. + FLORA & GRIST", LAYER_ALL, 0.72, true, true),
        ];
        let strip_w = TILE_W * 3;
        let strip_h = TILE_H * 2;
        let mut strip = vec![0u8; (strip_w * strip_h * 4) as usize];
        for (idx_s, &(label, mask, wet, vines, flora)) in stages.iter().enumerate() {
            render_view(&tile_cv, &tile_dv, hero_eye, hero_target, TILE_W as f32 / TILE_H as f32, 0.62, mask, wet, vines, flora, 0.5);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let mut px = read_rgba(&device, &queue, &tile_tex, TILE_W, TILE_H);
            draw_label(&mut px, TILE_W, 10, 10, label);
            let ox = (idx_s % 3) as usize * TILE_W as usize;
            let oy = (idx_s / 3) as usize * TILE_H as usize;
            for y in 0..TILE_H as usize {
                let sr = y * TILE_W as usize * 4;
                let dr = ((oy + y) * strip_w as usize + ox) * 4;
                strip[dr..dr + TILE_W as usize * 4].copy_from_slice(&px[sr..sr + TILE_W as usize * 4]);
            }
        }
        image::save_buffer(out_dir.join("jungle_rock_sequence_strip.png"), &strip, strip_w, strip_h, image::ColorType::Rgba8)
            .map_err(|e| format!("save strip: {e}"))?;

        // Dry vs Wet live A/B toggle (visual full-scene + honest rock-only linear luminance measurement!)
        render_view(&tile_cv, &tile_dv, hero_eye, hero_target, TILE_W as f32 / TILE_H as f32, 0.62, LAYER_ALL, 0.0, false, false, 0.5);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let lum_dry = mean_luma(&read_rgba(&device, &queue, &tile_tex, TILE_W, TILE_H));
        render_view(&tile_cv, &tile_dv, hero_eye, hero_target, TILE_W as f32 / TILE_H as f32, 0.62, LAYER_ALL, 1.0, false, false, 0.5);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let lum_wet = mean_luma(&read_rgba(&device, &queue, &tile_tex, TILE_W, TILE_H));

        render_view(&tile_cv, &tile_dv, hero_eye, hero_target, TILE_W as f32 / TILE_H as f32, 0.62, LAYER_ALL, 0.0, true, true, 0.5);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut dry_px = read_rgba(&device, &queue, &tile_tex, TILE_W, TILE_H);
        draw_label(&mut dry_px, TILE_W, 10, 10, "WET = 0.0 DRY");

        render_view(&tile_cv, &tile_dv, hero_eye, hero_target, TILE_W as f32 / TILE_H as f32, 0.62, LAYER_ALL, 1.0, true, true, 0.5);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut wet_px = read_rgba(&device, &queue, &tile_tex, TILE_W, TILE_H);
        draw_label(&mut wet_px, TILE_W, 10, 10, "WET = 1.0 SOAKED");

        let ab_w = TILE_W * 2;
        let mut ab = vec![0u8; (ab_w * TILE_H * 4) as usize];
        for y in 0..TILE_H as usize {
            let sr = y * TILE_W as usize * 4;
            let dr = y * ab_w as usize * 4;
            ab[dr..dr + TILE_W as usize * 4].copy_from_slice(&dry_px[sr..sr + TILE_W as usize * 4]);
            ab[dr + TILE_W as usize * 4..dr + 2 * TILE_W as usize * 4].copy_from_slice(&wet_px[sr..sr + TILE_W as usize * 4]);
            for dx in 0..2 {
                let p = dr + (TILE_W as usize - 1 + dx) * 4;
                ab[p] = 240; ab[p + 1] = 205; ab[p + 2] = 115; ab[p + 3] = 255;
            }
        }
        image::save_buffer(out_dir.join("jungle_rock_wet_ab.png"), &ab, ab_w, TILE_H, image::ColorType::Rgba8)
            .map_err(|e| format!("save wet_ab: {e}"))?;

        let (f_min, f_p50, f_p99) = stats_ms(&frame_ms);
        let wet_darken_pct = ((lum_dry - lum_wet) / lum_dry.max(1e-6)) * 100.0;
        let receipt = format!(
            concat!(
                "{{\n",
                "  \"adapter\": \"{}\",\n",
                "  \"backend\": \"{:?}\",\n",
                "  \"resolution\": [{}, {}],\n",
                "  \"material_texture_bytes\": 0,\n",
                "  \"material_texture_note\": \"0 sampled material/atlas textures; GPU allocates only offscreen color+depth render targets.\",\n",
                "  \"wet_measure_note\": \"lum_dry and lum_wet measure rock-only linear luminance (LAYER_ALL, no vines/flora, post-ACES decoded from sRGB).\",\n",
                "  \"warmup_frames\": {},\n",
                "  \"timed_frames\": {},\n",
                "  \"frame_ms\": {{ \"min\": {:.4}, \"p50\": {:.4}, \"p99\": {:.4} }},\n",
                "  \"rock_tris\": {},\n",
                "  \"vine_nodes\": {},\n",
                "  \"vine_tris\": {},\n",
                "  \"card_instances\": {},\n",
                "  \"card_counts_by_kind\": {{ \"leaf_a\": {}, \"leaf_b\": {}, \"flower\": {}, \"moss_tuft\": {} }},\n",
                "  \"epiphyte_instances\": {},\n",
                "  \"epiphyte_bytes\": {},\n",
                "  \"total_gpu_mesh_and_uniform_bytes\": {},\n",
                "  \"lum_dry\": {:.5},\n",
                "  \"lum_wet\": {:.5},\n",
                "  \"wet_darken_pct\": {:.2}\n",
                "}}\n"
            ),
            info.name,
            info.backend,
            HERO_W,
            HERO_H,
            WARMUP_FRAMES,
            TIMED_FRAMES,
            f_min,
            f_p50,
            f_p99,
            rock_idx.len() / 3,
            net.nodes.len(),
            vine_mesh.indices.len() / 3,
            net.cards.len(),
            card_groups[0].len(),
            card_groups[1].len(),
            card_groups[2].len(),
            card_groups[3].len(),
            net.epiphytes.len(),
            epiphyte_bytes.len(),
            total_mesh_bytes,
            lum_dry,
            lum_wet,
            wet_darken_pct,
        );
        std::fs::write(out_dir.join("receipt.json"), receipt).map_err(|e| format!("write receipt: {e}"))?;

        println!(
            "[JUNGLE_ROCK] adapter={} backend={:?} tex_bytes=0B rock_tris={} vine_nodes={} vine_tris={} cards={} (A={} B={} Flw={} Moss={}) epiphytes={} ({} B) gpu_bytes={} frame_p50={:.3}ms (min={:.3}ms p99={:.3}ms) wet_darken={:.2}%",
            info.name,
            info.backend,
            rock_idx.len() / 3,
            net.nodes.len(),
            vine_mesh.indices.len() / 3,
            net.cards.len(),
            card_groups[0].len(),
            card_groups[1].len(),
            card_groups[2].len(),
            card_groups[3].len(),
            net.epiphytes.len(),
            epiphyte_bytes.len(),
            total_mesh_bytes,
            f_p50,
            f_min,
            f_p99,
            wet_darken_pct,
        );
        Ok(())
    }
}
