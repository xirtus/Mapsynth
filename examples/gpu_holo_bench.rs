// SPDX-License-Identifier: MPL-2.0
//! Real GPU compute & holographic 3D benchmark (Apple M5 Metal via `wgpu 30.0.2`).
//!
//! Run with:
//! `cargo run --release --features gpu --example gpu_holo_bench`
//!
//! Validates & benchmarks:
//! 1. `src/shaders/grist_crystal_pack.wgsl` on 100,000 live grains + 64-grain CPU parity check.
//! 2. `src/shaders/crystal.wgsl` standalone at 1920x1080.
//! 3. `src/shaders/pcb.wgsl` standalone at 1920x1080.
//! 4. `src/shaders/weave_micro.wgsl` standalone at 1920x1080.
//! 5. `src/shaders/crystal_holo3d.wgsl` (15 deg ray-march + shadow + Airy + SSS) at 1920x1080.
//!
//! Outputs:
//! - `docs/maxvalue/holo-beyond-nanite/assets/gpu_crystal_holo3d_1080p.png`
//! - `docs/maxvalue/holo-beyond-nanite/assets/gpu_holo_bench.json`

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("run with --features gpu");
    std::process::exit(2);
}

#[cfg(feature = "gpu")]
mod bench {
    use std::path::PathBuf;
    use std::time::Instant;
    use wgpu::util::DeviceExt;

    const WIDTH: u32 = 1920;
    const HEIGHT: u32 = 1080;
    const TOTAL_PIXELS: u64 = (WIDTH as u64) * (HEIGHT as u64);
    const GRAIN_COUNT: usize = 100_000;
    const SPOT_CHECKS: usize = 64;
    const WARMUP_RUNS: usize = 2;
    const TIMED_RUNS: usize = 10;

    const OPTICS_WGSL: &str = include_str!("../src/shaders/optics.wgsl");
    const CRYSTAL_WGSL: &str = include_str!("../src/shaders/crystal.wgsl");
    const PCB_WGSL: &str = include_str!("../src/shaders/pcb.wgsl");
    const WEAVE_WGSL: &str = include_str!("../src/shaders/weave_micro.wgsl");
    const GRIST_PACK_WGSL: &str = include_str!("../src/shaders/grist_crystal_pack.wgsl");
    const CRYSTAL_HOLO3D_WGSL: &str = include_str!("../src/shaders/crystal_holo3d.wgsl");

    const CRYSTAL_BENCH_ENTRY: &str = "
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> cfg: vec4u;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= cfg.x || gid.y >= cfg.y) { return; }
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(cfg.x), f32(cfg.y));
    let p = vec3f((uv.x - 0.5) * 0.16, (uv.y - 0.5) * 0.09, 0.0);
    let px = 0.16 / f32(cfg.x);
    let kind = (gid.x * 3u) / cfg.x;
    let params = CrystalParams(0.024, 0.015, 0.45, 0.20, 0.06, 101u + kind * 100u + cfg.w);
    let s = crystal_look(kind, p, vec3f(0.0, 0.0, 1.0), px, params);
    let l = normalize(vec3f(0.62, 0.38, 0.68));
    let ndl = max(dot(s.normal, l), 0.0);
    let col = clamp(s.albedo * (0.22 + 1.15 * ndl) * (0.45 + 0.55 * s.open) + vec3f(s.glint * 0.35), vec3f(0.0), vec3f(1.0));
    textureStore(out_tex, vec2i(i32(gid.x), i32(gid.y)), vec4f(col, 1.0));
}
";

    const PCB_BENCH_ENTRY: &str = "
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> cfg: vec4u;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= cfg.x || gid.y >= cfg.y) { return; }
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(cfg.x), f32(cfg.y));
    let p = PcbParams(0.00254, 0.00038, PCB_MASK_EMERALD_GREEN, PCB_FINISH_ENIG_GOLD, 0.08, 0.12, 0.05, 42u + cfg.w);
    let px = 0.048 / f32(cfg.x);
    let s = pcb_look(p, (uv.x - 0.5) * 0.048, (uv.y - 0.5) * 0.027, px);
    let l = normalize(vec3f(0.55, 0.42, 0.72));
    let ndl = max(dot(s.normal, l), 0.0);
    let col = clamp(s.albedo * (0.25 + 1.10 * ndl) + vec3f(s.glint * 0.25), vec3f(0.0), vec3f(1.0));
    textureStore(out_tex, vec2i(i32(gid.x), i32(gid.y)), vec4f(col, 1.0));
}
";

    const WEAVE_BENCH_ENTRY: &str = "
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> cfg: vec4u;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= cfg.x || gid.y >= cfg.y) { return; }
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(cfg.x), f32(cfg.y));
    let p = WmParams(0.0022, 3u, 180.0, 0.10, 0.08, 0.45, 77u + cfg.w);
    let px = 0.042 / f32(cfg.x);
    let s = weave_micro_look(0u, vec2f((uv.x - 0.5) * 0.042, (uv.y - 0.5) * 0.024), px, p);
    let l = normalize(vec3f(0.58, 0.35, 0.73));
    let ndl = max(dot(s.normal, l), 0.0);
    let col = clamp(s.albedo * (0.24 + 1.08 * ndl) * (0.40 + 0.60 * s.open) + vec3f(s.glint * 0.20), vec3f(0.0), vec3f(1.0));
    textureStore(out_tex, vec2i(i32(gid.x), i32(gid.y)), vec4f(col, 1.0));
}
";

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GrainRaw {
        at_radius: [f32; 4],
        packed: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PackDescRaw {
        color_a: [f32; 4],
        color_b: [f32; 4],
        shape_bits: u32,
        count: u32,
        seed_salt: u32,
        pad: u32,
    }

    #[derive(Clone, Copy, Debug)]
    struct StatsMs {
        min: f64,
        p50: f64,
        p99: f64,
    }

    fn stats_ms(mut samples: Vec<f64>) -> StatsMs {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let min = samples[0];
        let p50 = if n % 2 == 1 {
            samples[n / 2]
        } else {
            0.5 * (samples[n / 2 - 1] + samples[n / 2])
        };
        let p99_idx = (((n - 1) as f64) * 0.99).round() as usize;
        let p99 = samples[p99_idx.min(n - 1)];
        StatsMs { min, p50, p99 }
    }

    struct BenchResult {
        name: &'static str,
        gpu: Option<StatsMs>,
        wall: StatsMs,
        mpix_per_s: f64,
    }

    struct PackBenchResult {
        gpu: Option<StatsMs>,
        wall: StatsMs,
        grains_per_s: f64,
        spot_total: usize,
        spot_passed: usize,
        max_rgb_lsb_err: u8,
        max_wet_lsb_err: u8,
        min_normal_dot: f32,
    }

    struct GpuCtx {
        device: wgpu::Device,
        queue: wgpu::Queue,
        has_timestamps: bool,
        timestamp_period_ns: f64,
        query_set: Option<wgpu::QuerySet>,
        resolve_buf: Option<wgpu::Buffer>,
        read_buf: Option<wgpu::Buffer>,
        adapter_name: String,
        device_type: String,
        backend: String,
    }

    impl GpuCtx {
        fn new() -> Self {
            let instance = wgpu::Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
            .expect("GPU adapter");
            let info = adapter.get_info();
            let has_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
            let required_features = if has_timestamps {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("mapsynth_holo_bench"),
                required_features,
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .expect("GPU device");

            let timestamp_period_ns = if has_timestamps {
                queue.get_timestamp_period() as f64
            } else {
                0.0
            };

            let (query_set, resolve_buf, read_buf) = if has_timestamps {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("holo_ts"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                let res = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("holo_ts_resolve"),
                    size: 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let rd = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("holo_ts_read"),
                    size: 16,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                (Some(qs), Some(res), Some(rd))
            } else {
                (None, None, None)
            };

            Self {
                device,
                queue,
                has_timestamps,
                timestamp_period_ns,
                query_set,
                resolve_buf,
                read_buf,
                adapter_name: info.name,
                device_type: format!("{:?}", info.device_type),
                backend: format!("{:?}", info.backend),
            }
        }

        fn validated_compute_pipeline(&self, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                panic!("WGSL validation failed for {label}: {err}");
            }
            pipe
        }

        fn time_compute<F>(&self, mut dispatch: F) -> (Option<f64>, f64)
        where
            F: FnMut(&mut wgpu::ComputePass<'_>),
        {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let ts_writes = self.query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bench_pass"),
                    timestamp_writes: ts_writes,
                });
                dispatch(&mut pass);
            }
            if let (Some(qs), Some(res), Some(rd)) = (&self.query_set, &self.resolve_buf, &self.read_buf) {
                enc.resolve_query_set(qs, 0..2, res, 0);
                enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
            }
            let t0 = Instant::now();
            self.queue.submit([enc.finish()]);
            self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let gpu_ms = if let Some(rd) = &self.read_buf {
                rd.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map ts"));
                self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll ts");
                let bytes = rd.slice(..).get_mapped_range().expect("mapped ts");
                let t_start = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
                let t_end = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
                drop(bytes);
                rd.unmap();
                Some(t_end.wrapping_sub(t_start) as f64 * self.timestamp_period_ns / 1.0e6)
            } else {
                None
            };
            (gpu_ms, wall_ms)
        }

        fn read_buffer(&self, buf: &wgpu::Buffer, size: u64) -> Vec<u8> {
            let rd = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(buf, 0, &rd, 0, size);
            self.queue.submit([enc.finish()]);
            rd.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map read"));
            self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll read");
            let out = rd.slice(..).get_mapped_range().expect("mapped read").to_vec();
            rd.unmap();
            out
        }

        fn read_texture_rgba(&self, tex: &wgpu::Texture) -> Vec<u8> {
            let w = tex.width();
            let h = tex.height();
            let row = w * 4;
            let padded_row = row.next_multiple_of(256);
            let rd = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tex_readback"),
                size: (padded_row as u64) * (h as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &rd,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row),
                        rows_per_image: None,
                    },
                },
                tex.size(),
            );
            self.queue.submit([enc.finish()]);
            rd.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map tex"));
            self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll tex");
            let mapped = rd.slice(..).get_mapped_range().expect("mapped tex");
            let mut out = Vec::with_capacity((row * h) as usize);
            for y in 0..h as usize {
                let start = y * padded_row as usize;
                out.extend_from_slice(&mapped[start..start + row as usize]);
            }
            drop(mapped);
            rd.unmap();
            out
        }
    }

    // --- CPU mirror of `grist_crystal_pack.wgsl` for exact parity spot-checks ---

    fn norm3(v: [f32; 3]) -> [f32; 3] {
        let len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if !len2.is_finite() || len2 < 1e-16 {
            return [0.0, 0.0, 1.0];
        }
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    }

    fn oct_pack_cpu(n_in: [f32; 3]) -> u32 {
        mapsynth::grist_bridge::oct_pack_normal(n_in)
    }

    fn oct_unpack_cpu(p: u32) -> [f32; 3] {
        mapsynth::grist_bridge::oct_unpack_normal(p)
    }

    fn mixed3(a: u32, b: u32, c: u32) -> [u32; 3] {
        let mut x = a.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut y = b.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut z = c.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x = x.wrapping_add(y.wrapping_mul(z));
        y = y.wrapping_add(z.wrapping_mul(x));
        z = z.wrapping_add(x.wrapping_mul(y));
        x ^= x >> 16;
        y ^= y >> 16;
        z ^= z >> 16;
        x = x.wrapping_add(y.wrapping_mul(z));
        y = y.wrapping_add(z.wrapping_mul(x));
        z = z.wrapping_add(x.wrapping_mul(y));
        [x, y, z]
    }

    fn pack_grain_cpu(idx: u32, g: GrainRaw, desc: PackDescRaw) -> GrainRaw {
        let speed = f32::from_bits(g.packed[0]).clamp(0.0, 20.0);
        let vel_dir = oct_unpack_cpu(g.packed[1]);
        let up_dir = oct_unpack_cpu(g.packed[2]);
        let wet_u = g.packed[3] & 0xff;
        let wet = wet_u as f32 / 255.0;
        let seed_b = (g.packed[3] >> 8) & 0xff;

        let m = mixed3(idx ^ desc.seed_salt, seed_b, g.packed[2] ^ g.packed[1]);
        let grain_seed = m[0];
        let l = [
            (m[0] >> 8) as f32 / 16_777_216.0,
            (m[1] >> 8) as f32 / 16_777_216.0,
            (m[2] >> 8) as f32 / 16_777_216.0,
        ];

        let planes = desc.shape_bits & 0xff;
        let angularity = ((desc.shape_bits >> 8) & 0xff) as f32 / 255.0;
        let glint_base = ((desc.shape_bits >> 16) & 0xff) as f32 / 255.0;
        let rough_base = ((desc.shape_bits >> 24) & 0xff) as f32 / 255.0;

        let s_mix = 0.05 * speed.min(1.0);
        let base_axis = norm3([
            up_dir[0] + vel_dir[0] * s_mix,
            up_dir[1] + vel_dir[1] * s_mix,
            up_dir[2] + vel_dir[2] * s_mix,
        ]);
        let jitter_scale = 0.18 + 0.85 * angularity;
        let faceted_n = norm3([
            base_axis[0] + (l[0] - 0.5) * 2.0 * jitter_scale,
            base_axis[1] + (l[1] - 0.5) * 2.0 * jitter_scale,
            base_axis[2] + (l[2] - 0.5) * 2.0 * jitter_scale,
        ]);

        let wet_dark = 1.0 - wet * desc.color_a[3].clamp(0.0, 0.95);
        let rgb = [
            ((desc.color_a[0] + (desc.color_b[0] - desc.color_a[0]) * l[1]) * wet_dark).clamp(0.0, 1.0),
            ((desc.color_a[1] + (desc.color_b[1] - desc.color_a[1]) * l[1]) * wet_dark).clamp(0.0, 1.0),
            ((desc.color_a[2] + (desc.color_b[2] - desc.color_a[2]) * l[1]) * wet_dark).clamp(0.0, 1.0),
        ];

        let glint = (glint_base * (0.65 + 0.70 * l[2])).clamp(0.0, 1.0);
        let rough = (rough_base * (0.85 + 0.30 * l[0])).clamp(0.0, 1.0);

        GrainRaw {
            at_radius: g.at_radius,
            packed: [
                oct_pack_cpu(faceted_n),
                mapsynth::grist_bridge::pack_rgba8(rgb, wet),
                grain_seed,
                mapsynth::grist_bridge::pack_shape(planes, angularity, glint, rough),
            ],
        }
    }

    fn bench_grist_pack(ctx: &GpuCtx) -> PackBenchResult {
        let pipe = ctx.validated_compute_pipeline("grist_crystal_pack", GRIST_PACK_WGSL);

        let mut in_grains = Vec::with_capacity(GRAIN_COUNT);
        for i in 0..GRAIN_COUNT {
            let m = mixed3(i as u32, 0x13579bdf, 0x2468ace0);
            let u0 = (m[0] >> 8) as f32 / 16_777_216.0;
            let u1 = (m[1] >> 8) as f32 / 16_777_216.0;
            let u2 = (m[2] >> 8) as f32 / 16_777_216.0;
            let speed = u0 * 1.8;
            let vel = norm3([u0 * 2.0 - 1.0, u1 * 2.0 - 1.0, u2 * 0.5 + 0.1]);
            let up = norm3([(u1 - 0.5) * 0.6, (u2 - 0.5) * 0.6, 0.9]);
            let wet = u2 * 0.95;
            let l2_y_seed = (i % 256) as f32 / 255.0;
            let clear = 0.5 + 0.5 * u0;
            let heaped_open = 0.3 + 0.7 * u1;
            let packed_w = mapsynth::grist_bridge::pack_rgba8([wet, l2_y_seed, clear], heaped_open);
            in_grains.push(GrainRaw {
                at_radius: [
                    (u0 - 0.5) * 4.0,
                    (u1 - 0.5) * 4.0,
                    u2 * 0.25,
                    0.001 + 0.003 * u0,
                ],
                packed: [
                    speed.to_bits(),
                    oct_pack_cpu(vel),
                    oct_pack_cpu(up),
                    packed_w,
                ],
            });
        }

        let desc = PackDescRaw {
            color_a: [0.06, 0.34, 0.38, 0.38],
            color_b: [0.18, 0.72, 0.66, 0.0],
            shape_bits: mapsynth::grist_bridge::pack_shape(6, 0.78, 0.82, 0.22),
            count: GRAIN_COUNT as u32,
            seed_salt: 0x51a7_3b21,
            pad: 0,
        };

        let in_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grist_in"),
            contents: bytemuck::cast_slice(&in_grains),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let byte_len = (GRAIN_COUNT * std::mem::size_of::<GrainRaw>()) as u64;
        let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grist_out"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let desc_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grist_desc"),
            contents: bytemuck::bytes_of(&desc),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grist_pack_bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: desc_buf.as_entire_binding() },
            ],
        });

        let wg_x = (GRAIN_COUNT as u32).div_ceil(64);
        for _ in 0..WARMUP_RUNS {
            let _ = ctx.time_compute(|pass| {
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            });
        }
        let mut gpu_samples = Vec::with_capacity(TIMED_RUNS);
        let mut wall_samples = Vec::with_capacity(TIMED_RUNS);
        for _ in 0..TIMED_RUNS {
            let (g_ms, w_ms) = ctx.time_compute(|pass| {
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            });
            if let Some(ms) = g_ms {
                gpu_samples.push(ms);
            }
            wall_samples.push(w_ms);
        }

        let gpu = if gpu_samples.len() == TIMED_RUNS {
            Some(stats_ms(gpu_samples))
        } else {
            None
        };
        let wall = stats_ms(wall_samples);
        let ref_ms = gpu.unwrap_or(wall).p50.max(1e-6);
        let grains_per_s = (GRAIN_COUNT as f64) / (ref_ms / 1000.0);

        // Read back once outside timing loop and spot-check 64 grains evenly across all 100,000.
        let bytes = ctx.read_buffer(&out_buf, byte_len);
        let got: &[GrainRaw] = bytemuck::cast_slice(&bytes);
        let mut spot_passed = 0usize;
        let mut max_rgb_lsb_err = 0u8;
        let mut max_wet_lsb_err = 0u8;
        let mut min_normal_dot = 1.0f32;

        for s in 0..SPOT_CHECKS {
            let idx = (s * (GRAIN_COUNT - 1)) / (SPOT_CHECKS - 1);
            let expected = pack_grain_cpu(idx as u32, in_grains[idx], desc);
            let actual = got[idx];

            let pos_ok = (0..4).all(|k| (expected.at_radius[k] - actual.at_radius[k]).abs() <= 1e-6);
            let seed_ok = expected.packed[2] == actual.packed[2];

            let en = oct_unpack_cpu(expected.packed[0]);
            let an = oct_unpack_cpu(actual.packed[0]);
            let ndot = en[0] * an[0] + en[1] * an[1] + en[2] * an[2];
            min_normal_dot = min_normal_dot.min(ndot);

            let mut rgb_ok = true;
            for ch in 0..3 {
                let eb = ((expected.packed[1] >> (ch * 8)) & 0xff) as u8;
                let ab = ((actual.packed[1] >> (ch * 8)) & 0xff) as u8;
                let d = eb.abs_diff(ab);
                max_rgb_lsb_err = max_rgb_lsb_err.max(d);
                if d > 1 {
                    rgb_ok = false;
                }
            }
            let e_wet = ((expected.packed[1] >> 24) & 0xff) as u8;
            let a_wet = ((actual.packed[1] >> 24) & 0xff) as u8;
            let wet_d = e_wet.abs_diff(a_wet);
            max_wet_lsb_err = max_wet_lsb_err.max(wet_d);

            let mut shape_ok = (expected.packed[3] & 0xff) == (actual.packed[3] & 0xff);
            for ch in 1..4 {
                let eb = ((expected.packed[3] >> (ch * 8)) & 0xff) as u8;
                let ab = ((actual.packed[3] >> (ch * 8)) & 0xff) as u8;
                if eb.abs_diff(ab) > 1 {
                    shape_ok = false;
                }
            }

            if pos_ok && seed_ok && ndot >= 0.9999 && rgb_ok && wet_d <= 1 && shape_ok {
                spot_passed += 1;
            }
        }

        PackBenchResult {
            gpu,
            wall,
            grains_per_s,
            spot_total: SPOT_CHECKS,
            spot_passed,
            max_rgb_lsb_err,
            max_wet_lsb_err,
            min_normal_dot,
        }
    }

    fn bench_1080p_shader(
        ctx: &GpuCtx,
        name: &'static str,
        wgsl: &str,
        flags: u32,
        save_texture: bool,
    ) -> (BenchResult, Option<Vec<u8>>) {
        let pipe = ctx.validated_compute_pipeline(name, wgsl);
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(name),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let cfg_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cfg"),
            contents: bytemuck::cast_slice(&[WIDTH, HEIGHT, flags, 0u32]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: cfg_buf.as_entire_binding() },
            ],
        });

        let wg_x = WIDTH.div_ceil(8);
        let wg_y = HEIGHT.div_ceil(8);
        for _ in 0..WARMUP_RUNS {
            let _ = ctx.time_compute(|pass| {
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            });
        }
        let mut gpu_samples = Vec::with_capacity(TIMED_RUNS);
        let mut wall_samples = Vec::with_capacity(TIMED_RUNS);
        for _ in 0..TIMED_RUNS {
            let (g_ms, w_ms) = ctx.time_compute(|pass| {
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            });
            if let Some(ms) = g_ms {
                gpu_samples.push(ms);
            }
            wall_samples.push(w_ms);
        }

        let gpu = if gpu_samples.len() == TIMED_RUNS {
            Some(stats_ms(gpu_samples))
        } else {
            None
        };
        let wall = stats_ms(wall_samples);
        let ref_ms = gpu.unwrap_or(wall).p50.max(1e-6);
        let mpix_per_s = (TOTAL_PIXELS as f64 / 1.0e6) / (ref_ms / 1000.0);
        let pixels = if save_texture {
            Some(ctx.read_texture_rgba(&tex))
        } else {
            None
        };

        (BenchResult { name, gpu, wall, mpix_per_s }, pixels)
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
            'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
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
            '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
            '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
            ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
            '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
            '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            _ => [0; 7],
        }
    }

    fn overlay_badge(img: &mut image::RgbaImage, x0: u32, y0: u32, text: &str, scale: u32) {
        let w = img.width();
        let h = img.height();
        let pad_x = 10u32;
        let pad_y = 6u32;
        let tw = (text.chars().count() as u32) * 6 * scale;
        let th = 7 * scale;
        for y in y0..(y0 + th + 2 * pad_y).min(h) {
            for x in x0..(x0 + tw + 2 * pad_x).min(w) {
                let p = img.get_pixel_mut(x, y);
                p[0] = (p[0] as f32 * 0.28 + 10.0) as u8;
                p[1] = (p[1] as f32 * 0.28 + 14.0) as u8;
                p[2] = (p[2] as f32 * 0.28 + 20.0) as u8;
                p[3] = 255;
            }
        }
        let mut cx = x0 + pad_x;
        let cy = y0 + pad_y;
        for ch in text.chars() {
            let rows = glyph_5x7(ch);
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5u32 {
                    if (bits >> (4 - rx)) & 1 != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                let px = cx + rx * scale + sx;
                                let py = cy + (ry as u32) * scale + sy;
                                if px < w && py < h {
                                    img.put_pixel(px, py, image::Rgba([232, 240, 248, 255]));
                                }
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    fn json_escape(s: &str) -> String {
        s.replace('\\', "\\\\").replace('"', "\\\"")
    }

    fn fmt_stats(s: StatsMs) -> String {
        format!("{{\"min\": {:.4}, \"p50\": {:.4}, \"p99\": {:.4}}}", s.min, s.p50, s.p99)
    }

    fn fmt_opt_stats(s: Option<StatsMs>) -> String {
        match s {
            Some(v) => fmt_stats(v),
            None => "null".to_string(),
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct HoloConfigRaw {
        dims: [u32; 4],
        uv_bounds: [f32; 4],
        bake_info: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct HoloMipParamsRaw {
        dst_size: [u32; 4],
    }

    fn bench_holo3d_hiz(
        ctx: &GpuCtx,
        wgsl: &str,
        flags: u32,
        hiz_w: u32,
        hiz_h: u32,
    ) -> (BenchResult, BenchResult, Vec<u8>) {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crystal_holo3d_hiz"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let bake_pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("holo3d_bake_height"),
            layout: None,
            module: &module,
            entry_point: Some("bake_height"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mip_pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("holo3d_build_max_mip"),
            layout: None,
            module: &module,
            entry_point: Some("build_max_mip"),
            compilation_options: Default::default(),
            cache: None,
        });
        let trace_pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("holo3d_trace"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            panic!("WGSL validation failed for crystal_holo3d_hiz: {err}");
        }

        let mip_count = 32 - hiz_w.max(hiz_h).leading_zeros();
        let max_mip = mip_count - 1;
        let uv_min_x = -0.072_f32;
        let uv_span_x = 0.204_f32;
        let uv_min_y = -0.120_f32;
        let uv_span_y = 0.640_f32;

        let cfg = HoloConfigRaw {
            dims: [WIDTH, HEIGHT, flags, 0],
            uv_bounds: [uv_min_x, uv_min_y, 1.0 / uv_span_x, 1.0 / uv_span_y],
            bake_info: [hiz_w, hiz_h, mip_count, max_mip],
        };
        let cfg_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("holo_cfg"),
            contents: bytemuck::bytes_of(&cfg),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let hiz_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("holo_hiz_pyramid"),
            size: wgpu::Extent3d {
                width: hiz_w,
                height: hiz_h,
                depth_or_array_layers: 3,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let hiz_full_view = hiz_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("holo_hiz_full"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(mip_count),
            base_array_layer: 0,
            array_layer_count: Some(3),
            ..Default::default()
        });

        let mut mip_views = Vec::with_capacity(mip_count as usize);
        for lvl in 0..mip_count {
            mip_views.push(hiz_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("holo_hiz_mip"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: lvl,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(3),
                ..Default::default()
            }));
        }

        let gbuf_a_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("holo_gbuf_a"),
            size: wgpu::Extent3d {
                width: hiz_w,
                height: hiz_h,
                depth_or_array_layers: 3,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let gbuf_a_view = gbuf_a_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("holo_gbuf_a_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(3),
            ..Default::default()
        });

        let gbuf_b_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("holo_gbuf_b"),
            size: wgpu::Extent3d {
                width: hiz_w,
                height: hiz_h,
                depth_or_array_layers: 3,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let gbuf_b_view = gbuf_b_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("holo_gbuf_b_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(3),
            ..Default::default()
        });

        let bake_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("holo_bake_bg"),
            layout: &bake_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&mip_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&gbuf_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&gbuf_b_view),
                },
            ],
        });

        let mut mip_bgs = Vec::with_capacity((mip_count - 1) as usize);
        let mut mip_dims = Vec::with_capacity((mip_count - 1) as usize);
        for lvl in 1..mip_count {
            let dw = (hiz_w >> lvl).max(1);
            let dh = (hiz_h >> lvl).max(1);
            let mp = HoloMipParamsRaw {
                dst_size: [dw, dh, lvl - 1, u32::from(lvl == 1)],
            };
            let mp_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("holo_mip_cfg"),
                contents: bytemuck::bytes_of(&mp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("holo_mip_bg"),
                layout: &mip_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&mip_views[lvl as usize]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&mip_views[(lvl - 1) as usize]),
                    },
                    wgpu::BindGroupEntry { binding: 5, resource: mp_buf.as_entire_binding() },
                ],
            });
            mip_bgs.push(bg);
            mip_dims.push((dw, dh));
        }

        let out_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("crystal_holo3d_out"),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());
        let trace_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("holo_trace_bg"),
            layout: &trace_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&out_view) },
                wgpu::BindGroupEntry { binding: 1, resource: cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&hiz_full_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&gbuf_a_view) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&gbuf_b_view) },
            ],
        });

        // Measure bake_height + all build_max_mip passes using per-pass timestamp pairs
        // (avoids Metal cross-pass timestamp wraparound).
        let num_bake_passes = 1 + mip_bgs.len();
        let bake_ts = ctx.has_timestamps.then(|| {
            let count = (num_bake_passes * 2) as u32;
            let bytes = (count as u64) * 8;
            let qs = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("bake_ts"),
                ty: wgpu::QueryType::Timestamp,
                count,
            });
            let res = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_ts_res"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rd = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_ts_rd"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            (qs, res, rd, count, bytes)
        });

        let time_bake = || -> (Option<f64>, f64) {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let ts_writes = bake_ts.as_ref().map(|(qs, _, _, _, _)| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("holo_bake_height_pass"),
                    timestamp_writes: ts_writes,
                });
                pass.set_pipeline(&bake_pipe);
                pass.set_bind_group(0, &bake_bg, &[]);
                pass.dispatch_workgroups(hiz_w.div_ceil(8), hiz_h.div_ceil(8), 3);
            }
            for (i, (bg, (dw, dh))) in mip_bgs.iter().zip(mip_dims.iter()).enumerate() {
                let slot = ((i + 1) * 2) as u32;
                let ts_writes = bake_ts.as_ref().map(|(qs, _, _, _, _)| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(slot),
                    end_of_pass_write_index: Some(slot + 1),
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("holo_build_max_mip_pass"),
                    timestamp_writes: ts_writes,
                });
                pass.set_pipeline(&mip_pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 3);
            }
            if let Some((qs, res, rd, count, bytes)) = &bake_ts {
                enc.resolve_query_set(qs, 0..*count, res, 0);
                enc.copy_buffer_to_buffer(res, 0, rd, 0, *bytes);
            }
            let t0 = Instant::now();
            ctx.queue.submit([enc.finish()]);
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll bake");
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let gpu_ms = bake_ts.as_ref().map(|(_, _, rd, _, _)| {
                rd.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map bake ts"));
                ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll bake ts");
                let raw = rd.slice(..).get_mapped_range().expect("mapped bake ts");
                let mut total_ticks = 0u64;
                for i in 0..num_bake_passes {
                    let s = i * 16;
                    let ts = u64::from_le_bytes(raw[s..s + 8].try_into().expect("8B"));
                    let te = u64::from_le_bytes(raw[s + 8..s + 16].try_into().expect("8B"));
                    if te >= ts {
                        total_ticks = total_ticks.saturating_add(te - ts);
                    }
                }
                drop(raw);
                rd.unmap();
                (total_ticks as f64) * ctx.timestamp_period_ns / 1.0e6
            });
            (gpu_ms, wall_ms)
        };

        for _ in 0..WARMUP_RUNS {
            let _ = time_bake();
        }
        let mut bake_gpu = Vec::with_capacity(TIMED_RUNS);
        let mut bake_wall = Vec::with_capacity(TIMED_RUNS);
        for _ in 0..TIMED_RUNS {
            let (g, w) = time_bake();
            if let Some(ms) = g {
                bake_gpu.push(ms);
            }
            bake_wall.push(w);
        }
        let bake_gpu_s = (bake_gpu.len() == TIMED_RUNS).then(|| stats_ms(bake_gpu));
        let bake_wall_s = stats_ms(bake_wall);
        let bake_ref = bake_gpu_s.unwrap_or(bake_wall_s).p50.max(1e-6);
        let bake_mpix = ((hiz_w as u64 * hiz_h as u64 * 3) as f64 / 1.0e6) / (bake_ref / 1000.0);

        let wg_x = WIDTH.div_ceil(8);
        let wg_y = HEIGHT.div_ceil(8);
        for _ in 0..WARMUP_RUNS {
            let _ = ctx.time_compute(|pass| {
                pass.set_pipeline(&trace_pipe);
                pass.set_bind_group(0, &trace_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            });
        }
        let mut trace_gpu = Vec::with_capacity(TIMED_RUNS);
        let mut trace_wall = Vec::with_capacity(TIMED_RUNS);
        for _ in 0..TIMED_RUNS {
            let (g, w) = ctx.time_compute(|pass| {
                pass.set_pipeline(&trace_pipe);
                pass.set_bind_group(0, &trace_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            });
            if let Some(ms) = g {
                trace_gpu.push(ms);
            }
            trace_wall.push(w);
        }
        let trace_gpu_s = (trace_gpu.len() == TIMED_RUNS).then(|| stats_ms(trace_gpu));
        let trace_wall_s = stats_ms(trace_wall);
        let trace_ref = trace_gpu_s.unwrap_or(trace_wall_s).p50.max(1e-6);
        let trace_mpix = (TOTAL_PIXELS as f64 / 1.0e6) / (trace_ref / 1000.0);

        let pixels = ctx.read_texture_rgba(&out_tex);
        (
            BenchResult { name: "holo3d_bake", gpu: bake_gpu_s, wall: bake_wall_s, mpix_per_s: bake_mpix },
            BenchResult { name: "crystal_holo3d", gpu: trace_gpu_s, wall: trace_wall_s, mpix_per_s: trace_mpix },
            pixels,
        )
    }

    pub fn run() {
        let ctx = GpuCtx::new();
        let primary_timer = if ctx.has_timestamps {
            "timestamp_query"
        } else {
            "wall_submit_poll"
        };
        println!(
            "Adapter: {} ({}, {}) | timer: {}",
            ctx.adapter_name, ctx.device_type, ctx.backend, primary_timer
        );

        let pack = bench_grist_pack(&ctx);
        let pack_ms = pack.gpu.unwrap_or(pack.wall);
        println!(
            "grist_crystal_pack 100k: min={:.3} p50={:.3} p99={:.3} ms (wall p50={:.3} ms) | {:.1}M grains/s | spot-check {}/{} (rgb_lsb<={} wet_lsb<={} min_ndot={:.6})",
            pack_ms.min,
            pack_ms.p50,
            pack_ms.p99,
            pack.wall.p50,
            pack.grains_per_s / 1e6,
            pack.spot_passed,
            pack.spot_total,
            pack.max_rgb_lsb_err,
            pack.max_wet_lsb_err,
            pack.min_normal_dot,
        );

        let crystal_wgsl = format!("{CRYSTAL_WGSL}\n{CRYSTAL_BENCH_ENTRY}");
        let pcb_wgsl = format!("{PCB_WGSL}\n{PCB_BENCH_ENTRY}");
        let weave_wgsl = format!("{WEAVE_WGSL}\n{WEAVE_BENCH_ENTRY}");
        let holo3d_wgsl = format!("{OPTICS_WGSL}\n{CRYSTAL_WGSL}\n{CRYSTAL_HOLO3D_WGSL}");

        let (res_crystal, _) = bench_1080p_shader(&ctx, "crystal", &crystal_wgsl, 0, false);
        let (res_pcb, _) = bench_1080p_shader(&ctx, "pcb", &pcb_wgsl, 0, false);
        let (res_weave, _) = bench_1080p_shader(&ctx, "weave_micro", &weave_wgsl, 0, false);
        let hiz_w = 1024u32;
        let hiz_h = 1024u32;
        let (res_bake, res_holo, holo_rgba) = bench_holo3d_hiz(&ctx, &holo3d_wgsl, 1, hiz_w, hiz_h);

        let results = [&res_crystal, &res_pcb, &res_weave, &res_holo];
        let bake_p = res_bake.gpu.unwrap_or(res_bake.wall);
        println!(
            "{:<16} {}x{}x3: min={:.3} p50={:.3} p99={:.3} ms (wall p50={:.3} ms) | {:.1} MTex/s",
            res_bake.name, hiz_w, hiz_h, bake_p.min, bake_p.p50, bake_p.p99, res_bake.wall.p50, res_bake.mpix_per_s
        );
        for r in results {
            let p = r.gpu.unwrap_or(r.wall);
            println!(
                "{:<16} 1080p: min={:.3} p50={:.3} p99={:.3} ms (wall p50={:.3} ms) | {:.1} MPix/s",
                r.name, p.min, p.p50, p.p99, r.wall.p50, r.mpix_per_s
            );
        }

        let assets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("docs/maxvalue/holo-beyond-nanite/assets");
        std::fs::create_dir_all(&assets_dir).expect("create assets dir");

        let mut img = image::RgbaImage::from_raw(WIDTH, HEIGHT, holo_rgba).expect("rgba image");
        let pw = WIDTH / 3;
        overlay_badge(&mut img, 18, HEIGHT - 48, "OBSIDIAN + OIL AIRY", 2);
        overlay_badge(&mut img, pw + 18, HEIGHT - 48, "TEAL MINERAL + SSS", 2);
        overlay_badge(&mut img, 2 * pw + 18, HEIGHT - 48, "LABRADORITE BASALT + SCHILLER", 2);
        let holo_p50 = res_holo.gpu.unwrap_or(res_holo.wall).p50;
        let top_badge = format!(
            "GPU HIZ 1920X1080 | {} | {:.2} MS TRACE | {:.2} MS BAKE | {:.1} MPIX/S",
            ctx.adapter_name, holo_p50, bake_p.p50, res_holo.mpix_per_s
        );
        overlay_badge(&mut img, 18, 16, &top_badge, 2);

        let png_path = assets_dir.join("gpu_crystal_holo3d_1080p.png");
        img.save(&png_path).expect("save png");

        let mut shaders_json = String::new();
        for (i, r) in results.iter().enumerate() {
            if i > 0 {
                shaders_json.push_str(",\n");
            }
            let primary = r.gpu.unwrap_or(r.wall);
            let extra = if r.name == "crystal_holo3d" {
                format!(
                    ",\n      \"holo3d_bake_ms\": {:.4},\n      \"holo3d_trace_ms\": {:.4},\n      \"hiz_dims\": [{}, {}]",
                    bake_p.p50, primary.p50, hiz_w, hiz_h
                )
            } else {
                String::new()
            };
            shaders_json.push_str(&format!(
                "    \"{}\": {{\n      \"primary_timer\": \"{}\",\n      \"primary_ms\": {},\n      \"gpu_timestamp_ms\": {},\n      \"wall_submit_poll_ms\": {},\n      \"mpix_per_s\": {:.2}{}\n    }}",
                r.name,
                primary_timer,
                fmt_stats(primary),
                fmt_opt_stats(r.gpu),
                fmt_stats(r.wall),
                r.mpix_per_s,
                extra
            ));
        }

        let json = format!(
            "{{\n  \"adapter_name\": \"{}\",\n  \"device_type\": \"{}\",\n  \"backend\": \"{}\",\n  \"timestamp_query_supported\": {},\n  \"primary_timer\": \"{}\",\n  \"timestamp_period_ns\": {:.4},\n  \"resolution\": [{}, {}],\n  \"total_pixels\": {},\n  \"warmup_runs\": {},\n  \"timed_runs\": {},\n  \"holo3d_bake_ms\": {:.4},\n  \"holo3d_trace_ms\": {:.4},\n  \"holo3d_hiz_dims\": [{}, {}],\n  \"grist_pack_100k\": {{\n    \"grain_count\": {},\n    \"primary_timer\": \"{}\",\n    \"primary_ms\": {},\n    \"gpu_timestamp_ms\": {},\n    \"wall_submit_poll_ms\": {},\n    \"grains_per_s\": {:.0},\n    \"spot_checks_total\": {},\n    \"spot_checks_passed\": {},\n    \"max_rgb_lsb_err\": {},\n    \"max_wet_lsb_err\": {},\n    \"min_normal_dot\": {:.6}\n  }},\n  \"shaders\": {{\n{}\n  }}\n}}\n",
            json_escape(&ctx.adapter_name),
            json_escape(&ctx.device_type),
            json_escape(&ctx.backend),
            ctx.has_timestamps,
            primary_timer,
            ctx.timestamp_period_ns,
            WIDTH,
            HEIGHT,
            TOTAL_PIXELS,
            WARMUP_RUNS,
            TIMED_RUNS,
            bake_p.p50,
            holo_p50,
            hiz_w,
            hiz_h,
            GRAIN_COUNT,
            primary_timer,
            fmt_stats(pack.gpu.unwrap_or(pack.wall)),
            fmt_opt_stats(pack.gpu),
            fmt_stats(pack.wall),
            pack.grains_per_s,
            pack.spot_total,
            pack.spot_passed,
            pack.max_rgb_lsb_err,
            pack.max_wet_lsb_err,
            pack.min_normal_dot,
            shaders_json,
        );

        let json_path = assets_dir.join("gpu_holo_bench.json");
        std::fs::write(&json_path, json).expect("write json");
        println!("Saved:\n  {}\n  {}", png_path.display(), json_path.display());

        if pack.spot_passed != pack.spot_total {
            eprintln!("FAIL: grist_crystal_pack parity {}/{}", pack.spot_passed, pack.spot_total);
            std::process::exit(1);
        }
    }
}

#[cfg(feature = "gpu")]
fn main() {
    bench::run();
}
