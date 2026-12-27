// SPDX-License-Identifier: MPL-2.0
//! Anti-benchmark-theater `--release` physics-floor proof comparing MapSynth's
//! pure-math holographic engines (`crystal`, `pcb`, `weave_micro`, `micro_stats`)
//! and `Tessera` RTIN `micromesh` clusters against Nanite-class dense geometry
//! and conventional 2K/4K PBR texture stacks.
//!
//! Methodology:
//! - `std::hint::black_box` wraps every evaluated input and output.
//! - Explicit warmup passes precede every timed window.
//! - Reports `min`, `p50` (median), and `p99` (nearest-rank) across repeated runs.
//! - Explicitly flags host OS/arch caveat (CPU reference timings on this machine,
//!   not a discrete GPU shader run).
//!
//! Writes structured JSON receipt to:
//!   `docs/amok/holo-beyond-nanite/assets/nanite_vs_holo_bench.json`

use mapsynth::crystal::{self, CrystalKind, CrystalParams};
use mapsynth::holo::HoloSample;
use mapsynth::micro_stats::{self, to_mstat};
use mapsynth::micromesh;
use mapsynth::pcb::{self, PcbParams};
use mapsynth::weave_micro::{self, WeaveParams, WeavePattern};
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

struct DistStats {
    min: f64,
    p50: f64,
    p99: f64,
    runs: usize,
}

fn summarize(mut samples: Vec<f64>) -> DistStats {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let min = samples[0];
    let p50 = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let p99_idx = ((n as f64 * 0.99).ceil() as usize).saturating_sub(1).min(n - 1);
    let p99 = samples[p99_idx];
    DistStats { min, p50, p99, runs: n }
}

fn sink_sample(s: HoloSample) -> f32 {
    s.albedo[0] + s.albedo[1] + s.albedo[2] + s.normal[0] + s.normal[2] + s.rough + s.height + s.glint
}

fn bench_eval<F>(
    name: &str,
    samples_per_run: usize,
    warmup_runs: usize,
    timed_runs: usize,
    mut f: F,
) -> String
where
    F: FnMut(usize) -> HoloSample,
{
    for _ in 0..warmup_runs {
        let mut acc = 0.0f32;
        for i in 0..samples_per_run {
            acc += sink_sample(black_box(f(black_box(i))));
        }
        black_box(acc);
    }
    let mut times_ms = Vec::with_capacity(timed_runs);
    for _ in 0..timed_runs {
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for i in 0..samples_per_run {
            acc += sink_sample(black_box(f(black_box(i))));
        }
        black_box(acc);
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let st = summarize(times_ms);
    let ns_per_sample = |ms: f64| ms * 1_000_000.0 / samples_per_run as f64;
    let m_samples_per_sec = |ms: f64| (samples_per_run as f64 / (ms / 1000.0)) / 1_000_000.0;
    println!(
        "eval {:24} | min {:6.2} ns | p50 {:6.2} ns ({:5.2} M/s) | p99 {:6.2} ns",
        name,
        ns_per_sample(st.min),
        ns_per_sample(st.p50),
        m_samples_per_sec(st.p50),
        ns_per_sample(st.p99),
    );
    format!(
        concat!(
            "    {{\n",
            "      \"name\": \"{}\",\n",
            "      \"threads\": 1,\n",
            "      \"samples_per_run\": {},\n",
            "      \"warmup_runs\": {},\n",
            "      \"timed_runs\": {},\n",
            "      \"min_ns_per_sample\": {:.2},\n",
            "      \"p50_ns_per_sample\": {:.2},\n",
            "      \"p99_ns_per_sample\": {:.2},\n",
            "      \"min_ms\": {:.3},\n",
            "      \"p50_ms\": {:.3},\n",
            "      \"p99_ms\": {:.3},\n",
            "      \"p50_m_samples_per_sec\": {:.3}\n",
            "    }}"
        ),
        name,
        samples_per_run,
        warmup_runs,
        st.runs,
        ns_per_sample(st.min),
        ns_per_sample(st.p50),
        ns_per_sample(st.p99),
        st.min,
        st.p50,
        st.p99,
        m_samples_per_sec(st.p50),
    )
}

fn bench_bake<F, T>(
    name: &str,
    size: usize,
    threads: usize,
    warmup_runs: usize,
    timed_runs: usize,
    mut f: F,
) -> String
where
    F: FnMut() -> T,
{
    for _ in 0..warmup_runs {
        black_box(f());
    }
    let mut times_ms = Vec::with_capacity(timed_runs);
    for _ in 0..timed_runs {
        let t0 = Instant::now();
        let out = black_box(f());
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        drop(out);
    }
    let st = summarize(times_ms);
    let texels = (size * size) as f64;
    // Standard 4-map packed disk/texel: diff RGBA8 (4) + nor RGBA8 (4) + rough R8 (1) + disp R16 (2) = 11 B
    // Full uncompressed 4x RGBA8 GPU texture set = 16 B/texel
    let mb_packed_11 = texels * 11.0 / (1024.0 * 1024.0);
    let mb_rgba8x4_16 = texels * 16.0 / (1024.0 * 1024.0);
    let mb_s_packed = mb_packed_11 / (st.p50 / 1000.0);
    let mb_s_rgba8x4 = mb_rgba8x4_16 / (st.p50 / 1000.0);
    let m_tex_s = texels / (st.p50 / 1000.0) / 1_000_000.0;
    println!(
        "bake {:24} | {}^2 ({} thr) | min {:6.2} ms | p50 {:6.2} ms ({:6.1} MB/s @11B, {:6.1} MB/s @16B) | p99 {:6.2} ms",
        name, size, threads, st.min, st.p50, mb_s_packed, mb_s_rgba8x4, st.p99
    );
    format!(
        concat!(
            "    {{\n",
            "      \"name\": \"{}\",\n",
            "      \"size\": {},\n",
            "      \"texels\": {},\n",
            "      \"threads\": {},\n",
            "      \"warmup_runs\": {},\n",
            "      \"timed_runs\": {},\n",
            "      \"min_ms\": {:.3},\n",
            "      \"p50_ms\": {:.3},\n",
            "      \"p99_ms\": {:.3},\n",
            "      \"p50_m_texels_per_sec\": {:.3},\n",
            "      \"p50_mb_per_sec_11b_pbr\": {:.2},\n",
            "      \"p50_mb_per_sec_16b_rgba8x4\": {:.2}\n",
            "    }}"
        ),
        name,
        size,
        size * size,
        threads,
        warmup_runs,
        st.runs,
        st.min,
        st.p50,
        st.p99,
        m_tex_s,
        mb_s_packed,
        mb_s_rgba8x4,
    )
}

struct RtinErrDiag {
    max_err_mm: f32,
    worst_x: usize,
    worst_y: usize,
    on_border: bool,
    texels_over_tol: usize,
}

/// Diagnose where the worst RTIN height discrepancy occurs relative to `tol_m`.
fn diagnose_rtin_error(
    mm: &micromesh::MicroMesh,
    h: &mapsynth::field::Field,
    size_m: f32,
    tol_m: f32,
) -> RtinErrDiag {
    let n = h.n;
    let texel = size_m / n as f32;
    let mut worst = 0.0f32;
    let mut worst_x = 0usize;
    let mut worst_y = 0usize;
    let mut over = vec![false; n * n];
    for t in &mm.tris {
        let p = t.map(|v| mm.pos[v as usize]);
        let (x0, x1) = (
            p.iter().map(|q| q[0]).fold(f32::MAX, f32::min),
            p.iter().map(|q| q[0]).fold(f32::MIN, f32::max),
        );
        let (y0, y1) = (
            p.iter().map(|q| q[1]).fold(f32::MAX, f32::min),
            p.iter().map(|q| q[1]).fold(f32::MIN, f32::max),
        );
        let d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
            - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if d.abs() < 1e-12 {
            continue;
        }
        let mut y = (y0 / texel).round() as usize;
        while y as f32 * texel <= y1 + 1e-6 {
            let mut x = (x0 / texel).round() as usize;
            while x as f32 * texel <= x1 + 1e-6 {
                let (px, py) = (x as f32 * texel, y as f32 * texel);
                let l1 =
                    ((p[1][0] - px) * (p[2][1] - py) - (p[2][0] - px) * (p[1][1] - py)) / d;
                let l2 =
                    ((p[2][0] - px) * (p[0][1] - py) - (p[0][0] - px) * (p[2][1] - py)) / d;
                let l3 = 1.0 - l1 - l2;
                if l1 >= -1e-4 && l2 >= -1e-4 && l3 >= -1e-4 {
                    let tx = x % n;
                    let ty = y % n;
                    let z = l1 * p[0][2] + l2 * p[1][2] + l3 * p[2][2];
                    let err = (z - h.d[ty * n + tx]).abs();
                    if err > tol_m {
                        over[ty * n + tx] = true;
                    }
                    if err > worst {
                        worst = err;
                        worst_x = tx;
                        worst_y = ty;
                    }
                }
                x += 1;
            }
            y += 1;
        }
    }
    let texels_over_tol = over.into_iter().filter(|&b| b).count();
    let on_border = worst_x == 0 || worst_y == 0 || worst_x + 1 == n || worst_y + 1 == n;
    RtinErrDiag {
        max_err_mm: worst * 1000.0,
        worst_x,
        worst_y,
        on_border,
        texels_over_tol,
    }
}

fn dense_grid_bytes(grid_side: u64) -> (u64, u64, u64) {
    // 32 B/vert (pos f32x3 + normal f32x3 + uv f32x2) + 12 B/tri (u32x3)
    let verts = (grid_side + 1) * (grid_side + 1);
    let tris = grid_side * grid_side * 2;
    let bytes = verts * 32 + tris * 12;
    (verts, tris, bytes)
}

fn main() {
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    let threads = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(1);
    let host_os = std::env::consts::OS;
    let host_arch = std::env::consts::ARCH;
    let host_caveat = if host_os == "macos" && host_arch == "aarch64" {
        "Apple Silicon (macos/aarch64) CPU reference timings only; not a discrete GPU shader benchmark. Single-threaded eval numbers reflect one P-core/E-core scheduler placement with black_box guards; tile bakes (crystal::bake_tile, pcb::bake, weave_micro::bake) use std::thread::scope across available logical cores."
    } else {
        "Host CPU reference timings only; not a discrete GPU shader benchmark."
    };

    println!("=== MapSynth Nanite-vs-Holo Physics-Floor Benchmark ===");
    println!("profile={profile} os={host_os} arch={host_arch} threads={threads}");
    println!("caveat: {host_caveat}\n");

    // 1. Single-threaded eval throughput over a spatially varying 256x256 grid (65,536 samples)
    let side = 256usize;
    let samples = side * side;
    let warm_eval = 3usize;
    let runs_eval = 25usize;

    let obsidian_params = CrystalParams::preset(CrystalKind::Obsidian);
    let quartz_params = CrystalParams::preset(CrystalKind::Quartz);
    let pcb_params = PcbParams::emerald_enig(42);
    let weave_params = WeaveParams::default();

    let mut eval_json = Vec::new();
    eval_json.push(bench_eval("crystal::look(obsidian)", samples, warm_eval, runs_eval, |i| {
        let x = (i % side) as f32 + 0.5;
        let y = (i / side) as f32 + 0.5;
        let px = 0.12 / side as f32;
        crystal::look(CrystalKind::Obsidian, [x * px, y * px, 0.0], [0.0, 0.0, 1.0], px, &obsidian_params)
    }));
    eval_json.push(bench_eval("crystal::look(quartz)", samples, warm_eval, runs_eval, |i| {
        let x = (i % side) as f32 + 0.5;
        let y = (i / side) as f32 + 0.5;
        let px = 0.12 / side as f32;
        crystal::look(CrystalKind::Quartz, [x * px, y * px, 0.0], [0.0, 0.0, 1.0], px, &quartz_params)
    }));
    eval_json.push(bench_eval("pcb::look(emerald)", samples, warm_eval, runs_eval, |i| {
        let x = ((i % side) as f32 + 0.5) / side as f32 - 0.5;
        let y = ((i / side) as f32 + 0.5) / side as f32 - 0.5;
        let size_m = 0.02f32;
        let px = size_m / side as f32;
        pcb::look(&pcb_params, x * size_m, y * size_m, px)
    }));
    eval_json.push(bench_eval("weave_micro::look(bedouin)", samples, warm_eval, runs_eval, |i| {
        let x = (i % side) as f32 + 0.5;
        let y = (i / side) as f32 + 0.5;
        let px = 0.08 / side as f32;
        weave_micro::look(WeavePattern::BedouinDiamond, [x * px, y * px], px, &weave_params)
    }));
    println!();

    // 2. Tile bake throughput (multi-threaded std::thread::scope: 256^2 & 512^2 crystal, plus 256^2 pcb & weave)
    let mut bake_json = Vec::new();
    bake_json.push(bench_bake("crystal::bake_tile(obsidian)", 256, threads, 2, 15, || {
        crystal::bake_tile(CrystalKind::Obsidian, 256, 0.12, &obsidian_params)
    }));
    bake_json.push(bench_bake("crystal::bake_tile(obsidian)", 512, threads, 1, 9, || {
        crystal::bake_tile(CrystalKind::Obsidian, 512, 0.12, &obsidian_params)
    }));
    bake_json.push(bench_bake("pcb::bake(emerald)", 256, threads, 2, 11, || {
        pcb::bake(&pcb_params, 0.02, 256)
    }));
    bake_json.push(bench_bake("weave_micro::bake(bedouin)", 256, threads, 2, 11, || {
        weave_micro::bake(WeavePattern::BedouinDiamond, 256, 0.08, &weave_params)
    }));
    println!();

    // 3. Tessera RTIN micromesh clusterization at 256^2 and 512^2
    let mut rtin_json = Vec::new();
    let mut rtin_512_total_bytes = 0u64;
    let mut holo_obsidian_mstat = String::new();
    let rtin_warmup = 1usize;
    let rtin_runs = 5usize;
    for &n in &[256usize, 512usize] {
        let tile_m = 0.12f32;
        let mat = crystal::bake_tile(CrystalKind::Obsidian, n, tile_m, &obsidian_params);
        if n == 512 {
            let st = micro_stats::analyze_material(&mat, tile_m, "obsidian");
            holo_obsidian_mstat = to_mstat(&st);
        }
        let opts = micromesh::Options {
            tol: 0.00025,
            edge_band: 0.003,
            edge_leg: 2,
        };
        // Warmup before timed RTIN iterations
        for _ in 0..rtin_warmup {
            let _ = black_box(micromesh::build(&mat.height, tile_m, None, None, opts));
        }
        let mut rtin_times_ms = Vec::with_capacity(rtin_runs);
        let mut last_mm = None;
        for _ in 0..rtin_runs {
            let t0 = Instant::now();
            let mm = black_box(micromesh::build(&mat.height, tile_m, None, None, opts));
            rtin_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_mm = Some(mm);
        }
        let st = summarize(rtin_times_ms);
        let mm = last_mm.expect("at least one RTIN build");
        let dense_tris = (2 * n * n) as u64;
        let rtin_tris = mm.tris.len() as u64;
        let rtin_verts = mm.pos.len() as u64;
        let meshlets = mm.meshlets.len() as u64;
        let max_v = mm.meshlets.iter().map(|m| m.verts).max().unwrap_or(0);
        let max_t = mm.meshlets.iter().map(|m| m.count).max().unwrap_or(0);
        let geom_bytes = rtin_verts * 32 + rtin_tris * 12;
        let header_bytes = meshlets * 128;
        let total_bytes = geom_bytes + header_bytes;
        let reduction_ratio = dense_tris as f64 / rtin_tris.max(1) as f64;
        let (_, _, dense_bytes) = dense_grid_bytes(n as u64);
        let byte_reduction = dense_bytes as f64 / total_bytes.max(1) as f64;
        let max_err_mm = mm.max_error(&mat.height, tile_m) * 1000.0;
        let diag = diagnose_rtin_error(&mm, &mat.height, tile_m, opts.tol);
        let err_tol_ratio = max_err_mm as f64 / (opts.tol as f64 * 1000.0);
        let tol_explanation = format!(
            "RTIN (micromesh.rs) bounds hypotenuse-midpoint error per split (|(h_a+h_b)/2 - h_mid| <= tol_m) and forces full texel splits along the tile border only; it does NOT check interior barycentric deviation against an unsplit parent triangle plane. Without an SDF edge_band, stacked sub-tol midpoint residuals and steep fracture edges yield max_error_mm={:.4} ({:.2}x tol_m={:.2} mm) at ({},{}) border={}, with {} of {} texels > tol_m.",
            diag.max_err_mm,
            err_tol_ratio,
            opts.tol * 1000.0,
            diag.worst_x,
            diag.worst_y,
            diag.on_border,
            diag.texels_over_tol,
            n * n,
        );
        if n == 512 {
            rtin_512_total_bytes = total_bytes;
        }
        println!(
            "rtin {:24} | {}^2 | {} tris ({:.2}x fewer) | {} verts | {} meshlets (max {}/{}) | {:.2} MiB ({:.2}x smaller) | max_err {:.4} mm ({:.2}x tol, {} tx > tol) | min {:.2} / p50 {:.2} / p99 {:.2} ms",
            "obsidian_rtin",
            n,
            rtin_tris,
            reduction_ratio,
            rtin_verts,
            meshlets,
            max_v,
            max_t,
            total_bytes as f64 / (1024.0 * 1024.0),
            byte_reduction,
            max_err_mm,
            err_tol_ratio,
            diag.texels_over_tol,
            st.min,
            st.p50,
            st.p99,
        );
        rtin_json.push(format!(
            concat!(
                "    {{\n",
                "      \"name\": \"obsidian_{n}x{n}\",\n",
                "      \"size\": {n},\n",
                "      \"tol_m\": 0.00025,\n",
                "      \"dense_tris\": {dense_tris},\n",
                "      \"dense_geom_bytes\": {dense_bytes},\n",
                "      \"rtin_tris\": {rtin_tris},\n",
                "      \"rtin_verts\": {rtin_verts},\n",
                "      \"meshlets\": {meshlets},\n",
                "      \"max_meshlet_verts\": {max_v},\n",
                "      \"max_meshlet_tris\": {max_t},\n",
                "      \"geom_bytes_32v_12t\": {geom_bytes},\n",
                "      \"meshlet_header_bytes_128b\": {header_bytes},\n",
                "      \"total_bytes\": {total_bytes},\n",
                "      \"tri_reduction_ratio\": {reduction_ratio:.3},\n",
                "      \"byte_reduction_ratio\": {byte_reduction:.3},\n",
                "      \"max_error_mm\": {max_err_mm:.4},\n",
                "      \"max_error_over_tol_ratio\": {err_tol_ratio:.3},\n",
                "      \"texels_over_tol\": {texels_over_tol},\n",
                "      \"worst_error_texel\": [{worst_x}, {worst_y}],\n",
                "      \"worst_error_on_border\": {on_border},\n",
                "      \"tol_discrepancy_explanation\": \"{tol_explanation}\",\n",
                "      \"warmup_runs\": {rtin_warmup},\n",
                "      \"timed_runs\": {runs},\n",
                "      \"min_ms\": {min_ms:.3},\n",
                "      \"p50_ms\": {p50_ms:.3},\n",
                "      \"p99_ms\": {p99_ms:.3}\n",
                "    }}"
            ),
            n = n,
            dense_tris = dense_tris,
            dense_bytes = dense_bytes,
            rtin_tris = rtin_tris,
            rtin_verts = rtin_verts,
            meshlets = meshlets,
            max_v = max_v,
            max_t = max_t,
            geom_bytes = geom_bytes,
            header_bytes = header_bytes,
            total_bytes = total_bytes,
            reduction_ratio = reduction_ratio,
            byte_reduction = byte_reduction,
            max_err_mm = max_err_mm,
            err_tol_ratio = err_tol_ratio,
            texels_over_tol = diag.texels_over_tol,
            worst_x = diag.worst_x,
            worst_y = diag.worst_y,
            on_border = diag.on_border,
            tol_explanation = tol_explanation,
            rtin_warmup = rtin_warmup,
            runs = st.runs,
            min_ms = st.min,
            p50_ms = st.p50,
            p99_ms = st.p99,
        ));
    }
    println!();

    // 4. Storage & VRAM physics-floor comparison
    let tex_2k = 2048u64 * 2048;
    let tex_4k = 4096u64 * 4096;
    // Standard 4-map PBR stack: diff RGBA8 (4 B) + nor RGBA8 (4 B) + rough R8 (1 B) + disp R16 (2 B) = 11 B/texel
    let pbr_2k_rgba8x4 = tex_2k * 16; // 64 MiB (diff+nor+rough+disp each RGBA8)
    let pbr_4k_uncomp_11b = tex_4k * 11; // 176 MiB
    let pbr_4k_rgba8x4 = tex_4k * 16; // 256 MiB
    // BC-compressed 4K: diff BC7 (1 B) + nor BC5 (1 B) + rough BC4 (0.5 B) + disp BC4 (0.5 B) = 3 B/texel = 48 MiB
    let pbr_4k_bc_base = tex_4k * 3;
    let pbr_4k_bc_mips = (pbr_4k_bc_base as f64 * 4.0 / 3.0).round() as u64;
    // BC-compressed 4K typical 3-map (no disp) + rough/metal: ~32-40 MiB; 2K BC-compressed = 12 MiB
    let pbr_2k_bc_base = tex_2k * 3;

    let (v512, t512, b512) = dense_grid_bytes(512);
    let (v1024, t1024, b1024) = dense_grid_bytes(1024);

    let preset_text = format!(
        "kind obsidian\ngrain_scale_m {}\nrelief_m {}\ncrack_density {}\nwet {}\nwear {}\nseed {}\n",
        obsidian_params.grain_scale_m,
        obsidian_params.relief_m,
        obsidian_params.crack_density,
        obsidian_params.wet,
        obsidian_params.wear,
        obsidian_params.seed,
    );
    let grist_json = crystal::grist_descriptor(CrystalKind::Obsidian).to_json();
    let preset_bytes = preset_text.len() as u64;
    let mstat_bytes = holo_obsidian_mstat.len() as u64;
    let grist_bytes = grist_json.len() as u64;
    let holo_total_bytes = preset_bytes + mstat_bytes + grist_bytes;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let shader_names = [
        "crystal.wgsl",
        "pcb.wgsl",
        "weave_micro.wgsl",
        "optics.wgsl",
        "grist_crystal_draw.wgsl",
    ];
    let mut shared_shader_wgsl_bytes = 0u64;
    let mut shader_entries = Vec::with_capacity(shader_names.len());
    for name in shader_names {
        let p = manifest_dir.join("src/shaders").join(name);
        let len = fs::metadata(&p)
            .unwrap_or_else(|e| panic!("stat shader '{}': {e}", p.display()))
            .len();
        shared_shader_wgsl_bytes += len;
        shader_entries.push(format!("      \"{name}\": {len}"));
    }
    let holo_plus_wgsl = holo_total_bytes + shared_shader_wgsl_bytes;

    let ratio = |num: u64, den: u64| num as f64 / den.max(1) as f64;
    println!("=== Storage / VRAM vs Pure-Math Holo Bundle ===");
    println!("MapSynth preset + .mstat 1 + Grist JSON : {} B ({} + {} + {})", holo_total_bytes, preset_bytes, mstat_bytes, grist_bytes);
    println!("Shared WGSL shader suite (5 files, once): {} B ({:.1} KiB)", shared_shader_wgsl_bytes, shared_shader_wgsl_bytes as f64 / 1024.0);
    println!("2K PBR BC7+BC5+BC4+BC4 (3 B/tx, no mips): {:.2} MiB ({:.0}x larger)", pbr_2k_bc_base as f64 / 1_048_576.0, ratio(pbr_2k_bc_base, holo_total_bytes));
    println!("2K PBR 4xRGBA8 (no mips)                : {:.2} MiB ({:.0}x larger)", pbr_2k_rgba8x4 as f64 / 1_048_576.0, ratio(pbr_2k_rgba8x4, holo_total_bytes));
    println!("4K PBR diff+nor+rough+disp (11 B/tx)    : {:.2} MiB ({:.0}x larger)", pbr_4k_uncomp_11b as f64 / 1_048_576.0, ratio(pbr_4k_uncomp_11b, holo_total_bytes));
    println!("4K PBR BC7+BC5+BC4+BC4 (3 B/tx, no mips): {:.2} MiB ({:.0}x larger)", pbr_4k_bc_base as f64 / 1_048_576.0, ratio(pbr_4k_bc_base, holo_total_bytes));
    println!("512^2 dense mesh (32B/v + 12B/t)        : {:.2} MiB ({:.0}x larger)", b512 as f64 / 1_048_576.0, ratio(b512, holo_total_bytes));
    println!("1024^2 dense mesh (32B/v + 12B/t)       : {:.2} MiB ({:.0}x larger)", b1024 as f64 / 1_048_576.0, ratio(b1024, holo_total_bytes));
    println!("512^2 Tessera RTIN meshlets             : {:.2} MiB ({:.0}x larger)", rtin_512_total_bytes as f64 / 1_048_576.0, ratio(rtin_512_total_bytes, holo_total_bytes));

    let out_dir = manifest_dir.join("docs/amok/holo-beyond-nanite/assets");
    fs::create_dir_all(&out_dir).expect("create assets dir");
    let out_path = out_dir.join("nanite_vs_holo_bench.json");

    let json = format!(
        concat!(
            "{{\n",
            "  \"schema\": \"mapsynth.nanite_vs_holo_bench.v1\",\n",
            "  \"build_profile\": \"{profile}\",\n",
            "  \"host\": {{\n",
            "    \"os\": \"{host_os}\",\n",
            "    \"arch\": \"{host_arch}\",\n",
            "    \"logical_cores\": {threads},\n",
            "    \"caveat\": \"{host_caveat}\"\n",
            "  }},\n",
            "  \"eval_throughput\": [\n",
            "{eval_entries}\n",
            "  ],\n",
            "  \"tile_bake\": [\n",
            "{bake_entries}\n",
            "  ],\n",
            "  \"tessera_rtin_micromesh\": [\n",
            "{rtin_entries}\n",
            "  ],\n",
            "  \"storage_comparison\": {{\n",
            "    \"vertex_bytes_formula\": \"32 B/vert (pos f32x3 + normal f32x3 + uv f32x2) + 12 B/tri (u32x3)\",\n",
            "    \"holo_bundle\": {{\n",
            "      \"preset_text_bytes\": {preset_bytes},\n",
            "      \"crystal_params_struct_bytes\": {struct_bytes},\n",
            "      \"mstat_v1_bytes\": {mstat_bytes},\n",
            "      \"grist_json_bytes\": {grist_bytes},\n",
            "      \"total_bytes\": {holo_total_bytes}\n",
            "    }},\n",
            "    \"shared_shader_wgsl_bytes\": {shared_shader_wgsl_bytes},\n",
            "    \"shared_shader_wgsl_files\": {{\n",
            "{shader_entries}\n",
            "    }},\n",
            "    \"holo_bundle_plus_shared_wgsl_bytes\": {holo_plus_wgsl},\n",
            "    \"storage_note\": \"Per-material holo_bundle excludes the shared WGSL shader suite ({shared_shader_wgsl_bytes} B across 5 files), which is loaded once per renderer and amortized across all materials.\",\n",
            "    \"pbr_2k_4x_rgba8_no_mips_bytes\": {pbr_2k_rgba8x4},\n",
            "    \"pbr_2k_bc7_bc5_bc4_bc4_no_mips_bytes\": {pbr_2k_bc_base},\n",
            "    \"pbr_4k_uncompressed_11b_no_mips_bytes\": {pbr_4k_uncomp_11b},\n",
            "    \"pbr_4k_4x_rgba8_no_mips_bytes\": {pbr_4k_rgba8x4},\n",
            "    \"pbr_4k_bc7_bc5_bc4_bc4_no_mips_bytes\": {pbr_4k_bc_base},\n",
            "    \"pbr_4k_bc7_bc5_bc4_bc4_with_mips_bytes\": {pbr_4k_bc_mips},\n",
            "    \"dense_512_mesh\": {{ \"verts\": {v512}, \"tris\": {t512}, \"bytes\": {b512} }},\n",
            "    \"dense_1024_mesh\": {{ \"verts\": {v1024}, \"tris\": {t1024}, \"bytes\": {b1024} }},\n",
            "    \"rtin_512_meshlets_bytes\": {rtin_512_total_bytes},\n",
            "    \"reduction_ratios_vs_holo_bundle\": {{\n",
            "      \"vs_2k_4x_rgba8\": {r_2k_rgba:.1},\n",
            "      \"vs_2k_bc_no_mips\": {r_2k_bc:.1},\n",
            "      \"vs_4k_uncompressed_11b\": {r_4k_11b:.1},\n",
            "      \"vs_4k_4x_rgba8\": {r_4k_rgba:.1},\n",
            "      \"vs_4k_bc_no_mips\": {r_4k_bc:.1},\n",
            "      \"vs_4k_bc_with_mips\": {r_4k_bc_mips:.1},\n",
            "      \"vs_dense_512_mesh\": {r_512:.1},\n",
            "      \"vs_dense_1024_mesh\": {r_1024:.1},\n",
            "      \"vs_rtin_512_meshlets\": {r_rtin_512:.1}\n",
            "    }}\n",
            "  }}\n",
            "}}\n"
        ),
        profile = profile,
        host_os = host_os,
        host_arch = host_arch,
        threads = threads,
        host_caveat = host_caveat,
        eval_entries = eval_json.join(",\n"),
        bake_entries = bake_json.join(",\n"),
        rtin_entries = rtin_json.join(",\n"),
        preset_bytes = preset_bytes,
        struct_bytes = std::mem::size_of::<CrystalParams>(),
        mstat_bytes = mstat_bytes,
        grist_bytes = grist_bytes,
        holo_total_bytes = holo_total_bytes,
        shared_shader_wgsl_bytes = shared_shader_wgsl_bytes,
        shader_entries = shader_entries.join(",\n"),
        holo_plus_wgsl = holo_plus_wgsl,
        pbr_2k_rgba8x4 = pbr_2k_rgba8x4,
        pbr_2k_bc_base = pbr_2k_bc_base,
        pbr_4k_uncomp_11b = pbr_4k_uncomp_11b,
        pbr_4k_rgba8x4 = pbr_4k_rgba8x4,
        pbr_4k_bc_base = pbr_4k_bc_base,
        pbr_4k_bc_mips = pbr_4k_bc_mips,
        v512 = v512,
        t512 = t512,
        b512 = b512,
        v1024 = v1024,
        t1024 = t1024,
        b1024 = b1024,
        rtin_512_total_bytes = rtin_512_total_bytes,
        r_2k_rgba = ratio(pbr_2k_rgba8x4, holo_total_bytes),
        r_2k_bc = ratio(pbr_2k_bc_base, holo_total_bytes),
        r_4k_11b = ratio(pbr_4k_uncomp_11b, holo_total_bytes),
        r_4k_rgba = ratio(pbr_4k_rgba8x4, holo_total_bytes),
        r_4k_bc = ratio(pbr_4k_bc_base, holo_total_bytes),
        r_4k_bc_mips = ratio(pbr_4k_bc_mips, holo_total_bytes),
        r_512 = ratio(b512, holo_total_bytes),
        r_1024 = ratio(b1024, holo_total_bytes),
        r_rtin_512 = ratio(rtin_512_total_bytes, holo_total_bytes),
    );
    fs::write(&out_path, json).expect("write nanite_vs_holo_bench.json");
    println!("\nWrote JSON receipt to {}", out_path.display());
}
