// SPDX-License-Identifier: MPL-2.0
//! Cross-system proof connecting MapSynth's SEM-scale holographic engines
//! (`crystal`, `pcb`, `weave_micro`, `micro_stats`) to `Tessera` (`micromesh`
//! RTIN meshlets) and `Iguazu` (`GristGrainDescriptor` JSON).
//!
//! Emits real measured metrics (zero placeholders) to:
//!   - `docs/amok/sem-micro-holo/assets/bridge_metrics.json`
//!   - `docs/amok/sem-micro-holo/assets/*.mstat`
//!   - `docs/amok/sem-micro-holo/assets/grist_*.json`

use mapsynth::crystal::{self, CrystalKind, CrystalParams};
use mapsynth::field::Field;
use mapsynth::material::{Material, to_srgb};
use mapsynth::micro_stats::{self, to_mstat};
use mapsynth::micromesh;
use mapsynth::pcb::{self, PadFinish, PcbParams, SolderMask};
use mapsynth::weave_micro::{self, WeaveParams, WeavePattern};
use std::fs;
use std::path::Path;
use std::time::Instant;

fn smooth_sine_material(n: usize, size_m: f32) -> Material {
    let mut albedo = vec![[0.20f32, 0.22, 0.25]; n * n];
    let mut d = vec![0.0f32; n * n];
    let rough = Field { n, d: vec![0.35f32; n * n] };
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32 * std::f32::consts::TAU * 6.0;
            let v = y as f32 / n as f32 * std::f32::consts::TAU * 6.0;
            let h = 0.004 * (u.sin() * v.cos() + 0.5 * (u * 2.0 + 0.7).sin() * (v * 2.0).sin());
            d[y * n + x] = h;
            let c = 0.16 + 0.06 * (h / 0.006);
            albedo[y * n + x] = [c, c * 1.05, c * 1.12];
        }
    }
    Material { n, albedo, rough, height: Field { n, d }, size_m }
}

fn mat_from_pcb(n: usize, size_m: f32, params: &PcbParams) -> Material {
    let px = size_m / n as f32;
    let mut albedo = Vec::with_capacity(n * n);
    let mut h = Vec::with_capacity(n * n);
    let mut r = Vec::with_capacity(n * n);
    for y in 0..n {
        let py = (y as f32 + 0.5) * px;
        for x in 0..n {
            let s = pcb::look(params, (x as f32 + 0.5) * px, py, px);
            albedo.push(s.albedo);
            h.push(s.height);
            r.push(s.rough);
        }
    }
    Material { n, albedo, rough: Field { n, d: r }, height: Field { n, d: h }, size_m }
}

fn mat_from_weave(n: usize, size_m: f32, pat: WeavePattern, params: &WeaveParams) -> Material {
    let px = size_m / n as f32;
    let mut albedo = Vec::with_capacity(n * n);
    let mut h = Vec::with_capacity(n * n);
    let mut r = Vec::with_capacity(n * n);
    for y in 0..n {
        let py = (y as f32 + 0.5) * px;
        for x in 0..n {
            let s = weave_micro::look(pat, [(x as f32 + 0.5) * px, py], px, params);
            albedo.push(s.albedo);
            h.push(s.height);
            r.push(s.rough);
        }
    }
    Material { n, albedo, rough: Field { n, d: r }, height: Field { n, d: h }, size_m }
}

fn render_compare_strip(out_path: &Path, items: &[(&str, &Material)]) {
    let tile = 256usize;
    let pad = 8usize;
    let width = items.len() * tile + (items.len() + 1) * pad;
    let height = tile + pad * 2;
    let mut img = image::RgbImage::from_pixel(width as u32, height as u32, image::Rgb([14, 16, 22]));
    let sun = [0.55f32, -0.45, 0.70];
    let sl = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
    let ldir = [sun[0] / sl, sun[1] / sl, sun[2] / sl];
    for (idx, (_, mat)) in items.iter().enumerate() {
        let nor = mat.normals();
        let ox = pad + idx * (tile + pad);
        for y in 0..tile {
            for x in 0..tile {
                let si = y.min(mat.n - 1) * mat.n + x.min(mat.n - 1);
                let n = nor[si];
                let c = mat.albedo[si];
                let ndl = (n[0] * ldir[0] + n[1] * ldir[1] + n[2] * ldir[2]).max(0.0);
                let hx = ldir[0];
                let hy = ldir[1];
                let hz = ldir[2] + 1.0;
                let hl = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-6);
                let ndh = (n[0] * hx / hl + n[1] * hy / hl + n[2] * hz / hl).max(0.0);
                let rough = mat.rough.d[si].clamp(0.05, 1.0);
                let shine = (2.0 / (rough * rough) - 2.0).clamp(4.0, 256.0);
                let spec = ndh.powf(shine) * (1.0 - rough * 0.75) * 0.45;
                let shade = 0.22 + 0.95 * ndl;
                let rgb = [0, 1, 2].map(|k| {
                    let v = (c[k] * shade + spec).clamp(0.0, 1.0);
                    (to_srgb(v) * 255.0 + 0.5) as u8
                });
                img.put_pixel((ox + x) as u32, (pad + y) as u32, image::Rgb(rgb));
            }
        }
    }
    img.save(out_path).expect("save compare strip");
}

fn main() {
    let out_dir = Path::new("docs/amok/sem-micro-holo/assets");
    fs::create_dir_all(out_dir).expect("create assets dir");
    let n = 256usize;

    let mut samples: Vec<(&str, f32, Material, f64)> = Vec::new();

    let t0 = Instant::now();
    let sine = smooth_sine_material(n, 0.12);
    samples.push(("smooth_sine", 0.12, sine, t0.elapsed().as_secs_f64() * 1000.0));

    for kind in CrystalKind::ALL {
        let params = CrystalParams::preset(kind);
        let t = Instant::now();
        let mat = crystal::bake_tile(kind, n, 0.12, &params);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let label = match kind {
            CrystalKind::Obsidian => "crystal_obsidian",
            CrystalKind::Basalt => "crystal_basalt",
            CrystalKind::TealMineral => "crystal_teal_mineral",
            CrystalKind::Quartz => "crystal_quartz",
        };
        let desc = crystal::grist_descriptor(kind);
        fs::write(out_dir.join(format!("grist_{}.json", kind.name())), desc.to_json())
            .expect("write grist json");
        samples.push((label, 0.12, mat, ms));
    }

    let pcb_params = PcbParams {
        mask: SolderMask::EmeraldGreen,
        finish: PadFinish::EnigGold,
        defect_rate: 0.25,
        ..PcbParams::default()
    };
    let t = Instant::now();
    let pcb_mat = mat_from_pcb(n, 0.012, &pcb_params);
    samples.push(("pcb_emerald_enig", 0.012, pcb_mat, t.elapsed().as_secs_f64() * 1000.0));

    let weave_params = WeaveParams::default();
    let t = Instant::now();
    let weave_mat = mat_from_weave(n, 0.04, WeavePattern::BedouinDiamond, &weave_params);
    samples.push(("weave_bedouin_3ply", 0.04, weave_mat, t.elapsed().as_secs_f64() * 1000.0));

    // Compute MicroStats + .mstat files
    let mut stats_list = Vec::new();
    let mut stats_json = Vec::new();
    for (name, size_m, mat, bake_ms) in &samples {
        let st = micro_stats::analyze_material(mat, *size_m, *name);
        fs::write(out_dir.join(format!("{name}.mstat")), to_mstat(&st)).expect("write mstat");
        let dist_from_sine = if let Some(first) = stats_list.first() {
            micro_stats::distance(first, &st)
        } else {
            0.0
        };
        stats_json.push(format!(
            concat!(
                "    {{\n",
                "      \"name\": \"{}\",\n",
                "      \"size_m\": {:.4},\n",
                "      \"bake_ms_256\": {:.2},\n",
                "      \"slope_mean\": {:.5},\n",
                "      \"slope_std\": {:.5},\n",
                "      \"slope_skew\": {:.5},\n",
                "      \"slope_kurtosis\": {:.4},\n",
                "      \"rough_mean\": {:.4},\n",
                "      \"rough_std\": {:.4},\n",
                "      \"euler_mid\": {:.3},\n",
                "      \"perim_mid\": {:.3},\n",
                "      \"dist_from_sine\": {:.4}\n",
                "    }}"
            ),
            name, size_m, bake_ms, st.slope_mean, st.slope_std, st.slope_skew, st.slope_kurtosis,
            st.rough_mean, st.rough_std, st.minkowski[2].euler, st.minkowski[2].perimeter, dist_from_sine
        ));
        stats_list.push(st);
    }

    // Real Tessera RTIN micromesh bridge on Obsidian & TealMineral
    let dense_tris = 2 * n * n;
    let mut mesh_json = Vec::new();
    for (label, idx) in [("crystal_obsidian", 1usize), ("crystal_teal_mineral", 3usize)] {
        let (_, size_m, mat, _) = &samples[idx];
        let opts = micromesh::Options { tol: 0.00025, edge_band: 0.003, edge_leg: 2 };
        let t = Instant::now();
        let mm = micromesh::build(&mat.height, *size_m, None, None, opts);
        let rtin_ms = t.elapsed().as_secs_f64() * 1000.0;
        let max_v = mm.meshlets.iter().map(|m| m.verts).max().unwrap_or(0);
        let max_t = mm.meshlets.iter().map(|m| m.count).max().unwrap_or(0);
        let reduction = dense_tris as f32 / mm.tris.len().max(1) as f32;
        mesh_json.push(format!(
            concat!(
                "    {{\n",
                "      \"name\": \"{}\",\n",
                "      \"dense_tris\": {},\n",
                "      \"rtin_tris\": {},\n",
                "      \"rtin_verts\": {},\n",
                "      \"meshlets\": {},\n",
                "      \"max_meshlet_verts\": {},\n",
                "      \"max_meshlet_tris\": {},\n",
                "      \"reduction_ratio\": {:.2},\n",
                "      \"build_ms\": {:.2}\n",
                "    }}"
            ),
            label, dense_tris, mm.tris.len(), mm.pos.len(), mm.meshlets.len(), max_v, max_t, reduction, rtin_ms
        ));
    }

    // Side-by-side comparison strip
    let strip_items: Vec<(&str, &Material)> = vec![
        (samples[0].0, &samples[0].2),
        (samples[1].0, &samples[1].2),
        (samples[3].0, &samples[3].2),
        (samples[5].0, &samples[5].2),
        (samples[6].0, &samples[6].2),
    ];
    render_compare_strip(&out_dir.join("micro_compare_strip.png"), &strip_items);

    let json = format!(
        "{{\n  \"resolution\": {},\n  \"materials\": [\n{}\n  ],\n  \"tessera_rtin\": [\n{}\n  ]\n}}\n",
        n,
        stats_json.join(",\n"),
        mesh_json.join(",\n")
    );
    fs::write(out_dir.join("bridge_metrics.json"), &json).expect("write metrics json");
    println!("{json}");
}
