// SPDX-License-Identifier: MPL-2.0
//! Integration tests for closed-loop `.mstat 1` parameter fitting (`holo_fit`).

use mapsynth::crystal::{self, CrystalKind, CrystalParams};
use mapsynth::holo::MicroStats;
use mapsynth::holo_fit::{
    crystal_grain_bounds, fit_crystal, fit_crystal_kind, fit_pcb, fit_terrain, fit_terrain_kind,
    fit_weave, format_fit_report,
};
use mapsynth::terrain_micro::{self, TerrainMicroKind, TerrainMicroParams};
use mapsynth::micro_stats::{analyze_material, distance, from_mstat, to_mstat};
use mapsynth::pcb::{self, PcbParams};
use mapsynth::weave_micro::{self, WeaveParams, WeavePattern};

const FIT_SIZE: usize = 48;
const FIT_TILE_M: f32 = 0.16;

fn crystal_mstat(kind: CrystalKind, params: &CrystalParams, label: &str) -> MicroStats {
    let mat = crystal::bake_tile(kind, FIT_SIZE, FIT_TILE_M, params);
    let stats = analyze_material(&mat, FIT_TILE_M, label);
    let text = to_mstat(&stats);
    from_mstat(&text).expect("round-trip .mstat 1")
}

#[test]
fn crystal_obsidian_closed_loop_convergence_and_determinism() {
    let target_params = CrystalParams {
        grain_scale_m: 0.045,
        relief_m: 0.015,
        crack_density: 0.85,
        wet: 0.14,
        wear: 0.05,
        seed: 101,
    };
    let target = crystal_mstat(CrystalKind::Obsidian, &target_params, "obsidian_target");

    let start = CrystalParams {
        grain_scale_m: 0.012,
        relief_m: 0.004,
        crack_density: 0.10,
        wet: 0.70,
        wear: 0.65,
        seed: 101,
    };

    let run_a = fit_crystal(&target, CrystalKind::Obsidian, start, FIT_SIZE, FIT_TILE_M, 3)
        .expect("fit_crystal run A");
    let run_b = fit_crystal(&target, CrystalKind::Obsidian, start, FIT_SIZE, FIT_TILE_M, 3)
        .expect("fit_crystal run B");

    let report = format_fit_report(
        "obsidian",
        run_a.initial_dist,
        run_a.final_dist,
        run_a.evals,
        &format!(
            "grain={:.4}m relief={:.4}m crack={:.2} wet={:.2} wear={:.2}",
            run_a.params.grain_scale_m,
            run_a.params.relief_m,
            run_a.params.crack_density,
            run_a.params.wet,
            run_a.params.wear,
        ),
    );
    assert!(report.contains("obsidian"));
    assert!(run_a.final_dist <= run_a.initial_dist);
    assert!(
        run_a.final_dist < run_a.initial_dist * 0.55,
        "expected >45% distance reduction, got {report}"
    );

    // Exact bit-for-bit determinism across two independent runs.
    assert_eq!(run_a.params, run_b.params);
    assert_eq!(run_a.initial_dist.to_bits(), run_b.initial_dist.to_bits());
    assert_eq!(run_a.final_dist.to_bits(), run_b.final_dist.to_bits());
    assert_eq!(run_a.evals, run_b.evals);
    assert_eq!(run_a.achieved, run_b.achieved);
}

#[test]
fn crystal_obsidian_mismatched_seed_converges() {
    let target_params = CrystalParams {
        grain_scale_m: 0.028,
        relief_m: 0.015,
        crack_density: 0.85,
        wet: 0.14,
        wear: 0.05,
        seed: 101,
    };
    let target = crystal_mstat(CrystalKind::Obsidian, &target_params, "obsidian_target");

    let start = CrystalParams {
        grain_scale_m: 0.008,
        relief_m: 0.003,
        crack_density: 0.10,
        wet: 0.70,
        wear: 0.65,
        seed: 9999,
    };
    assert_ne!(target_params.seed, start.seed);

    let res = fit_crystal(&target, CrystalKind::Obsidian, start, FIT_SIZE, FIT_TILE_M, 3)
        .expect("fit_crystal mismatched seed");

    assert!(res.final_dist <= res.initial_dist);
    assert!(
        res.final_dist < res.initial_dist * 0.60,
        "expected >40% distance reduction with mismatched seed, got {} -> {} (evals={})",
        res.initial_dist,
        res.final_dist,
        res.evals,
    );
}

#[test]
fn crystal_kind_identifies_basalt_vs_obsidian() {
    // Perturbed non-preset parameters (and distinct seeds) so preset lookup cannot trivially match.
    let basalt_params = CrystalParams {
        grain_scale_m: 0.032,
        relief_m: 0.015,
        crack_density: 0.14,
        wet: 0.22,
        wear: 0.34,
        seed: 917,
    };
    let obsidian_params = CrystalParams {
        grain_scale_m: 0.034,
        relief_m: 0.015,
        crack_density: 0.72,
        wet: 0.08,
        wear: 0.02,
        seed: 809,
    };
    assert_ne!(basalt_params, CrystalParams::preset(CrystalKind::Basalt));
    assert_ne!(obsidian_params, CrystalParams::preset(CrystalKind::Obsidian));

    let basalt_target = crystal_mstat(CrystalKind::Basalt, &basalt_params, "basalt_target");
    let obsidian_target = crystal_mstat(CrystalKind::Obsidian, &obsidian_params, "obsidian_target");

    let (basalt_kind, basalt_fit) =
        fit_crystal_kind(&basalt_target, FIT_SIZE, FIT_TILE_M, 2).expect("fit basalt kind");
    let (obsidian_kind, obsidian_fit) =
        fit_crystal_kind(&obsidian_target, FIT_SIZE, FIT_TILE_M, 2).expect("fit obsidian kind");

    assert_eq!(basalt_kind, CrystalKind::Basalt);
    assert_eq!(obsidian_kind, CrystalKind::Obsidian);
    assert!(
        basalt_fit.final_dist < basalt_fit.initial_dist,
        "expected basalt refinement to improve: {} -> {}",
        basalt_fit.initial_dist,
        basalt_fit.final_dist
    );
    assert!(
        obsidian_fit.final_dist < obsidian_fit.initial_dist,
        "expected obsidian refinement to improve: {} -> {}",
        obsidian_fit.initial_dist,
        obsidian_fit.final_dist
    );
}

#[test]
fn weave_convergence_is_monotone_and_improves() {
    let tile_m = 0.04;
    let target_params = WeaveParams {
        yarn_pitch_m: 0.008,
        ply_count: 3,
        twist_turns_per_m: 280.0,
        wear: 0.15,
        wet: 0.0,
        fuzz: 0.70,
        seed: 7,
    };
    let target_mat = weave_micro::bake(WeavePattern::BedouinDiamond, FIT_SIZE, tile_m, &target_params);
    let target = analyze_material(&target_mat, tile_m, "weave_target");

    let start = WeaveParams {
        yarn_pitch_m: 0.002,
        ply_count: 3,
        twist_turns_per_m: 90.0,
        wear: 0.75,
        wet: 0.0,
        fuzz: 0.10,
        seed: 7,
    };

    let res = fit_weave(&target, WeavePattern::BedouinDiamond, start, FIT_SIZE, tile_m, 3)
        .expect("fit_weave");
    assert!(res.final_dist <= res.initial_dist);
    assert!(
        res.final_dist < res.initial_dist,
        "expected weave distance to improve: {} -> {}",
        res.initial_dist,
        res.final_dist
    );
    assert!(res.evals > 1);
}

#[test]
fn pcb_convergence_and_dynamic_pitch_trace_bounds() {
    let tile_m = 0.024;
    let target_params = PcbParams {
        pitch_m: 0.0060,
        trace_width_m: 0.0015,
        defect_rate: 0.60,
        wear: 0.55,
        wet: 0.0,
        seed: 42,
        ..Default::default()
    };
    let target_mat = pcb::bake(&target_params, tile_m, FIT_SIZE);
    let target = analyze_material(&target_mat, tile_m, "pcb_target");

    // Start with a small pitch whose 0.30 ceiling (0.0003 m) is far below the target trace width (0.0015 m).
    let start = PcbParams {
        pitch_m: 0.0010,
        trace_width_m: 0.00018,
        defect_rate: 0.05,
        wear: 0.05,
        wet: 0.0,
        seed: 42,
        ..Default::default()
    };
    let frozen_start_max = start.pitch_m * 0.30;

    let res = fit_pcb(&target, start, FIT_SIZE, tile_m, 3).expect("fit_pcb grow");
    let dynamic_max = (res.params.pitch_m * 0.30).max(0.00005);

    assert!(res.final_dist <= res.initial_dist);
    assert!(
        res.final_dist < res.initial_dist,
        "expected PCB distance to improve: {} -> {}",
        res.initial_dist,
        res.final_dist
    );
    assert!(res.evals > 1);
    assert!(
        res.params.trace_width_m >= 0.00005 && res.params.trace_width_m <= dynamic_max,
        "trace_width_m {} out of dynamic range [0.00005, {}] for pitch_m {}",
        res.params.trace_width_m,
        dynamic_max,
        res.params.pitch_m
    );
    assert!(
        res.params.trace_width_m > frozen_start_max,
        "expected trace_width_m ({}) to grow past frozen start.pitch_m * 0.30 ({}) when pitch grew to {}",
        res.params.trace_width_m,
        frozen_start_max,
        res.params.pitch_m
    );

    // Also verify shrinking pitch with a wide starting trace keeps trace_width_m <= candidate.pitch_m * 0.30.
    let small_target_params = PcbParams {
        pitch_m: 0.0016,
        trace_width_m: 0.00024,
        defect_rate: 0.10,
        wear: 0.10,
        wet: 0.0,
        seed: 42,
        ..Default::default()
    };
    let small_target_mat = pcb::bake(&small_target_params, tile_m, FIT_SIZE);
    let small_target = analyze_material(&small_target_mat, tile_m, "pcb_small_target");
    let wide_start = PcbParams {
        pitch_m: 0.0090,
        trace_width_m: 0.0026,
        defect_rate: 0.65,
        wear: 0.65,
        wet: 0.0,
        seed: 42,
        ..Default::default()
    };

    let shrink = fit_pcb(&small_target, wide_start, FIT_SIZE, tile_m, 3).expect("fit_pcb shrink");
    let shrink_max = (shrink.params.pitch_m * 0.30).max(0.00005);
    assert!(shrink.final_dist < shrink.initial_dist);
    assert!(
        shrink.params.trace_width_m >= 0.00005 && shrink.params.trace_width_m <= shrink_max,
        "shrunk trace_width_m {} out of dynamic range [0.00005, {}] for pitch_m {}",
        shrink.params.trace_width_m,
        shrink_max,
        shrink.params.pitch_m
    );
}

#[test]
fn invalid_nan_target_returns_error() {
    let mut bad = MicroStats::default();
    bad.slope_kurtosis = f32::NAN;

    assert!(fit_crystal(&bad, CrystalKind::Obsidian, CrystalParams::default(), FIT_SIZE, FIT_TILE_M, 2).is_err());
    assert!(fit_crystal_kind(&bad, FIT_SIZE, FIT_TILE_M, 2).is_err());
    assert!(fit_weave(&bad, WeavePattern::BedouinDiamond, WeaveParams::default(), FIT_SIZE, 0.04, 2).is_err());
    assert!(fit_pcb(&bad, PcbParams::default(), FIT_SIZE, 0.024, 2).is_err());

    let mut bad_hist = MicroStats::default();
    bad_hist.azimuth_hist[3] = f32::INFINITY;
    assert!(fit_crystal(&bad_hist, CrystalKind::Basalt, CrystalParams::default(), FIT_SIZE, FIT_TILE_M, 2).is_err());

    let good = MicroStats::default();
    assert!(fit_crystal(&good, CrystalKind::Obsidian, CrystalParams::default(), 1, FIT_TILE_M, 1).is_err());
    assert!(fit_crystal(&good, CrystalKind::Obsidian, CrystalParams::default(), FIT_SIZE, 0.0, 1).is_err());
}

#[test]
fn crystal_grain_bounds_scale_with_tile_m() {
    assert_eq!(crystal_grain_bounds(0.16), (0.004, 0.12));
    assert_eq!(crystal_grain_bounds(0.25), (0.004, 0.12));

    let (min_dr, max_dr) = crystal_grain_bounds(2.421198);
    assert!((min_dr - 2.421198 * 0.008).abs() < 1e-5);
    assert!((max_dr - 2.421198 * 0.45).abs() < 1e-5);

    let (min_gg, max_gg) = crystal_grain_bounds(3.0);
    assert!((min_gg - 0.024).abs() < 1e-5);
    assert!((max_gg - 1.35).abs() < 1e-5);

    // Ceiling clamps cleanly at 2.0 m on huge tiles.
    let (min_huge, max_huge) = crystal_grain_bounds(10.0);
    assert!((min_huge - 0.08).abs() < 1e-5);
    assert_eq!(max_huge, 2.0);
}

#[test]
fn real_polyhaven_scans_improve_without_grain_ceiling_collapse() {
    // Baseline W2-C legacy distances at exact real tile_m (size=64, passes=3).
    let cases = [
        ("dark_rock", 5.5247_f32),
        ("gravel_ground_01", 3.5878_f32),
        ("clean_pebbles", 1.7343_f32),
        ("sand_01", 3.1719_f32),
    ];

    let dir = format!(
        "{}/docs/maxvalue/holo-beyond-nanite/real_fits",
        env!("CARGO_MANIFEST_DIR")
    );

    for (stem, w2c_dist) in cases {
        let path = format!("{dir}/{stem}.mstat");
        let text = std::fs::read_to_string(&path).expect("read real .mstat");
        let target = from_mstat(&text).expect("parse real .mstat");
        let tile_m = target.size_m;

        let (kind, fit) = fit_crystal_kind(&target, 64, tile_m, 3).expect("fit real scan");
        let legacy_after = distance(&target, &fit.achieved);
        let (_, max_grain) = crystal_grain_bounds(tile_m);
        println!(
            "REAL_FIT {stem}: tile_m={tile_m:.3}m kind={} grain={:.4}m (max={max_grain:.3}m) relief={:.4}m kurt={:.2}->{:.2} | legacy {w2c_dist:.4}->{legacy_after:.4} | res_inv {:.4}->{:.4} | evals={}",
            kind.name(),
            fit.params.grain_scale_m,
            fit.params.relief_m,
            target.slope_kurtosis,
            fit.achieved.slope_kurtosis,
            fit.initial_dist,
            fit.final_dist,
            fit.evals,
        );

        assert!(fit.final_dist <= fit.initial_dist);
        assert!(
            fit.final_dist < w2c_dist,
            "{stem}: expected resolution-invariant dist ({:.4}) < W2-C ({w2c_dist:.4})",
            fit.final_dist
        );
    }
}

#[test]
fn terrain_micro_fit_converges_and_identifies_kind() {
    let target_params = TerrainMicroParams {
        scale_m: 0.42,
        relief_m: 0.085,
        crack_density: 0.72,
        wet: 0.15,
        wear: 0.25,
        seed: 99,
        ..TerrainMicroParams::preset(TerrainMicroKind::FissuredBasalt)
    };
    let target_mat = terrain_micro::bake(TerrainMicroKind::FissuredBasalt, 48, 1.5, &target_params);
    let target = analyze_material(&target_mat, 1.5, "fissured_basalt_target");

    let mismatched = TerrainMicroParams {
        scale_m: 0.12,
        relief_m: 0.015,
        crack_density: 0.15,
        wet: 0.80,
        wear: 0.85,
        seed: 17,
        ..TerrainMicroParams::preset(TerrainMicroKind::FissuredBasalt)
    };
    let res = fit_terrain(&target, TerrainMicroKind::FissuredBasalt, mismatched, 48, 1.5, 2)
        .expect("fit_terrain should succeed");
    assert!(
        res.final_dist < res.initial_dist * 0.75,
        "expected >=25% improvement, got {} -> {}",
        res.initial_dist,
        res.final_dist
    );

    let (kind, auto_res) = fit_terrain_kind(&target, 48, 1.5, 1).expect("fit_terrain_kind ok");
    assert!(auto_res.final_dist <= auto_res.initial_dist);
    eprintln!("fit_terrain_kind picked {} ({:.4})", kind.name(), auto_res.final_dist);
}
