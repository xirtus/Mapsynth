// SPDX-License-Identifier: MPL-2.0
//! Tests for the resolution-invariant procedural PCB material and WGSL twin.

use mapsynth::pcb::{
    LAYER_COPPER_UNDER_MASK, LAYER_DEFECT, LAYER_EXPOSED_PAD, LAYER_FR4, LAYER_SILKSCREEN,
    LAYER_VIA_BARREL, LAYER_VIA_DRILL_HOLE, PCB_WGSL, PadFinish, PcbParams, SolderMask, bake, look,
};

#[test]
fn determinism_and_seed_uniqueness() {
    let p_a = PcbParams::emerald_enig(42);
    let p_a2 = PcbParams::emerald_enig(42);
    let p_b = PcbParams::emerald_enig(99);

    let mut diff_seed = 0usize;
    for j in 0..16 {
        for i in 0..16 {
            let x = (i as f32 - 8.0) * 0.0023;
            let y = (j as f32 - 8.0) * 0.0023;
            let sa = look(&p_a, x, y, 0.00004);
            let sa2 = look(&p_a2, x, y, 0.00004);
            assert_eq!(sa, sa2, "same seed and coord must be bit-identical");

            let sb = look(&p_b, x, y, 0.00004);
            if sa.layer_id != sb.layer_id || (sa.height - sb.height).abs() > 1e-7 {
                diff_seed += 1;
            }
        }
    }
    assert!(diff_seed > 20, "different seeds must change layout/height, got {diff_seed}");
}

#[test]
fn layer_coverage_over_4cm_patch() {
    let p = PcbParams {
        defect_rate: 0.0,
        wear: 0.0,
        ..PcbParams::emerald_enig(42)
    };
    let mut counts = [0usize; 7];
    let size = 0.041_f32; // slightly > 2x2 macro blocks (4.064 cm)
    let n = 180;
    let px = size / n as f32;
    for j in 0..n {
        let y = (j as f32 / n as f32) * size;
        for i in 0..n {
            let x = (i as f32 / n as f32) * size;
            let s = look(&p, x, y, px * 0.25);
            counts[s.layer_id as usize] += 1;
        }
    }
    assert!(counts[LAYER_FR4 as usize] > 0, "FR-4 missing: {counts:?}");
    assert!(counts[LAYER_COPPER_UNDER_MASK as usize] > 0, "copper_under_mask missing: {counts:?}");
    assert!(counts[LAYER_EXPOSED_PAD as usize] > 0, "exposed_pad missing: {counts:?}");
    assert!(counts[LAYER_VIA_BARREL as usize] > 0, "via_barrel missing: {counts:?}");
    assert!(counts[LAYER_VIA_DRILL_HOLE as usize] > 0, "via_drill_hole missing: {counts:?}");
    assert!(counts[LAYER_SILKSCREEN as usize] > 0, "silkscreen missing: {counts:?}");
}

#[test]
fn physical_metalness_roughness_and_cavity_sanity() {
    let p = PcbParams {
        defect_rate: 0.0,
        wear: 0.0,
        wet: 0.0,
        mask: SolderMask::EmeraldGreen,
        finish: PadFinish::EnigGold,
        seed: 7,
        ..Default::default()
    };
    let size = 0.041_f32;
    let n = 140;
    let px = 0.00004_f32;
    let mut pad_seen = 0usize;
    let mut fr4_seen = 0usize;
    let mut mask_cu_seen = 0usize;
    let mut hole_seen = 0usize;

    for j in 0..n {
        let y = (j as f32 / n as f32) * size;
        for i in 0..n {
            let x = (i as f32 / n as f32) * size;
            let s = look(&p, x, y, px);
            assert!(s.albedo.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!(s.normal.iter().all(|c| c.is_finite()));
            let nl = (s.normal[0] * s.normal[0] + s.normal[1] * s.normal[1] + s.normal[2] * s.normal[2]).sqrt();
            assert!((nl - 1.0).abs() < 1e-3, "non-unit normal len={nl}");
            assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough));
            assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal));
            assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open));

            match s.layer_id {
                LAYER_EXPOSED_PAD => {
                    assert!(s.metal >= 0.85, "exposed pad metal too low: {}", s.metal);
                    pad_seen += 1;
                }
                LAYER_FR4 => {
                    assert!(s.metal <= 0.05, "FR-4 must be dielectric: {}", s.metal);
                    fr4_seen += 1;
                }
                LAYER_COPPER_UNDER_MASK => {
                    assert!(s.metal <= 0.05, "solder-masked copper must be dielectric: {}", s.metal);
                    mask_cu_seen += 1;
                }
                LAYER_VIA_DRILL_HOLE => {
                    assert!(s.open <= 0.20, "via drill hole should have low openness: {}", s.open);
                    hole_seen += 1;
                }
                _ => {}
            }
        }
    }
    assert!(pad_seen > 0 && fr4_seen > 0 && mask_cu_seen > 0 && hole_seen > 0);
}

#[test]
fn defect_rate_activates_defects() {
    let clean = PcbParams {
        defect_rate: 0.0,
        wear: 0.0,
        ..PcbParams::royal_blue_hasl(19)
    };
    let flawed = PcbParams {
        defect_rate: 0.8,
        wear: 0.0,
        ..PcbParams::royal_blue_hasl(19)
    };

    let size = 0.041_f32;
    let n = 160;
    let px = 0.00004_f32;
    let mut clean_defects = 0usize;
    let mut flawed_defects = 0usize;

    for j in 0..n {
        let y = (j as f32 / n as f32) * size;
        for i in 0..n {
            let x = (i as f32 / n as f32) * size;
            if look(&clean, x, y, px).layer_id == LAYER_DEFECT {
                clean_defects += 1;
            }
            if look(&flawed, x, y, px).layer_id == LAYER_DEFECT {
                flawed_defects += 1;
            }
        }
    }
    assert_eq!(clean_defects, 0, "clean board should emit zero defect pixels");
    assert!(flawed_defects > 25, "defect_rate=0.8 should produce clear defects, got {flawed_defects}");
}

#[test]
fn multi_zoom_px_band_limiting_raises_roughness_cleanly() {
    let p = PcbParams {
        defect_rate: 0.0,
        wear: 0.0,
        mask: SolderMask::EmeraldGreen,
        ..Default::default()
    };
    let mean_fr4_rough = |px: f32| -> f32 {
        let mut sum = 0.0_f32;
        let mut cnt = 0usize;
        for j in 0..64 {
            let y = j as f32 * 0.00051;
            for i in 0..64 {
                let x = i as f32 * 0.00051;
                let s = look(&p, x, y, px);
                assert!(s.rough.is_finite() && s.height.is_finite());
                assert!(s.albedo.iter().all(|c| c.is_finite()));
                assert!(s.normal.iter().all(|c| c.is_finite()));
                if s.layer_id == LAYER_FR4 {
                    sum += s.rough;
                    cnt += 1;
                }
            }
        }
        assert!(cnt > 0);
        sum / cnt as f32
    };

    let near = mean_fr4_rough(0.00001);
    let far = mean_fr4_rough(0.002);
    assert!(far > near + 0.04, "far px must smooth weave variance into roughness: near={near}, far={far}");
}

#[test]
fn wgsl_twin_has_pcb_look_and_balanced_delimiters() {
    let wgsl = PCB_WGSL;
    assert_eq!(wgsl, include_str!("../src/shaders/pcb.wgsl"));
    assert!(wgsl.contains("fn pcb_look("), "missing fn pcb_look(");
    assert!(!wgsl.contains("@group(") && !wgsl.contains("@binding("), "pcb.wgsl must be zero-binding");

    let mut brace = 0i32;
    let mut paren = 0i32;
    for ch in wgsl.chars() {
        match ch {
            '{' => brace += 1,
            '}' => {
                brace -= 1;
                assert!(brace >= 0, "unmatched closing brace in pcb.wgsl");
            }
            '(' => paren += 1,
            ')' => {
                paren -= 1;
                assert!(paren >= 0, "unmatched closing paren in pcb.wgsl");
            }
            _ => {}
        }
    }
    assert_eq!(brace, 0, "unbalanced braces in pcb.wgsl: {brace}");
    assert_eq!(paren, 0, "unbalanced parens in pcb.wgsl: {paren}");
}

fn assert_sample_finite(s: mapsynth::holo::HoloSample, ctx: &str) {
    assert!(s.albedo.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "{ctx}: bad albedo {:?}", s.albedo);
    assert!(s.normal.iter().all(|c| c.is_finite()), "{ctx}: bad normal {:?}", s.normal);
    let nl = (s.normal[0] * s.normal[0] + s.normal[1] * s.normal[1] + s.normal[2] * s.normal[2]).sqrt();
    assert!((nl - 1.0).abs() < 1e-3, "{ctx}: non-unit normal len={nl}");
    assert!(s.rough.is_finite() && (0.0..=1.0).contains(&s.rough), "{ctx}: bad rough {}", s.rough);
    assert!(s.metal.is_finite() && (0.0..=1.0).contains(&s.metal), "{ctx}: bad metal {}", s.metal);
    assert!(s.height.is_finite(), "{ctx}: bad height {}", s.height);
    assert!(s.edge_sdf.is_finite(), "{ctx}: bad edge_sdf {}", s.edge_sdf);
    assert!(s.open.is_finite() && (0.0..=1.0).contains(&s.open), "{ctx}: bad open {}", s.open);
    assert!(s.glint.is_finite() && (0.0..=1.0).contains(&s.glint), "{ctx}: bad glint {}", s.glint);
}

#[test]
fn extreme_coords_and_non_finite_params_never_panic_or_emit_nan() {
    let base = PcbParams {
        defect_rate: 0.5,
        wear: 0.3,
        wet: 0.2,
        ..PcbParams::emerald_enig(42)
    };
    let coords = [
        (1.0e9_f32, 1.0e9_f32, 1.0e-4_f32, "xy=1e9"),
        (-1.0e9_f32, 1.0e9_f32, 1.0e-5_f32, "xy=-1e9,+1e9"),
        (f32::INFINITY, 0.0, 1.0e-4, "x=inf"),
        (0.0, f32::NEG_INFINITY, 1.0e-4, "y=-inf"),
        (f32::INFINITY, f32::INFINITY, f32::INFINITY, "xyz=inf"),
        (f32::NAN, 0.001, 1.0e-4, "x=nan"),
        (0.001, f32::NAN, 1.0e-4, "y=nan"),
        (0.001, 0.002, f32::INFINITY, "px=inf"),
        (0.001, 0.002, f32::NEG_INFINITY, "px=-inf"),
        (0.001, 0.002, f32::NAN, "px=nan"),
        (0.001, 0.002, 0.0, "px=0"),
        (f32::MAX, -f32::MAX, f32::MAX, "f32_max"),
    ];
    for (x, y, px, label) in coords {
        assert_sample_finite(look(&base, x, y, px), label);
    }

    let bad_params = PcbParams {
        pitch_m: f32::NAN,
        trace_width_m: f32::INFINITY,
        defect_rate: f32::NAN,
        wear: f32::INFINITY,
        wet: f32::NEG_INFINITY,
        ..base
    };
    assert_sample_finite(look(&bad_params, 0.002, -0.003, f32::INFINITY), "bad_params+inf_px");
    assert_sample_finite(look(&bad_params, 1.0e9, -1.0e9, 1.0e-4), "bad_params+1e9");
    let bad_params2 = PcbParams {
        pitch_m: f32::INFINITY,
        trace_width_m: -5.0,
        defect_rate: f32::INFINITY,
        wear: f32::NAN,
        wet: 42.0,
        ..base
    };
    assert_sample_finite(look(&bad_params2, 0.0, 0.0, 1.0e-4), "bad_params2");
}

#[test]
fn qfp_silkscreen_courtyard_stays_inside_pad_ring_and_fanout_vias_present() {
    let p = PcbParams {
        defect_rate: 0.0,
        wear: 0.0,
        ..PcbParams::emerald_enig(42)
    };
    let pitch = p.pitch_m;
    let block_m = pitch * 8.0;
    // Locate QFP block via direct scan for the known seed=42 layout.
    let mut found_top_via = 0usize;
    let mut found_bot_via = 0usize;
    let mut silk_between_pads = 0usize;
    for my in 0..2 {
        for mx in 0..2 {
            let cx = (mx as f32 + 0.5) * block_m;
            let cy = (my as f32 + 0.5) * block_m;
            // Check if this block is QFP by checking for the central silkscreen courtyard at +/-1.46*pitch
            // and perimeter pads at (+/-2.02*pitch, 0).
            let has_pad_l = look(&p, cx - pitch * 2.02, cy, 1.0e-5).layer_id == LAYER_EXPOSED_PAD;
            let has_pad_r = look(&p, cx + pitch * 2.02, cy, 1.0e-5).layer_id == LAYER_EXPOSED_PAD;
            let has_pad_t = look(&p, cx, cy - pitch * 2.02, 1.0e-5).layer_id == LAYER_EXPOSED_PAD;
            let has_pad_b = look(&p, cx, cy + pitch * 2.02, 1.0e-5).layer_id == LAYER_EXPOSED_PAD;
            if !(has_pad_l && has_pad_r && has_pad_t && has_pad_b) {
                continue;
            }
            // Top & bottom fanout vias for i = -3..=3 (fan_out = 2.68 or 3.02, fan_lat = i*0.42*1.24).
            for i in -3_i32..=3 {
                let fan_out = pitch * 2.68 + ((i.abs() & 1) as f32) * pitch * 0.34;
                let fan_lat = (i as f32) * pitch * 0.42 * 1.24;
                if look(&p, cx + fan_lat, cy - fan_out, 1.0e-5).layer_id == LAYER_VIA_DRILL_HOLE {
                    found_top_via += 1;
                }
                if look(&p, cx + fan_lat, cy + fan_out, 1.0e-5).layer_id == LAYER_VIA_DRILL_HOLE {
                    found_bot_via += 1;
                }
            }
            // Ensure zero silkscreen pixels between adjacent left SMD pads (s in [0.21*pitch] gap).
            for i in -3_i32..3 {
                let mid_s = ((i as f32) + 0.5) * pitch * 0.42;
                for k in 0..16 {
                    let rx = -pitch * (1.58 + (k as f32 / 15.0) * 0.88);
                    if look(&p, cx + rx, cy + mid_s, 1.0e-5).layer_id == LAYER_SILKSCREEN {
                        silk_between_pads += 1;
                    }
                }
            }
        }
    }
    assert_eq!(found_top_via, 7, "all 7 top QFP fanout traces must end in escape vias");
    assert_eq!(found_bot_via, 7, "all 7 bottom QFP fanout traces must end in escape vias");
    assert_eq!(silk_between_pads, 0, "no silkscreen dashes may appear between SMD pads");
}

#[test]
fn parallel_bake_matches_look_exactly() {
    let p = PcbParams::emerald_enig(42);
    let size_m = 0.02_f32;
    let n = 32usize;
    let px = size_m / n as f32;
    let mat = bake(&p, size_m, n);
    assert_eq!(mat.n, n);
    assert_eq!(mat.albedo.len(), n * n);
    for j in 0..n {
        let y = ((j as f32 + 0.5) / n as f32 - 0.5) * size_m;
        for i in 0..n {
            let x = ((i as f32 + 0.5) / n as f32 - 0.5) * size_m;
            let s = look(&p, x, y, px);
            let idx = j * n + i;
            assert_eq!(mat.albedo[idx], s.albedo, "albedo mismatch at ({i},{j})");
            assert_eq!(mat.height.d[idx], s.height, "height mismatch at ({i},{j})");
            assert_eq!(mat.rough.d[idx], s.rough, "rough mismatch at ({i},{j})");
        }
    }
}
