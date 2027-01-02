// SPDX-License-Identifier: MPL-2.0
//! Permanent CPU contract tests for `grist_bridge` and `naga` CI validation wall
//! closing Gap G11 across every holographic WGSL shader.

use mapsynth::crystal::CrystalKind;
use mapsynth::grist_bridge::{
    expand_clump_cpu, memory_comparison_bytes, oct_pack_normal, oct_unpack_normal, pack_rgba8,
    pack_shape, unpack_rgba8, unpack_shape, GristCrystalBuffer, GristGrainPacked,
    GRIST_CRYSTAL_DRAW_WGSL, GRIST_CRYSTAL_PACK_WGSL, GRIST_STRIDE,
};

#[test]
fn grist_grain_packed_layout_and_bytes_round_trip() {
    assert_eq!(GRIST_STRIDE, 32);
    assert_eq!(std::mem::size_of::<GristGrainPacked>(), 32);
    assert_eq!(std::mem::align_of::<GristGrainPacked>(), 4);

    let g = GristGrainPacked {
        at_radius: [1.25, -2.5, 3.75, 0.014],
        packed: [
            oct_pack_normal([0.3, -0.7, 0.648]),
            pack_rgba8([0.12, 0.48, 0.89], 0.37),
            0xdead_beef,
            pack_shape(6, 0.91, 0.84, 0.19),
        ],
    };
    let bytes = g.to_bytes();
    assert_eq!(bytes.len(), 32);
    assert_eq!(GristGrainPacked::from_bytes(bytes), g);

    assert!(GRIST_CRYSTAL_DRAW_WGSL.starts_with(mapsynth::optics::OPTICS_WGSL));
    assert!(GRIST_CRYSTAL_DRAW_WGSL.contains("fn vs_main"));
    assert!(GRIST_CRYSTAL_DRAW_WGSL.contains("fn fs_main"));
    assert!(GRIST_CRYSTAL_DRAW_WGSL.contains("@location(0) at_radius: vec4f"));
    assert!(GRIST_CRYSTAL_DRAW_WGSL.contains("@location(1) packed: vec4u"));
    assert!(
        !GRIST_CRYSTAL_DRAW_WGSL.contains("pow("),
        "composed GRIST_CRYSTAL_DRAW_WGSL must use explicit multiplications, not pow("
    );
    assert!(
        GRIST_CRYSTAL_DRAW_WGSL.contains("lambda_v")
            && GRIST_CRYSTAL_DRAW_WGSL.contains("lambda_l"),
        "composed GRIST_CRYSTAL_DRAW_WGSL must use OPTICS_WGSL Heitz height-correlated Smith G2 visibility"
    );

    let raw_grist = include_str!("../src/shaders/grist_crystal_draw.wgsl");
    assert!(
        raw_grist.contains("opt_ggx_specular(") && raw_grist.contains("opt_fresnel_schlick("),
        "grist_crystal_draw.wgsl must call opt_ggx_specular and opt_fresnel_schlick directly"
    );
    for forbidden in [
        "fn gcd_fresnel",
        "fn gcd_ggx",
        "fn fresnel_schlick",
        "fn ggx_specular",
        "fn opt_fresnel_schlick",
        "fn opt_ggx_specular",
        "lambda_v",
        "lambda_l",
        "pow(",
    ] {
        assert!(
            !raw_grist.contains(forbidden),
            "grist_crystal_draw.wgsl must not duplicate optics math ({forbidden})"
        );
    }
    assert!(
        !GRIST_CRYSTAL_DRAW_WGSL.contains("fn gcd_fresnel")
            && !GRIST_CRYSTAL_DRAW_WGSL.contains("fn gcd_ggx"),
        "composed GRIST_CRYSTAL_DRAW_WGSL must not contain duplicate gcd_fresnel/gcd_ggx definitions"
    );

    assert!(GRIST_CRYSTAL_PACK_WGSL.contains("@compute"));
    assert!(GRIST_CRYSTAL_PACK_WGSL.contains("fn main"));

    let buf = GristCrystalBuffer(vec![g]);
    assert_eq!(buf.byte_len(), 32);
    assert!(buf.validate().is_ok());

    let mut bad = g;
    bad.packed[3] = pack_shape(12, 0.5, 0.5, 0.5);
    assert!(GristCrystalBuffer(vec![bad]).validate().is_err());

    assert_eq!(mapsynth::optics::OPT_MAX_FINITE, 3.4028234e38_f32);
    assert!(mapsynth::optics::OPTICS_WGSL.contains("const OPT_MAX_FINITE: f32 = 3.4028234e38;"));
    assert!(!mapsynth::optics::OPTICS_WGSL.contains("let active ="));
}

#[test]
fn octahedral_normal_round_trip_below_1e_3() {
    let mut dirs = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.577_350_26, 0.577_350_26, 0.577_350_26],
        [-0.577_350_26, -0.577_350_26, -0.577_350_26],
        [0.0, 0.0, -0.001],
    ];
    let golden = 2.399_963_2_f32;
    let total = 10_000usize;
    for i in 0..total {
        let z = 1.0 - 2.0 * (i as f32 + 0.5) / total as f32;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let a = golden * i as f32;
        dirs.push([a.cos() * r, a.sin() * r, z]);
    }

    let mut max_err = 0.0f32;
    for raw in dirs {
        let l = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
        let n = [raw[0] / l, raw[1] / l, raw[2] / l];
        let packed = oct_pack_normal(n);
        let decoded = oct_unpack_normal(packed);
        let dx = n[0] - decoded[0];
        let dy = n[1] - decoded[1];
        let dz = n[2] - decoded[2];
        let err = (dx * dx + dy * dy + dz * dz).sqrt();
        if err > max_err {
            max_err = err;
        }
        assert!(
            err < 1e-3,
            "octahedral round-trip err {err} >= 1e-3 for {n:?} -> {decoded:?}"
        );
    }
    assert!(max_err < 1e-3, "max_err = {max_err}");

    // Degenerate zero / NaN input safely falls back to unit +Z.
    let fallback = oct_unpack_normal(oct_pack_normal([0.0, 0.0, 0.0]));
    assert!((fallback[2] - 1.0).abs() < 1e-4);
    let nan_fb = oct_unpack_normal(oct_pack_normal([f32::NAN, 0.0, 0.0]));
    assert!(nan_fb.iter().all(|c| c.is_finite()));
}

#[test]
fn rgba8_and_shape_pack_round_trip() {
    let p = pack_rgba8([0.0, 0.5, 1.0], 0.25);
    let (rgb, wet) = unpack_rgba8(p);
    assert!((rgb[0] - 0.0).abs() < 1.0 / 255.0 + 1e-6);
    assert!((rgb[1] - 0.5).abs() < 1.0 / 255.0 + 1e-6);
    assert!((rgb[2] - 1.0).abs() < 1.0 / 255.0 + 1e-6);
    assert!((wet - 0.25).abs() < 1.0 / 255.0 + 1e-6);

    // Out-of-range and NaN values clamp cleanly.
    let (c_rgb, c_wet) = unpack_rgba8(pack_rgba8([-2.0, 5.0, f32::NAN], 9.0));
    assert_eq!(c_rgb, [0.0, 1.0, 0.0]);
    assert_eq!(c_wet, 1.0);

    let s = pack_shape(6, 0.86, 0.92, 0.20);
    let (planes, ang, glint, rough) = unpack_shape(s);
    assert_eq!(planes, 6);
    assert!((ang - 0.86).abs() < 1.0 / 255.0 + 1e-6);
    assert!((glint - 0.92).abs() < 1.0 / 255.0 + 1e-6);
    assert!((rough - 0.20).abs() < 1.0 / 255.0 + 1e-6);
}

#[test]
fn expand_clump_cpu_is_deterministic_wet_aware_and_valid() {
    for &kind in &CrystalKind::ALL {
        let desc = kind.grist_descriptor();
        assert!(expand_clump_cpu([0.0; 3], 0.05, 0.0, 7, &desc, 0).is_empty());

        let dry = expand_clump_cpu([1.0, 2.0, 3.0], 0.08, 0.0, 42, &desc, 128);
        let dry2 = expand_clump_cpu([1.0, 2.0, 3.0], 0.08, 0.0, 42, &desc, 128);
        assert_eq!(dry, dry2, "expand_clump_cpu must be deterministic for {}", kind.name());

        let other_seed = expand_clump_cpu([1.0, 2.0, 3.0], 0.08, 0.0, 43, &desc, 128);
        assert_ne!(dry, other_seed, "different seed must vary grains for {}", kind.name());

        let wet = expand_clump_cpu([1.0, 2.0, 3.0], 0.08, 1.0, 42, &desc, 128);
        let lum = |g: &GristGrainPacked| {
            let (c, _) = g.color_wet();
            c[0] + c[1] + c[2]
        };
        let dry_lum: f32 = dry.iter().map(lum).sum();
        let wet_lum: f32 = wet.iter().map(lum).sum();
        assert!(
            wet_lum < dry_lum,
            "wet grains must darken albedo for {} (wet={wet_lum}, dry={dry_lum})",
            kind.name()
        );

        for g in &dry {
            let pos = g.position();
            assert!(pos.iter().all(|c| c.is_finite()));
            assert!(g.radius_m().is_finite() && g.radius_m() > 0.0);
            let n = g.normal();
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((nl - 1.0).abs() < 1e-3, "non-unit normal {nl}");
            let (planes, ang, glint, rough) = g.shape();
            assert_eq!(planes, desc.cleavage_planes);
            assert!((0.0..=1.0).contains(&ang));
            assert!((0.0..=1.0).contains(&glint));
            assert!((0.0..=1.0).contains(&rough));
        }
    }
}

#[test]
fn expand_clump_100k_grains_and_memory_savings() {
    let desc = CrystalKind::Quartz.grist_descriptor();
    let t0 = std::time::Instant::now();
    let grains = expand_clump_cpu([0.0; 3], 0.25, 0.15, 2026, &desc, 100_000);
    let dt = t0.elapsed();
    assert_eq!(grains.len(), 100_000);
    assert_eq!(grains.len() * GRIST_STRIDE, 3_200_000);

    for g in grains.iter().step_by(257) {
        assert!(g.position().iter().all(|v| v.is_finite()));
        assert!(g.radius_m() > 0.0);
    }

    let (grist_b, mesh_b, ratio) = memory_comparison_bytes(100_000, 20);
    assert_eq!(grist_b, 3_200_000);
    assert!(mesh_b > grist_b);
    assert!(ratio > 10.0, "expected >10x savings over dense 20-tri grains, got {ratio:.2}x");

    let (g0, m0, r0) = memory_comparison_bytes(100_000, 0);
    assert_eq!(g0, 3_200_000);
    assert_eq!(m0, 0);
    assert_eq!(r0, 0.0);

    eprintln!(
        "100k crystal grains expanded in {:.2} ms | Grist={grist_b} B vs dense={mesh_b} B ({ratio:.2}x smaller)",
        dt.as_secs_f64() * 1000.0
    );
}

#[cfg(feature = "gpu")]
mod naga_ci_wall {
    use wgpu::naga::front::wgsl::parse_str;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate_wgsl(name: &str, src: &str) {
        let module = parse_str(src)
            .unwrap_or_else(|err| panic!("WGSL parse failed for {name}:\n{}", err.emit_to_string(src)));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("WGSL validation failed for {name}:\n{}", err.emit_to_string(src)));
    }

    #[test]
    fn required_holographic_wgsl_shaders_pass_strict_naga_validation() {
        let crystal_holo3d_composed = format!(
            "{}\n{}\n{}",
            mapsynth::optics::OPTICS_WGSL,
            mapsynth::crystal::CRYSTAL_WGSL,
            include_str!("../src/shaders/crystal_holo3d.wgsl"),
        );
        let required: &[(&str, &str)] = &[
            ("optics.wgsl", mapsynth::optics::OPTICS_WGSL),
            ("crystal.wgsl", mapsynth::crystal::CRYSTAL_WGSL),
            ("pcb.wgsl", mapsynth::pcb::PCB_WGSL),
            ("weave_micro.wgsl", mapsynth::weave_micro::WEAVE_MICRO_WGSL),
            ("terrain_micro.wgsl", mapsynth::terrain_micro::TERRAIN_MICRO_WGSL),
            ("jungle_flora.wgsl", mapsynth::jungle_flora::JUNGLE_FLORA_WGSL),
            ("jungle_rock.wgsl", mapsynth::jungle_rock::JUNGLE_ROCK_WGSL),
            (
                "GRIST_CRYSTAL_DRAW_WGSL (OPTICS_WGSL + grist_crystal_draw.wgsl)",
                mapsynth::grist_bridge::GRIST_CRYSTAL_DRAW_WGSL,
            ),
            (
                "GRIST_CRYSTAL_PACK_WGSL (grist_crystal_pack.wgsl)",
                mapsynth::grist_bridge::GRIST_CRYSTAL_PACK_WGSL,
            ),
            (
                "OPTICS_WGSL + CRYSTAL_WGSL + crystal_holo3d.wgsl",
                &crystal_holo3d_composed,
            ),
        ];
        for &(name, src) in required {
            validate_wgsl(name, src);
        }
    }

    #[test]
    fn all_remaining_wgsl_shaders_pass_strict_naga_validation() {
        let tools = mapsynth::solid::TOOLS_WGSL;
        let earth = format!("{tools}\n{}", mapsynth::earth::EARTH_WGSL);
        let snow = format!("{tools}\n{}", mapsynth::snow::SNOW_WGSL);
        let hide = format!("{tools}\n{}", mapsynth::hide::hide_wgsl());
        // cloth_wgsl() embeds knit_wgsl() (knit.wgsl) before cloth.wgsl.
        let cloth_and_knit = format!("{tools}\n{}", mapsynth::cloth::cloth_wgsl());
        let pile = format!("{tools}\n{}", mapsynth::pile::pile_wgsl());
        let horizon_bake = include_str!("../src/shaders/horizon_bake.wgsl");
        let horizon_sun = format!(
            "@group(0) @binding(0) var<storage, read> horizon: array<u32>;\n{}",
            mapsynth::horizon_gpu::HORIZON_SUN_WGSL
        );
        let trace_bake_raw = include_str!("../src/shaders/trace_bake.wgsl");
        let trace_bake = format!(
            "{}{}{trace_bake_raw}",
            mapsynth::trace_gpu::TRACE_BINDINGS_WGSL,
            mapsynth::trace_gpu::TRACE_WGSL
        );
        let trace_bake_head = &trace_bake_raw[..trace_bake_raw
            .find("@fragment fn draw")
            .expect("trace_bake.wgsl defines @fragment fn draw")];
        let trace_mips = format!(
            "{trace_bake_head}{}",
            include_str!("../src/shaders/trace_mips.wgsl")
        );
        let trace_squeeze = include_str!("../src/shaders/trace_squeeze.wgsl");

        let remaining: &[(&str, &str)] = &[
            ("tools.wgsl", tools),
            ("solid.wgsl (TOOLS_WGSL + solid.wgsl)", mapsynth::solid::SOLID_WGSL),
            ("earth.wgsl (TOOLS_WGSL + earth.wgsl)", &earth),
            ("snow.wgsl (TOOLS_WGSL + snow.wgsl)", &snow),
            ("hide.wgsl (TOOLS_WGSL + hide_wgsl)", &hide),
            ("cloth.wgsl + knit.wgsl (TOOLS_WGSL + cloth_wgsl)", &cloth_and_knit),
            ("pile.wgsl (TOOLS_WGSL + pile_wgsl)", &pile),
            ("horizon_bake.wgsl", horizon_bake),
            ("horizon_sun.wgsl", &horizon_sun),
            ("trace.wgsl + trace_bake.wgsl", &trace_bake),
            ("trace_mips.wgsl", &trace_mips),
            ("trace_squeeze.wgsl", trace_squeeze),
        ];
        for &(name, src) in remaining {
            validate_wgsl(name, src);
        }
    }
}
