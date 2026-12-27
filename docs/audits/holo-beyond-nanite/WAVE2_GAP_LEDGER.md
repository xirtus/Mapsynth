# WAVE 2 GAP_LEDGER: `holo-beyond-nanite` (Zero-Trust Verification Gate)

- **Auditor:** Fresh zero-history `/gaps-auditor` (`Ashizukai`)
- **Repo:** `/Users/xmacbookm5/Projects/mapsynth-amok` (`amok/sem-micro-holo`, `CARGO_TARGET_DIR=/tmp/maxvalue-w2-audit`)
- **Host / Target:** `macos/aarch64` (Apple M5 IntegratedGpu, Metal backend via `wgpu 30.0.2`, `TIMESTAMP_QUERY` 1.0000 ns period)
- **External Reference Checked (read-only):** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay/crates/foreplay-iguazu/{src/grist.rs,shaders/grist.wgsl,shaders/grist_draw.wgsl}`
- **Date:** 2026-12-27
- **Verdict:** **`HOLD_P0`** (1 open P0: `cargo test --features gpu --test wgsl_validate` fails `exit 101` because `tests/wgsl_validate.rs:256-263` parses `src/shaders/crystal_holo3d.wgsl` raw without prepending `OPTICS_WGSL` + `CRYSTAL_WGSL`)

---

## 1. Live Verification & Truth Check

| # | Audit Item / Claim | Command / Check Run Live | Result | Truth Tag |
| --- | --- | --- | --- | --- |
| 1 | Strict `naga` WGSL CI validation for **all 7** WGSL files/compositions (`--features gpu`) | `CARGO_TARGET_DIR=/tmp/maxvalue-w2-audit cargo test --features gpu --manifest-path /Users/xmacbookm5/Projects/mapsynth-amok/Cargo.toml --test wgsl_validate -- --nocapture` | **Exit `101`: 5 passed, 1 FAILED.** `optics.wgsl`, `crystal.wgsl`, `pcb.wgsl`, `weave_micro.wgsl`, `GRIST_CRYSTAL_DRAW_WGSL`, and `grist_crystal_pack.wgsl` parsed & validated cleanly; **`crystal_holo3d.wgsl` panicked** at `tests/wgsl_validate.rs:236:35` (`error: no definition in scope for identifier: CrystalParams` at line 26). | `FALSE_CLAIM` (all 7 pass) |
| 2 | `examples/gpu_holo_bench.rs` compiles **without** and **with** `--features gpu` | `cargo check --example gpu_holo_bench` & `cargo check --features gpu --example gpu_holo_bench` | Both exited **`0`** cleanly (`dev` profile, `31.88s` / `23.18s`). | `VERIFIED` |
| 3 | `src/shaders/grist_crystal_pack.wgsl` matches `foreplay-iguazu/shaders/grist.wgsl:143` & `src/grist_bridge.rs` | Line-by-line byte/offset/formula audit of `InGrain`, `OutGrain`, `gcp_oct_pack`/`gcp_oct_unpack`, `gcp_mixed3`, `pack4x8unorm` order, and `gpu_holo_bench.rs` CPU mirror | **Exact 32 B input match** with `grist.wgsl:143` (`at: vec3f`, `radius: f32`, `packed.x = speed`, `packed.y = oct(vel)`, `packed.z = oct(up)`, `packed.w = pack4x8unorm(wet, l2.y, clear, heaped*open)`). **Exact 32 B output match** with `GristGrainPacked` (`[oct_normal, rgb8_wet, grain_seed, shape_bits]`) and `mixed3` hash constants. **Doc drift:** `src/grist_bridge.rs:82` still states *"Until that adapter pass exists..."* and does not export `GRIST_CRYSTAL_PACK_WGSL`. Note: `expand_clump_cpu` uses a distinct clump-expansion hash/Fibonacci scatter (not 1:1 with `Iguazu::Grist`'s already-expanded `Grain`). | `PARTIAL` |
| 4 | `docs/maxvalue/holo-beyond-nanite/real_fits/*.mstat` & `results.json` — zero raw scan images & `/tmp/maxvalue-ph-refs` deleted | File scan (`find` + `git ls-files --others`), Python verification of all 4 `.mstat` headers & `results.json` sums/drops, `ls -ld /tmp/maxvalue-ph-refs /tmp/maxvalue-ph-fits` | All 4 `.mstat` files valid `mstat 1` (`958`–`1,165 B`); `raw_assets_committed: false`; all 8 `reduction_pct` & `residual_terms` sums match within `0.0001` rounding; **0 raw scan images in repo** (only 6 rendered doc proof PNGs, 1 from Wave 2: `gpu_crystal_holo3d_1080p.png`); both `/tmp/maxvalue-ph-refs` and `/tmp/maxvalue-ph-fits` deleted (`No such file or directory`). | `VERIFIED` |
| 5 | `Cargo.toml`, `Cargo.lock`, `fp-engine`, `matsynth-checkout` unmodified by Wave 2 | `git diff -- Cargo.toml Cargo.lock`, `ls -lT` timestamps, `matsynth-checkout` `git status --short`, `fp-engine` status grep for `grist\|mapsynth\|crystal_holo\|holo_fit\|iguazu\|wgsl_validate` | `Cargo.toml` & `Cargo.lock` zero diff (mtime `Dec 26 19:01:57`); `matsynth-checkout` completely clean (`daf0bd2`); `fp-engine` has unrelated pre-existing WIP, **`NO_WAVE2_MATCHES_IN_FP_ENGINE`**. | `VERIFIED` |
| 6 | `gpu_holo_bench.json` math & visual inspection of `gpu_crystal_holo3d_1080p.png` | Python check of pixel count, `grains_per_s`, `mpix_per_s`, quantile ordering (`min ≤ p50 ≤ p99`), `wall ≥ gpu`; direct visual inspection of `gpu_crystal_holo3d_1080p.png` (`1920×1080`) | All math verified: `1920×1080 = 2,073,600`; `mpix_per_s` exact to `≤0.005`; `grains_per_s` within `0.027%` (JSON 4-dp rounding of `0.0626 ms`); `min ≤ p50 ≤ p99` and `wall ≥ gpu` hold everywhere. **Visual defect found:** `gpu_crystal_holo3d_1080p.png` exhibits visible **sawtooth / stair-step comb artifacts** along steep cleavage silhouettes on all 3 panels (Obsidian, Teal Mineral, Labradorite Basalt). | `PARTIAL` |

**Totals:** `3 VERIFIED` · `2 PARTIAL` · `0 UNVERIFIED` · `1 FALSE_CLAIM`

---

## 2. Reference Parity & Cross-Check Matrix

| Surface | Status | Evidence |
| --- | --- | --- |
| `grist_crystal_pack.wgsl` ↔ `foreplay-iguazu/shaders/grist.wgsl:143` (`InGrain` 32 B) | `MATCH` | `at`, `radius`, `packed.{x,y,z,w}` offsets, `oct_unpack` fold (`>= vec2f(0.0)`), `pack4x8unorm` lane order (`wet`, `l2.y`, `clear`, `heaped*open`), and `mixed3` LCG+mix constants identical. |
| `grist_crystal_pack.wgsl` ↔ `src/grist_bridge.rs::GristGrainPacked` (`OutGrain` 32 B) | `MATCH` | `[oct_normal, rgb8_wet, grain_seed, planes\|ang\|glint\|rough]` matches `GristCrystalBuffer` layout; `gpu_holo_bench.rs` reports `64/64` spot checks (`max_rgb_lsb_err=0`, `max_wet_lsb_err=0`, `min_normal_dot=1.000000`). |
| `grist_bridge.rs` docs & WGSL export for `grist_crystal_pack.wgsl` | `MISSING` | `src/grist_bridge.rs:82` stale claim (*"Until that adapter pass exists..."*); no `pub const GRIST_CRYSTAL_PACK_WGSL`. |
| `tests/wgsl_validate.rs` strict validation of composed `crystal_holo3d.wgsl` | `REGRESSED` | `tests/wgsl_validate.rs:256-263` feeds raw `crystal_holo3d.wgsl` (which declares `// MUST be concatenated after optics.wgsl and crystal.wgsl`) without prepending dependencies, breaking `--features gpu --test wgsl_validate`. |
| `real_fits` `.mstat 1` profiles & `results.json` honesty | `MATCH` | Valid `mstat 1`, OLS `height_scale_m` calibration, sRGB normal bug caught on `gravel_ground_01` (`r: 0.3110 → 0.8267`), hard clamps & resolution mismatch honestly disclosed in `RESULTS.md`. |
| `expand_clump_cpu` ↔ `grist_crystal_pack.wgsl` grain scatter | `SKIP_OBLIGATION` | Different entry points: `expand_clump_cpu` expands clumps on CPU; `grist_crystal_pack.wgsl` adapts `Iguazu::Grist::grind()` GPU `Grain` output without readback. |

---

## 3. GPU Performance & Physics Floor (`1920×1080`, Apple M5 Metal `TIMESTAMP_QUERY`)

Host caveat: `macos/aarch64` Apple M5 IntegratedGpu (`2,073,600` pixels/frame); not discrete desktop GPU.

| Shader / Pass | `min` (ms) | `p50` (ms) | `p99` (ms) | `wall p50` (ms) | Throughput | vs. 60 FPS (`16.67 ms`) | Exact Physics-Floor Bottleneck |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `grist_crystal_pack` (100k grains) | `0.0616` | `0.0626` | `0.3612` | `0.6108` | `1.598B grains/s` | `0.004×` | Near memory bandwidth floor (`6.4 MB` R+W ÷ `62.6 µs` ≈ **`102 GB/s`** effective!). |
| `weave_micro.wgsl` | `3.7516` | `3.9420` | `5.8117` | `5.3108` | `526.03 MPix/s` | `0.24×` | Well inside 60 FPS budget. |
| `pcb.wgsl` | `12.6680` | `13.1528` | `20.6485` | `15.1159` | `157.65 MPix/s` | `0.79×` | Inside 60 FPS, `p99` (`20.65 ms`) spikes over 16.67 ms. |
| **`crystal.wgsl`** | `8.0057` | **`20.1353`** | **`24.5634`** | `24.2125` | `102.98 MPix/s` | **`1.21×` OVER** | **Biggest single Kintsugi GPU win left:** `src/shaders/crystal.wgsl` missed the CPU Kintsugi pass! (1) `cry_voronoi3` (`crystal.wgsl:201-235`) still allocates **`var pts: array<vec3f, 27>;`** (324 B/thread register/stack spill on Metal) and runs **27 `sqrt` + 27 div** instead of `d2s` + `num2 < edge_sq * dl2` (1 `sqrt` at return, matching `src/crystal.rs:348-401`). (2) `crystal_look` (`crystal.wgsl:535-543`) runs **`c1` full `cry_eval_clast()` unconditionally** (incl. `cry_voronoi3`, `cry_craze_cracks` = 3× `cry_noise3` + up to 2× `cry_voronoi3_fast`, `ripple`) even when `k_s1 == 0` or `use_chip <= 0.18`. (3) **3.07× variance** (`8.01` → `24.56 ms`). |
| **`crystal_holo3d.wgsl`** | `138.5103` | **`152.6125`** | `156.8703` | `153.8351` | `13.59 MPix/s` | **`9.16×` OVER** | Calls `crystal_look()` **1–2×/px** (`:259`, plus `:269` on steep walls `wb > 0.05`) PLUS up to **52× `holo_height_fast_clast()`/px** (`32` march + `6` refine + `2` wall slope + `12` shadow = **`~108M` 27-cell 3D Voronoi evals ≈ `2.9B` cell hashes/frame** @ 1080p!). No coarse-to-fine height tile / mip skip. |

---

## 4. Prioritized Open Gaps (`EV = (Impact × Unlock × Prob) / Cost`, 1–5)

| ID | Sev | Class | Location | Gap & Evidence | I | U | P | C | EV | Route | Exact Close Proof |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| G1 | **P0** | `REALITY` | `tests/wgsl_validate.rs:256-263` | `crystal_holo3d.wgsl` validated raw without prepending `OPTICS_WGSL` + `CRYSTAL_WGSL` → **`exit 101`** (`error: no definition in scope for identifier: CrystalParams`). Also both Wave 2 shaders are still gated behind `if path.is_file()` instead of `required`. | 5 | 5 | 5 | 1 | **125.0** | `kintsugi` | Compose `format!("{OPTICS_WGSL}\n{CRYSTAL_WGSL}\n{holo3d}")` and move both `grist_crystal_pack.wgsl` and `crystal_holo3d.wgsl` into `required`; `cargo test --features gpu --test wgsl_validate` passes all 7 compositions (exit `0`). |
| G2 | **P1** | `PERF_FLOOR` | `src/shaders/crystal.wgsl:201-235,535-543`, `src/shaders/crystal_holo3d.wgsl:259-269` | `crystal.wgsl` (`20.1353 ms` p50 @ 1080p, `min 8.01`, `p99 24.56`) lacks the CPU Kintsugi pass (`d2` bisector pruning with 0 `sqrt` in loop, drop `pts[27]` spill or store `d2s`, gate `c1` on `k_s1 > 0 && use_chip > 0.18`, defer `craze_cracks`/`ripple`). Cascades straight into `crystal_holo3d.wgsl` (`152.6125 ms` p50). | 5 | 5 | 5 | 2 | **62.5** | `kintsugi` | Port CPU Kintsugi pass into `crystal.wgsl` + `cry_height_only()`; re-run `gpu_holo_bench` expecting **`crystal.wgsl` ≥2.5× faster** (`< 8 ms` p50 @ 1080p) and `crystal_holo3d.wgsl` drop measured + `wgsl_validate` green. |
| G3 | **P1** | `REALITY` / `PARITY` | `docs/maxvalue/holo-beyond-nanite/assets/gpu_crystal_holo3d_1080p.png`, `src/shaders/crystal_holo3d.wgsl:230,249` | Visible **sawtooth / stair-step comb artifacts** along steep cleavage silhouettes across all 3 panels at 15° grazing angle (inspected directly). Comments at `:230` (`24-step jittered`) and `:249` (`5-step`) drift from constants (`HOLO_MARCH_STEPS = 32u` deterministic, `HOLO_REFINE_STEPS = 6u`). | 4 | 4 | 4 | 2 | **32.0** | `kintsugi` | Add analytical/grazing silhouette smoothing or slope-adaptive step + fix stale step comments; re-capture `gpu_crystal_holo3d_1080p.png` with visibly clean steep edges. |
| G4 | **P2** | `PARITY` | `src/grist_bridge.rs:82`, `src/shaders/grist_crystal_pack.wgsl` | Stale doc comment (*"Until that adapter pass exists, this module is CPU-validated and schema-isolated."*) and missing `pub const GRIST_CRYSTAL_PACK_WGSL` export. | 2 | 4 | 5 | 1 | **40.0** | `kintsugi` | Export `GRIST_CRYSTAL_PACK_WGSL`, update doc comment in `src/grist_bridge.rs`, reference it in `tests/wgsl_validate.rs`. |
| G5 | **P2** | `PERF_FLOOR` | `src/shaders/crystal.wgsl` (`min 8.01` vs `p99 24.56`, 3.07×) | High variance on `crystal.wgsl` 1080p GPU timing (register pressure / Metal frequency ramp). | 3 | 3 | 5 | 1 | **45.0** | `kintsugi` | Re-bench `gpu_holo_bench` with longer warmup after G2 eliminates `pts[27]` spill and confirm `p99/min < 1.5×`. |
| G6 | **P2** | `MAX_POTENTIAL` | `src/shaders/crystal_holo3d.wgsl:239-292` | `152.61 ms` @ 1080p (`~108M` 27-cell 3D Voronoi evals/frame) lacks coarse-to-fine height-tile / mip culling (or a 2D-slice heightfield fast mode for grazing ray-march), keeping 1080p grazing crystal worlds at `6.55 FPS`. | 5 | 5 | 3 | 3 | **25.0** | `moonshot` | Add hierarchical tile-max `z` / mip-height pyramid (or optional 2D Voronoi heightfield) so `crystal_holo3d.wgsl` hits **`< 8–16 ms` (`≥60 FPS`) @ 1080p** on Apple M5 Metal. |
| G7 | **P2** | `PARITY` | `src/holo_fit.rs`, `src/micro_stats.rs` (from `real_fits/RESULTS.md`) | Real CC0 Poly Haven scan calibration honestly uncovered 3 model gaps: (a) `CRYSTAL_GRAIN_MAX = 0.12 m` clamps 3/4 scans (`dark_rock` kurtosis `30.86 → 2.72`); (b) `mink_perim`/`mink_euler` compare `256²` target against `64²` fit grid (`0.33–1.37` residual inflation); (c) `sand_01` roughness (`0.990`) + directional anisotropy exceed isotropic `CrystalKind` presets (`~0.70–0.76`). | 4 | 4 | 4 | 3 | **21.3** | `kintsugi+moonshot` | Scale `CRYSTAL_GRAIN_MAX` by `tile_m`, normalize/match `grid_n` in `micro_stats::distance()`, and add macro-fissure + anisotropic ripple engines; re-run `holo-fit` on the 4 `.mstat` files. |

---

## 5. Top 3 Truths Cross-Checked Before Finalizing
1. **`G1` (`tests/wgsl_validate.rs` exit `101`):** Directly observed live in `CARGO_TARGET_DIR=/tmp/maxvalue-w2-audit cargo test --features gpu --test wgsl_validate` (`panicked at tests/wgsl_validate.rs:236:35` on `crystal_holo3d.wgsl:26` `CrystalParams`).
2. **`G2` (`crystal.wgsl` missing CPU Kintsugi pass):** Confirmed by reading `src/shaders/crystal.wgsl:201-235` (`var pts: array<vec3f, 27>` + `1.0 / sqrt(dl2)` inside loop) and `:535-543` (unconditional `c1 = cry_eval_clast(...)`) side-by-side against `src/crystal.rs:348-401`, plus `gpu_holo_bench.json` (`20.1353 ms` p50).
3. **`G3` (`gpu_crystal_holo3d_1080p.png` sawtooth comb artifacts):** Directly inspected the rendered PNG (`1920×1080`) — clear stair-step comb teeth along steep cleavage edges in all 3 panels — and confirmed stale step comments at `src/shaders/crystal_holo3d.wgsl:230,249`.
