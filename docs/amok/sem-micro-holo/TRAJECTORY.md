# Frontier Reasoning & Verified Trajectory — MapSynth AMOK `sem-micro-holo`

- **Date:** 2026-12-26
- **Repo:** `/Users/xmacbookm5/Projects/mapsynth-amok` (branch `amok/sem-micro-holo`, base `xirtus/mapsynth` `f214b8b`)
- **Task:** Advance MapSynth (renamed from Matsynth) with resolution-invariant, SEM/micro-CT-grounded holographic texture engines (`crystal`, `pcb`, `weave_micro`), Minkowski/kurtosis `.mstat 1` fingerprinting (`micro_stats`), stdlib dataset distillation (`distill_datasets.py` + `docs/DATASETS.md` incl. `gokayfem/glsl-studies` MIT), and cross-system `Tessera` RTIN + `Iguazu::Grist` proof.

## Key Reasoning (`reasoning_summary`)
1. **Repo grounding:** Located the rename split (`matsynth-checkout` at `daf0bd2`, `fp-engine` dirty WIP pinning old `matsynth`, `foreplay` pinning `mapsynth` `758c3d0`, live `xirtus/mapsynth` HEAD `f214b8b`). Created an isolated worktree `/Users/xmacbookm5/Projects/mapsynth-amok` from `f214b8b` so zero WIP files were touched.
2. **Amdahl decomposition:** Locked a tiny zero-dep serial spine (`src/holo.rs` + `src/lib.rs` exports + 4 doc-only module stubs) to eliminate compile races across 5 parallel slice workers (`S1`–`S5`).
3. **Why kurtosis + Minkowski > 1D FFT:** Measured proof confirmed `crystal_obsidian` and `smooth_sine` share nearly identical `slope_mean` (1.130 vs. 1.123), while raw Pearson kurtosis separates them **5.7×** (15.00 vs. 2.63); `pcb_emerald_enig` reaches 111.39 (42.4×).
4. **Adversarial audit catches:** Fresh zero-history `GAP_AUDITOR` ran `naga 30.0.2` (3/3 WGSL PASS), cross-language `.f32` parity, and edge-case fuzzing, catching 3 real P0s (`G1` debug `i32` overflow, `G2` `NaN`/`Inf` leaks, `G3` `distance()` collapsing `NaN` to `0.0`), 4 P1s (`G4`–`G7`), and 5 P2s (`G8`–`G12`).
5. **Visual & Kintsugi repair:** Closed G1–G10 & G12 in parallel alongside visual polish (softened Obsidian/Basalt cleavage steps, added top/bottom QFP escape vias + clean silkscreen courtyard + ENIG micro-grain, replaced chalky yarn lines with tonal wool cuticle grooves).

## Key Actions & Observations
- **Baseline:** `CARGO_TARGET_DIR=/tmp/amok-mapsynth-base cargo test --lib` → `17 passed; 0 failed` (11.1s compile).
- **Initial `holo_bridge_proof` compile failure (`repaired: true`):** Missing `size_m` field on `Material` struct literal (3 errors `E0063`); fixed immediately and re-ran successfully.
- **Verified proof outputs:** `bridge_metrics.json`, 7 `.mstat` files (667–714 B each), 4 `grist_*.json` descriptors, `crystal_sheet.png`, `pcb_sheet.png`, `weave_micro_sheet.png`, `micro_compare_strip.png`, `review.html`.

## Verifier Gate
- `CARGO_TARGET_DIR=/tmp/amok-holo-final cargo test --test micro_stats --test crystal --test pcb --test weave_micro -- --quiet` → **32 passed, 0 failed** (`passed: true`)
- `CARGO_TARGET_DIR=/tmp/amok-holo-final cargo run --release --example holo_bridge_proof` → **exit 0** (`passed: true`)
- `python3 -m unittest discover -s scripts -p 'test_*.py' -v` → **12 passed, 0 failed** (`passed: true`)
- External `naga 30.0.2` WGSL validation (during Wave 2 audit before non-structural polish; `pow(frac, 4.0)` subsequently replaced by `f2 * f2`): **3/3 PASS** (`G11` notes adding an in-repo GPU feature test later).

---

## Wave 2–4: `/megawave → /maxvalue → /amok → /gaps-auditor → /kintsugi → /cynic → /comms`

- **Docs emitted:** `docs/megawaves/holo-beyond-nanite/MEGAWAVE_PLAN.md`, `docs/maxvalue/holo-beyond-nanite/VALUE_LEDGER.md`, `docs/audits/holo-beyond-nanite/GAP_LEDGER.md`, `docs/audits/holo-beyond-nanite/CYNIC_TRIAL.md`, `docs/comms/holo-beyond-nanite-report.md`.
- **New modules:** `src/optics.rs` + `optics.wgsl`, `src/holo_fit.rs`, `src/grist_bridge.rs` + `grist_crystal_draw.wgsl`, `tests/wgsl_validate.rs`, `examples/crystal_holo3d.rs`, `examples/nanite_vs_holo_bench.rs`, `mapsynth holo-{crystal,pcb,weave,stats,fit}` CLI.
- **Defects caught & repaired (`repaired: true`):**
  - `optics.wgsl:415` reserved keyword `active` → `is_active` (caught live by `wgpu::naga`).
  - `mapsynth holo-fit` missing & silently fell through to `gen` → wired + strict CLI exit `1` on unknown cmds/flags/overflowing `--seed`.
  - `grist_crystal_draw.wgsl` unsafe `pow()` + missing Smith `G2` → explicit mults + Heitz Smith `G2`.
  - `fit_pcb` frozen `axes[1].max` → dynamic `pcb_trace_max(pitch_m)` + early-exit.
  - `crystal_holo3d` 49 full `crystal::look()` calls/px (`11,189 ms`) + cliff comb/slice striping → `crystal::height_only()` + `mapsynth::optics` + adaptive jittered march & cliff face normal (**`1,943.6 ms`, 5.76× faster**).
  - `pcb::look` 5× redundant `eval_height()` (`6,143 ns`) + single-threaded bake (`215.7 ms`) → cached center/2-tap edge-only + parallel bake (**`410.49 ns`, 14.97×; `6.50 ms`, 33.18×**).
- **Final Verifier Gate (`passed: true`):**
  - `CARGO_TARGET_DIR=/tmp/kintsugi-holo-final cargo test --features gpu --test wgsl_validate` → **6 passed, 0 failed** (all 5 WGSL shaders strict `naga` PASS).
  - `CARGO_TARGET_DIR=/tmp/kintsugi-holo-final cargo test --release --test optics --test holo_fit --test micro_stats --test crystal --test pcb --test weave_micro -- --quiet` → **47 passed, 0 failed**.
  - `CARGO_TARGET_DIR=/tmp/kintsugi-holo-final cargo run --release --example nanite_vs_holo_bench` → **exit 0**.
  - `python3 -m unittest discover -s scripts -p 'test_*.py' -v` → **12 passed, 0 failed**.

---

## MaxValue Waves 2–3: Real Metal 1080p GPU + Real CC0 Poly Haven Fits + Kintsugi Shader Pass

- **W2-A (`grist_crystal_pack.wgsl`, `crystal_holo3d.wgsl`, `gpu_holo_bench.rs`):** Real Apple M5 Metal `TIMESTAMP_QUERY` (`1.0 ns/tick`, warmup=2, runs=10).
  - `grist_crystal_pack` 100k: **`0.063 ms` p50** (`1.60B grains/s`, 64/64 exact parity: `rgb_lsb=0`, `wet_lsb=0`, `min_ndot=1.000000`).
  - `weave_micro` 1080p: **`3.94 ms` p50** (`526.0 MPix/s`).
  - `pcb` 1080p: **`13.15 ms` p50** (`157.7 MPix/s`).
- **W2-B (`OPTICS_WGSL` single-source compose):** `grist_crystal_draw.wgsl` now calls `opt_ggx_specular` / `opt_fresnel_schlick` directly.
- **W2-C (4 real CC0 Poly Haven 1K scans, zero raw images committed):** `clean_pebbles` **48.6%**, `sand_01` **34.7%**, `dark_rock@0.25m` **47.1%**, `gravel_ground_01` **14.9%** (`docs/maxvalue/holo-beyond-nanite/real_fits/RESULTS.md`).
- **W2-D (`nanite_vs_holo_bench.rs`):** Fixed stale `(1 thr)` label → live `threads: 10`.
- **W3-B (`G1` P0 + `G4` P2):** Exported `GRIST_CRYSTAL_PACK_WGSL`; mandatory strict `wgpu::naga` validation across all WGSL files & compositions → **`6/6 PASS` (0.23s)**.
- **W3-A (`G2` + `G5` + `G3`):** Register-free 2-pass Voronoi, `c1` gating, pre-folded planes, boundary-adaptive 24+6 ray-march:
  - `crystal.wgsl` 1080p: **`20.14 → 15.42 ms` p50 (`1.31×`)**, variance **`3.07× → 1.44×`**.
  - `crystal_holo3d.wgsl` 1080p: **`535.24 → 152.61 → 110.11 ms` p50 (`4.86×` total)**; sawtooth comb teeth eliminated visually.

---

## AMOK Wave 4: GPU Hi-Z Pyramid (`17.72×`), Macro Poly Haven Refit, sRGB Guard & `terrain_micro`

- **W4-A + Close-A (`crystal_holo3d.wgsl` + `gpu_holo_bench.rs`):** 11-mip `1024×1024×3` `R32Float` max-height pyramid + `C^1` 3×3 quadratic B-spline exact-derivative cliff slope + deleted dead `HOLO_CLIFF_TWIST`.
  - **`crystal_holo3d` @ `1920×1080` Apple M5 Metal `TIMESTAMP_QUERY`:** `535.24 → 152.61 → 110.11 → 33.64 → 30.21 ms` p50 (**`17.72×` total speedup**, `68.6 MPix/s`, bake `3.70 ms`).
  - **`grist_crystal_pack` 100k:** `0.060 ms` p50 (`1.68B grains/s`, 64/64 exact parity: `rgb_lsb=0`, `wet_lsb=0`, `min_ndot=1.000000`).
  - **`wgsl_validate --features gpu`:** `6/6 PASS`.
- **W4-B (`holo_fit.rs` + `micro_stats.rs`):** Dynamic `crystal_grain_bounds(tile_m)` + `distance_resolution_invariant()`.
  - Real CC0 Poly Haven refits (`holo_fit`: `8/8`, `micro_stats`: `11/11`, `0.42s`): `gravel_ground_01` kurt `2.70 → 12.23` (vs `12.91`, res-inv **`-67.3%`**), `clean_pebbles` kurt `2.66 → 3.24` (vs `3.25`, **`-42.7%`**), `sand_01` kurt `3.36 → 8.01` (vs `7.97`, **`-40.7%`**), `dark_rock` kurt `2.72 → 12.30` (vs `30.86`, **`-49.2%`**).
- **W4-C (`scripts/distill_datasets.py`):** `detect_srgb_normal()` auto-detector, stderr + `.mstat` `# warning:` emission, `--linearize-normal` recovery (`14/14` Python tests PASS).
- **W4-D + Close-B (`src/terrain_micro.rs` + `terrain_micro.wgsl`):** `WindSand` (`4.01×` anisotropy, `0.980` matte rough), `FissuredBasalt` (isotropic crystalline shelves, kurt **`17.12 > 15`**), `CrackedPlaya` (smooth 3-neighbor `smin` Voronoi triple junctions, zero wedge pinches), `GravelAlluvium` (wet capillary rims). Mirrored `tm_is_finite`, `tm_clamp_finite`, `tm_wrap_angle`, `tm_wrap_coord`, `px` floor `[1e-7, 1e3]`. Verified **`9/9` release tests + `1/1` strict `naga` PASS**.
- **Final Open Gap State:** **0 open P0, 0 open P1** across Waves 1–4.
