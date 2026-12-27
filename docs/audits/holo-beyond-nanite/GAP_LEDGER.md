# GAP_LEDGER: `holo-beyond-nanite` (Wave M1–M5 Zero-Trust Audit)

- **Auditor:** Fresh zero-history `/gaps-auditor` (`Ashizukai`)
- **Repo:** `/Users/xmacbookm5/Projects/mapsynth-amok` (`amok/sem-micro-holo`, HEAD `f214b8b` + uncommitted M1–M5 wave)
- **Host / Target:** `macos/aarch64` (10 logical cores, Apple Silicon CPU reference host)
- **External Reference Checked (read-only):** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay/crates/foreplay-iguazu/{src/grist.rs,shaders/grist.wgsl,shaders/grist_draw.wgsl}`
- **Date:** 2026-12-26
- **Verdict:** **`HOLD_P0`** (2 open P0s: `optics.wgsl` fails `naga` parse on reserved keyword `active`; `mapsynth holo-fit` missing and silently falls through to `gen` exiting `0`)

---

## 1. Live Verification & Truth Check

| Claim / Surface | Command / Check Run Live | Result | Truth Tag |
| --- | --- | --- | --- |
| `optics`, `holo_fit`, `crystal`, `pcb`, `weave_micro` tests pass | `CARGO_TARGET_DIR=/tmp/megawave-audit cargo test --test optics --test holo_fit --test crystal --test pcb --test weave_micro` | Exit `0` (optics 7/7, holo_fit 4/4, crystal 6/6, pcb 8/8, weave_micro 8/8) | `VERIFIED` |
| Strict `naga` WGSL CI validation (`--features gpu`) | `CARGO_TARGET_DIR=/tmp/megawave-audit cargo test --features gpu --test wgsl_validate` | Exit `101`: **6 passed, 1 FAILED** (`optics.wgsl:415:9` reserved keyword `active`); `crystal.wgsl`, `pcb.wgsl`, `weave_micro.wgsl`, `grist_crystal_draw.wgsl` passed | `FALSE_CLAIM` (M1 WGSL) |
| `optics.wgsl` lines 415–434 & semantic validation | Aborted by `naga` parse error at line 415; static keyword scan found only `active` | Semantic validation blocked until `active` renamed | `UNVERIFIED` |
| `mapsynth holo-fit` CLI (promised in `MEGAWAVE_PLAN.md:32`) | `/tmp/megawave-audit/debug/mapsynth holo-fit --size 8 --out /tmp/audit-hf` | Exit `0`, silently fell through to `gen` and wrote 16 default material PNGs (`bark`, `forest_floor`, `mud_leaves`, `rock_face`) | `FALSE_CLAIM` |
| `mapsynth holo-crystal` / `holo-pcb` / `holo-weave` / `holo-stats` CLI | Live probes with missing/bad flags, `--out /dev/null/impossible`, `--seed 999999999999`, `--bogus-flag 123`, flag before positional | Bad `--size`/`--tile-m`/`--defect`/`--out` exit `1`; `--seed` silently truncates `u64 as u32`; `--bogus-flag` & pre-positional `basalt` silently ignored (exit `0`) | `PARTIAL` |
| `grist_bridge.rs` byte layout vs `foreplay-iguazu::grist` | Direct source diff of stride, vertex attrs, oct packing, `mixed3`/`luck3`, and `packed[0..3]` | Container layout `MATCH` (32 B, `[Float32x4, Uint32x4]`); `packed[0..3]` payload semantics **incompatible** with `grist.wgsl` | `PARTIAL` |
| `optics.rs` / `OPTICS_WGSL` wired into M1–M5 | `grep -rn "optics::\|OPTICS_WGSL\|opt_" src/ examples/` | **0 callers** outside `src/optics.rs` and `src/shaders/optics.wgsl` | `FALSE_CLAIM` (shared reuse) |
| `crystal_holo3d_compare.png` visual & telemetry check | Inspected PNG directly (`1600×1000`) | Real 3D parallax jump (`HIT 100.0%`), **11,189 ms** HOLO3D vs 226 ms flat; visible vertical comb/stair-step striping on steep cleavage cliffs (esp. TealMineral) | `VERIFIED` (with visual artifact) |
| `nanite_vs_holo_bench.json` math & tolerance check | Python audit of JSON sums/ratios + `rtin` error vs `tol_m` | Storage sums/ratios accurate; **`rtin_256` `max_error_mm=0.4122` > `tol_m=0.25 mm` (+65%)**; `rtin_512` `max_error_mm=null`; 1-run RTIN; high P/E-core eval variance | `PARTIAL` |
| `pcb::PCB_WGSL` export parity | `grep -n "WGSL\|pub const" src/pcb.rs` | Missing (`tests/wgsl_validate.rs:197` works around with `include_str!`) | `PARTIAL` |

**Totals:** `2 VERIFIED` · `5 PARTIAL` · `1 UNVERIFIED` · `3 FALSE_CLAIM`

---

## 2. Reference Parity Matrix (`PARITY`)

| Surface | Status | Evidence |
| --- | --- | --- |
| `GRIST_STRIDE` (`32 B`) & `GRIST_ATTRIBUTES` (`[0 => Float32x4, 1 => Uint32x4]`) | `MATCH` | `src/grist_bridge.rs:25,35-42` vs `foreplay-iguazu/src/grist.rs:20-22` |
| Octahedral `2×16snorm` normal & `mixed3`/`luck3` hash | `MATCH` | `src/grist_bridge.rs:144-182,226-252` vs `foreplay-iguazu/shaders/grist.wgsl:37-42,107-111` |
| `packed[0..3]` GPU buffer compatibility with `Iguazu::Grist::grind()` | `MISSING` | `foreplay-iguazu` packs `[speed_bits, oct_vel, oct_up, wet_tone_open_heaped]`; `grist_bridge` packs `[oct_normal, rgb8_wet, seed, cleavage_ang_glint_rough]` |
| `optics.rs` ↔ `optics.wgsl` finiteness & API parity | `REGRESSED` | `opt_is_finite` (`optics.wgsl:19-21`) rejects `1e30 <= \|x\| < inf` unlike Rust `.is_finite()`; `optics.wgsl:415` fails parse (`active`) |
| `grist_crystal_draw.wgsl` GGX & Fresnel vs `optics.wgsl` | `REGRESSED` | Uses unsafe `pow(clamp(...), 5.0/4.0)` (`grist_crystal_draw.wgsl:236,240`) and omits Smith `G2` visibility (`0.25 * n_dot_l`) |
| `src/pcb.rs` WGSL constant export (`PCB_WGSL`) | `MISSING` | `CRYSTAL_WGSL`, `WEAVE_MICRO_WGSL`, `OPTICS_WGSL`, `GRIST_CRYSTAL_DRAW_WGSL` exist; `PCB_WGSL` absent |
| `mapsynth holo-*` CLI (`holo-fit`, flag ordering, strict arg validation) | `MISSING` | `holo-fit` missing & falls through to `gen`; pre-positional flags and unknown flags silently ignored; `--seed` silently truncates `u64` |
| `holo_fit::fit_pcb` bounds & tests | `REGRESSED` | `axes[1].max` frozen at `start.pitch_m * 0.30` (`src/holo_fit.rs:501-505`); 0 tests for `fit_pcb` |
| UE5 Nanite virtualized triangle page streaming / Megascans runtime | `SKIP_OBLIGATION` | Intentional moat: pure-math `< 1.2 KB` material descriptors, zero neural bloat, zero extra Cargo deps (`MPL-2.0`) |

---

## 3. Performance & Physics Floor Audit (`PERF_FLOOR`)

Host caveat: `macos/aarch64` Apple Silicon CPU reference timings only (10 logical cores; no discrete GPU shader timing yet).

| Hot Path | Current (Measured) | Reference / Target | Physics Floor & Exact Bottleneck |
| --- | --- | --- | --- |
| `crystal::look(obsidian)` (1 thr) | `p50 2,715 ns` (`min 1,979`, `p99 6,221`, 3.1× spread) | `< 400 ns` CPU / `< 0.5 ms` GPU 1080p | **`src/crystal.rs:803-813`** evaluates **both** `c0` and `c1` unconditionally even when `k_s1 == 0` or `use_chip == 0`; `voronoi3` (`src/crystal.rs:344-378`) runs 2×27 cell passes with **27 `sqrt` + 27 div per call (54/px)**; `craze_cracks` runs 3× `noise3` + up to 2×27 `voronoi3_fast` even on discarded `c1`. |
| `crystal::look(quartz)` (1 thr) | `p50 3,906 ns` (`min 1,706`, `p99 11,274`, **6.6× spread**) | `< 400 ns` CPU | Same as obsidian + heavy P/E-core migration noise (`min` faster than obsidian, `p50` 44% slower!). |
| `pcb::look(emerald)` (1 thr) | `p50 6,143 ns` (`min 3,040`, `p99 11,709`, 3.9× spread) | `< 800 ns` CPU | **`src/pcb.rs:826-831`** calls full `eval_height()` **5× per pixel** (center + 4 finite-diff neighbors) → **5× full ~120-SDF `eval_geometry()`**, **5× `eval_fr4_weave()`**, **4× redundant pad `fbm2()`**, plus 3 more `fbm2()` in `look()`. **`pcb::bake`** (`215.7 ms` @ 256²) is **single-threaded** (`threads: 1`) vs 10 threads for `crystal::bake_tile`. |
| `weave_micro::look(bedouin)` (1 thr) | `p50 880 ns` (`min 688`, `p99 2,512`) | `< 300 ns` CPU | `weave_micro::bake` (`51.5 ms` @ 256²) is **single-threaded** (`threads: 1`). |
| `crystal_holo3d` (`3 × 508×392` HOLO3D) | **`11,189 ms`** (Obsidian `2,788`, Teal `4,581`, Lab `3,820`; **49.5×** flat `226 ms`) | `< 150 ms` CPU / `< 2 ms` GPU | **Up to 49 full `crystal::look()` calls/px** (24 march + 4 refine + 1 final + 4 `geometric_normal` + 16 horizon shadow = **~29.3M full evals**) solely to read `.height`! No `crystal::height()` fast path, no `c1` skip, no `optics.rs` reuse. |
| `Tessera` RTIN (`256²` / `512²`) | `32.6 ms` / `135.4 ms` (1 run only) | Repeated runs (`min/p50/p99`) | **`BLIND_SPOT`:** single timed run, no variance; `rtin_256` `max_error_mm=0.4122` > `tol_m=0.25 mm`; `rtin_512` `max_error_mm=null`. |
| Holo Bundle Storage vs 4K/Mesh | `1,122 B` per material (`96 B` preset + `707 B` `.mstat` + `319 B` Grist JSON) | Accurate payload math | Ratios verified (e.g., `44,859×` vs 4K BC no-mips 50.3 MB, `13,113×` vs 512² dense mesh 14.7 MB). **Caveat:** omits shared WGSL shader footprint (`112,307 B` across 5 files; `crystal.wgsl` 25.7 KB + `optics.wgsl` 12.9 KB) and trades memory for ALU eval cost. |

---

## 4. Prioritized Open Gaps (`EV = (Impact × Unlock × Prob) / Cost`, 1–5)

| ID | Sev | Class | Location | Gap & Evidence | I | U | P | C | EV | Route | Exact Close Proof |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| G1 | **P0** | `REALITY` | `src/shaders/optics.wgsl:415`, `tests/wgsl_validate.rs:208` | Reserved WGSL keyword `active` breaks `naga` parse (`exit 101`); semantic check past line 415 aborted; `wgsl_validate.rs` makes `optics.wgsl` optional (`if optics_path.is_file()`). | 5 | 5 | 5 | 2 | **62.5** | `kintsugi` | Rename `active` → `is_active`, move `optics.wgsl` into `required` list; `cargo test --features gpu --test wgsl_validate` passes 7/7. |
| G2 | **P0** | `REALITY` / `PARITY` | `src/bin/mapsynth.rs:48-50,344` | `mapsynth holo-fit` promised in `MEGAWAVE_PLAN.md:32` is missing; silently falls through to `gen` and emits 16 default material PNGs with **exit 0**. | 5 | 5 | 4 | 2 | **50.0** | `kintsugi` | Implement `holo-fit` subcommand (or explicit error for unknown `holo-*` commands and unknown top-level commands); live CLI test verifies exit `0` for valid fit and exit `1` for unknown command. |
| G5 | **P1** | `PERF_FLOOR` | `examples/crystal_holo3d.rs:367-446` | `11,189 ms` CPU render (49.5× flat) caused by up to **49 full `crystal::look()` calls/px** just to read `.height`; 24 uniform march steps leave visible vertical comb striping on steep cleavage cliffs. | 5 | 4 | 5 | 2 | **50.0** | `kintsugi` | Add `crystal::height()` fast path (height-only, skip `craze_cracks`/ripples/albedo/glint/normal) + adaptive/dithered step & bisect; verify `crystal_holo3d` drops ≥5× and cliff striping is visibly reduced in PNG. |
| G6 | **P1** | `PERF_FLOOR` | `src/pcb.rs:826-831,1067` | `pcb::look` (`6,143 ns/sample` p50) runs **5× full `eval_height()`** (5× ~120 SDFs, 5× weave, 4× pad `fbm2`) per pixel; `pcb::bake` (215.7 ms @ 256²) & `weave_micro::bake` are single-threaded. | 5 | 4 | 5 | 2 | **50.0** | `kintsugi` | Add analytical/cached SDF height gradient or skip unaffected sub-blocks per quadrant + parallelize `pcb::bake`/`weave_micro::bake` via `std::thread::scope`; `--release` `nanite_vs_holo_bench` shows ≥3× faster `pcb::look` & ≥5× faster `pcb::bake`. |
| G3 | **P1** | `PARITY` | `src/grist_bridge.rs:5-17`, `src/shaders/grist_crystal_draw.wgsl` | Container stride/attrs match `foreplay-iguazu::Grist`, but `packed[0..3]` payload is incompatible with `grist.wgsl:143` — cannot draw `Grist::grind()` GPU buffers directly without corrupting normals, RGB, seed, and shape. | 4 | 5 | 4 | 2 | **40.0** | `kintsugi` | Either add a `grist_crystal_pack.wgsl` compute adapter consuming `Grist::grind()` output OR document & enforce strict `GristCrystalBuffer` type boundary with round-trip WGSL validation test. |
| G7 | **P1** | `PERF_FLOOR` | `src/crystal.rs:344-378,803-813` | Unconditional `c1` full `eval_clast_scale` even when `k_s1==0`/`use_chip==0`; `voronoi3` runs 2×27 passes with 54 `sqrt`/div per pixel; `craze_cracks` runs on discarded `c1`. | 4 | 4 | 5 | 2 | **40.0** | `kintsugi` | Gate `c1` on `k_s1 > 0 && use_chip > 0.18` (and defer `craze_cracks`/`ripple`), eliminate redundant `sqrt`s in bisector pass (use `d2` pruning or top-K); `--release` `nanite_vs_holo_bench` drops `crystal::look` ≥2.5× with existing `tests/crystal.rs` green. |
| G13 | **P2** | `MAX_POTENTIAL` | `src/optics.rs`, `src/shaders/*.wgsl`, `examples/crystal_holo3d.rs` | Single-source optical pipeline: compose `OPTICS_WGSL` into `crystal`/`pcb`/`weave_micro`/`grist_crystal_draw` and replace duplicated `ggx_spec` + `thin_film_airy_rgb` in `crystal_holo3d.rs` with `mapsynth::optics`. | 4 | 5 | 4 | 2 | **40.0** | `moonshot+amok` | Zero duplicated GGX/Fresnel/Airy functions across repo; composed shader strings validate cleanly under `cargo test --features gpu --test wgsl_validate`. |
| G4 | **P1** | `REALITY` / `PARITY` | `src/shaders/grist_crystal_draw.wgsl:236,240` | Unsafe `pow(clamp(...), 5.0/4.0)` (WGSL UB at base `0.0` on Metal/DX12/Vulkan) and simplified GGX missing Smith `G2` visibility term (`0.25 * n_dot_l`). | 4 | 4 | 5 | 2 | **40.0** | `kintsugi` | Replace `pow()` with explicit multiplication / `opt_fresnel_schlick` and `opt_ggx_specular`; verify zero `pow(` in `grist_crystal_draw.wgsl` + strict `naga` pass. |
| G14 | **P2** | `MAX_POTENTIAL` | `examples/crystal_holo3d.rs` + GPU pipeline | GPU-accelerated grazing holographic path: move the 24-step ray-march + 16-step horizon shadow + `OPTICS_WGSL` onto `wgpu` compute/fragment so `1600×1000` drops from `11,189 ms` CPU → **`< 2 ms` GPU** with zero cliff comb striping. | 5 | 5 | 3 | 2 | **37.5** | `moonshot` | Real `--features gpu` capture renders `1600×1000` 3-panel grazing proof in `< 16.6 ms` (measured GPU timestamp/wall time) and matches optical reference. |
| G8 | **P1** | `PARITY` | `src/optics.rs`, `src/shaders/optics.wgsl:19-21` | `optics.rs` / `OPTICS_WGSL` are **100% unwired** (0 callers in engines or examples); `opt_is_finite` disagrees with Rust `f32::is_finite()` for `1e30 <= \|x\| < inf`. | 4 | 4 | 4 | 2 | **32.0** | `kintsugi` | Wire `mapsynth::optics` into at least `crystal_holo3d` + `grist_crystal_draw`; add cross-check test documenting/matching finiteness threshold. |
| G15 | **P2** | `MAX_POTENTIAL` | `src/bin/mapsynth.rs`, `foreplay-iguazu` | Zero-glue closed-loop factory: end-to-end `mapsynth holo-fit --target foo.mstat --kind auto --out DIR` + native `Iguazu::Grist` crystal expansion mode feeding `grist_crystal_draw.wgsl` directly at 120 FPS. | 5 | 5 | 3 | 3 | **25.0** | `amok` | Single CLI invocation fits a perturbed `.mstat 1` target (>50% dist drop) and writes ready-to-upload `Grist` descriptor + textures; `foreplay-iguazu` integration smoke renders crystal clumps live. |
| G9 | **P1** | `REALITY` / `PARITY` | `src/holo_fit.rs:213,262,501-505`, `tests/holo_fit.rs` | `fit_pcb` freezes `axes[1].max` at `start.pitch_m * 0.30`; `fit_pcb` has 0 tests; `crystal_obsidian` test cheats with matching `seed: 101` and `crystal_kind` test starts from exact presets; dead `improved_in_pass` flag (`let _ =`). | 4 | 3 | 5 | 2 | **30.0** | `kintsugi` | Update `fit_pcb` to step trace width as ratio or dynamic bound, add `fit_pcb` + mismatched-seed `fit_crystal` tests, remove dead `improved_in_pass` or early-exit on convergence; `cargo test --test holo_fit` green. |
| G10 | **P1** | `REALITY` / `PERF_FLOOR` | `examples/nanite_vs_holo_bench.rs:284-286,413`, `nanite_vs_holo_bench.json` | `rtin_256` `max_error_mm=0.4122` exceeds `tol_m=0.25 mm` (+65%); `rtin_512` error is `null`; RTIN bench runs only 1 timed iteration; relative output path breaks outside repo root; `2k_bc` ratio omitted; shared shader bytes (112 KB) not disclosed in JSON. | 3 | 3 | 5 | 2 | **22.5** | `kintsugi` | Verify/fix RTIN tolerance contract (or document why edge/quant error > `tol_m`), measure `rtin_512` error, run RTIN ≥5 timed iterations (`min/p50/p99`), use `CARGO_MANIFEST_DIR`, add `vs_2k_bc_no_mips` and `shared_shader_wgsl_bytes`. |
| G11 | **P2** | `PARITY` | `src/pcb.rs`, `tests/wgsl_validate.rs:197` | Missing `pub const PCB_WGSL: &str = include_str!("shaders/pcb.wgsl");` (inconsistent with sibling engines). | 2 | 4 | 5 | 1 | **40.0** | `kintsugi` | Export `PCB_WGSL` in `src/pcb.rs` and reference `mapsynth::pcb::PCB_WGSL` in `tests/wgsl_validate.rs`. |
| G12 | **P2** | `PARITY` | `src/bin/mapsynth.rs:344,394-410,505` | Flag ordering bug (`holo-crystal --out DIR basalt` silently bakes `obsidian`), unknown flags silently ignored, `--seed 999999999999` silently truncates `u64 as u32`, unknown top-level commands fall through to `gen`. | 3 | 3 | 5 | 2 | **22.5** | `kintsugi` | Parse positional & flag args in a single loop rejecting unknown flags, out-of-range seeds (`u32::from_str`), and unknown subcommands with exit `1`; add CLI regression test. |

---

## 5. Top 3 Truths Cross-Checked Before Finalizing
1. **`G1` (`optics.wgsl:415`):** Directly confirmed by live `cargo test --features gpu --test wgsl_validate` output (`error: name 'active' is a reserved keyword`, exit `101`).
2. **`G2` (`mapsynth holo-fit` silent fallthrough):** Directly confirmed by running `/tmp/megawave-audit/debug/mapsynth holo-fit --size 8 --out /tmp/audit-hf` (`exit=0`, emitted 16 default `forest_floor`/`bark`/`rock_face`/`mud_leaves` PNGs). Default `./mapsynth-out/` side effect from the initial probe was cleaned up.
3. **`G5` / `G6` / `G7` (perf root causes):** Confirmed directly from line-by-line inspection of `crystal_holo3d.rs:367-446` (49 `eval_crystal` calls/px), `src/pcb.rs:826-831` (5× full `eval_height` calls/px + single-threaded `bake`), and `src/crystal.rs:344-378,803-813` (unconditional `c1` + 2×27-cell `voronoi3` with 54 `sqrt`/div per pixel).

---

## Verdict Card

```text
VERDICT: HOLD_P0
TRUTH_CHECK: 2 VERIFIED | 5 PARTIAL | 1 UNVERIFIED | 3 FALSE_CLAIM
OPEN_GAPS: 2 P0 / 8 P1 / 5 P2  (skip_obligation: 1)
TOP_3_BY_EV:
  1. [G1 | EV=62.5 | kintsugi] optics.wgsl:415 reserved keyword `active` breaks strict naga validation (exit 101); test makes optics.wgsl optional.
  2. [G2 | EV=50.0 | kintsugi] `mapsynth holo-fit` missing and silently falls through to `gen` exiting 0 (writes 4 default materials).
  3. [G5 | EV=50.0 | kintsugi] `crystal_holo3d` spends 11,189 ms (49.5x flat) doing up to 49 full `crystal::look()` calls/px for `.height` alone + visible cliff comb striping.
MAX_POTENTIAL_DELTA: `optics.rs`/`OPTICS_WGSL` is 100% unwired, `crystal_holo3d` runs 49 full CPU evals/px instead of a height-only fast path or GPU ray-march, and `Iguazu::Grist`'s `packed[0..3]` format doesn't match `grist_crystal_draw.wgsl` — closing those three turns five strong standalone prototypes into one unified, GPU-fast, zero-glue holographic stack.
LEDGER: docs/audits/holo-beyond-nanite/GAP_LEDGER.md
```
