# Gap Ledger — `holo-beyond-nanite` (Wave 4 Integrated Gate)

- **Audited:** `2026-12-27 06:20 UTC` @ `/Users/xmacbookm5/Projects/mapsynth-amok` (`amok/sem-micro-holo` @ `f214b8b` + uncommitted Wave 1–4 tree; `CARGO_TARGET_DIR=/tmp/amok-w4-audit`)
- **Target / Host:** `aarch64-apple-darwin` (Apple M5 IntegratedGpu, Metal backend via `wgpu 30.0.2`, `TIMESTAMP_QUERY` `1.0000 ns`/tick)
- **Reference / Competitor:** Wave 2 Gate (`WAVE2_GAP_LEDGER.md`), `VALUE_LEDGER.md` (Waves 1–3), `foreplay-iguazu::Grist` (32 B layout), Poly Haven CC0 1K scans (`real_fits/`)
- **Overall Verdict:** **`HOLD_P1`** (0 P0 blockers, all requested test suites PASS; 2 P1 visual defects directly observed in rendered proof PNGs)
- **Truth Snapshot:** `5 VERIFIED · 1 PARTIAL · 0 UNVERIFIED · 0 FALSE_CLAIM`
- **Open Counts:** `0 P0 · 2 P1 · 6 P2 · 1 SKIP_OBLIGATION`

---

## 1. Reality & Claim Audit

| Claim / Requirement | Truth State | Evidence (`file:line` / cmd / capture) | Notes |
| --- | --- | --- | --- |
| Strict `naga` validation across all WGSL shaders & compositions (`wgsl_validate`, `--features gpu`) | `VERIFIED` | `CARGO_TARGET_DIR=/tmp/amok-w4-audit cargo test --features gpu --test wgsl_validate` → **exit `0`**, **`6 passed; 0 failed`** (`1.14s`) | Validates 7 required shaders/compositions (`optics.wgsl`, `crystal.wgsl`, `pcb.wgsl`, `weave_micro.wgsl`, `GRIST_CRYSTAL_DRAW_WGSL`, `GRIST_CRYSTAL_PACK_WGSL`, `OPTICS_WGSL+CRYSTAL_WGSL+crystal_holo3d.wgsl`). Does not yet list `terrain_micro.wgsl` (`G3`). |
| Release test suite (`optics`, `holo_fit`, `micro_stats`, `crystal`, `pcb`, `weave_micro`, `terrain_micro`) | `VERIFIED` | `CARGO_TARGET_DIR=/tmp/amok-w4-audit cargo test --release --test optics --test holo_fit --test micro_stats --test crystal --test pcb --test weave_micro --test terrain_micro -- --quiet` → **exit `0`**, **`58 passed; 0 failed`** (`0.50s` total) | Breakdown: `crystal` 7, `holo_fit` 8, `micro_stats` 11, `optics` 7, `pcb` 9, `terrain_micro` 8, `weave_micro` 8. |
| Strict `naga` validation of `terrain_micro.wgsl` | `VERIFIED` | `CARGO_TARGET_DIR=/tmp/amok-w4-audit cargo test --offline --features gpu --release --test terrain_micro naga_validates_terrain_micro_wgsl` → **exit `0`**, **`1 passed; 0 failed`** (`0.00s`) | Passed `ValidationFlags::all()` + `Capabilities::all()`. |
| Python unit tests (`scripts/test_*.py`) | `VERIFIED` | `python3 -m unittest discover -s /Users/xmacbookm5/Projects/mapsynth-amok/scripts -p 'test_*.py' -v` → **exit `0`**, **`14 passed; 0 failed`** (`2.573s`) | Covers `srgb_to_linear`, non-finite sanitization, Minkowski, odd-13 periodic bilinear, license guard, CLI self-demo. |
| Untouched boundaries, zero raw scan images, zero stubs/`unsafe` in new files | `VERIFIED` | `git diff Cargo.toml Cargo.lock` empty (mtime `Dec 26 19:01:57`); `matsynth-checkout` clean (`daf0bd2`); `fp-engine` `git status -s` grep has 0 matches for Wave 4 files; `git ls-files --others` shows only rendered doc proof PNGs (0 raw scans); `grep` for `todo!\|unimplemented!\|TODO\|FIXME\|unsafe ` in all new `src/`, `src/shaders/`, `tests/`, `examples/`, `scripts/` = **0 hits** | Clean separation preserved. |
| `gpu_holo_bench.json` math (`535.24 → 152.61 → 110.11 → 33.64 ms`), edge cases (`srgb_to_linear`, `tile_m = 0`, `NaN`), and visual proof quality | `PARTIAL` | Python verification of `docs/maxvalue/holo-beyond-nanite/assets/gpu_holo_bench.json`; live probe of `scripts/distill_datasets.py`; code audit of `src/terrain_micro.rs`, `src/shaders/terrain_micro.wgsl`, `src/holo_fit.rs`; direct inspection of `gpu_crystal_holo3d_1080p.png` & `terrain_micro_sheet.png` | All JSON math & speedup ratios exact (**15.91× total**); `tile_m=0`/`NaN`/`srgb_to_linear` handled safely at public boundaries. **Defects found:** steep-cliff vertical banding + Teal ridge noise in `gpu_crystal_holo3d_1080p.png` (`G1`), macro spikes/square pillows in `terrain_micro_sheet.png` (`G2`), Rust↔WGSL drift (`G4`), GPU variance + stale `VALUE_LEDGER.md` (`G5`), and minor `distill_datasets.py` helper edge cases (`G6`). |

---

## 2. Reference Parity Matrix

| Capability / Workflow | Reference | Ours | Status | Notes |
| --- | --- | --- | --- | --- |
| `crystal_holo3d.wgsl` Wave 2 → Wave 4 validation (`G1` from W2) | Wave 2 failed `exit 101` | `wgsl_validate` passes `6/6` incl. composed `OPTICS_WGSL+CRYSTAL_WGSL+crystal_holo3d.wgsl` | `BETTER` | Wave 2 P0 closed and verified live. |
| `terrain_micro.wgsl` centralized in `tests/wgsl_validate.rs` | `wgsl_validate.rs` covers all holographic shaders | Only validated in `tests/terrain_micro.rs::naga_validates_terrain_micro_wgsl` | `MISSING` | Logged as `G3`. |
| `terrain_micro.rs` ↔ `terrain_micro.wgsl` extreme-coord / `NaN` / `px` handling | `crystal.rs`/`pcb.rs`/`weave_micro.rs` clamp `px` to `[1e-7, 1e3]` | `px = 0.0` snaps to far-field flat `1e6`; WGSL drops `|p|>1e5` to `0.0` instead of wrapping; `wind_angle_rad` unsanitized in WGSL | `REGRESSED` | Logged as `G4`. |
| `holo_fit.rs` `tile_m = 0` & `crystal_grain_bounds(tile_m)` | W2-C clamped `CRYSTAL_GRAIN_MAX = 0.12 m` | `fit_*` reject `tile_m <= 0`/`NaN`; `crystal_grain_bounds` scales `(tile_m*0.45).clamp(0.12, 2.0)` with safe fallback on `0.0` | `BETTER` | Verified via `tests/holo_fit.rs` 8/8 PASS. |
| `distill_datasets.py` `srgb_to_linear` & `detect_srgb_normal` | IEC 61966-2-1 piecewise transfer | Seam diff `2.33e-9` at `0.04045`; `NaN`/`±Inf` → `0.0`; detects sRGB normal bias cleanly | `MATCH` | Minor helper edge cases noted in `G6`. |
| `terrain_micro` wired into `holo_fit.rs` & `mapsynth` CLI | `crystal`/`pcb`/`weave` wired into `mapsynth holo-*` | Zero references in `src/holo_fit.rs` or `src/bin/mapsynth.rs` | `MISSING` | Logged as `G7`. |
| `crystal_holo3d.wgsl` `holo_pow_pos` guard | Zero unguarded `pow(` | `holo_pow_pos` (`crystal_holo3d.wgsl:53`) guards `pow(max(x, 1.0e-5), e)` | `SKIP_OBLIGATION` | Safe non-negative guard; banning `pow()` entirely here is stylistic rather than a safety trap (only `HOLO_CLIFF_TWIST` at `:41` is dead). |

---

## 3. Performance & Physics-Floor Scorecard (`1920×1080`, Apple M5 Metal `TIMESTAMP_QUERY`)

Host caveat: `aarch64-apple-darwin` Apple M5 IntegratedGpu (`2,073,600 px/frame`, `warmup_runs: 2`, `timed_runs: 10`); not discrete desktop GPU.

### Verified JSON Math & Speedup Chain (`gpu_holo_bench.json`)
- Resolution check: `1920 × 1080 = 2,073,600` (exact match).
- `mpix_per_s` check: every shader matches `(total_pixels / 1e6) / (p50_ms / 1000.0)` within `≤ 0.0050`.
- `grains_per_s` check: `1,678,908,709` vs `100,000 / 0.0596 ms = 1,677,852,349` (`0.063%` rounding diff); `64/64` spot checks exact (`max_rgb_lsb_err = 0`, `max_wet_lsb_err = 0`, `min_normal_dot = 1.000000`).
- Quantile & wall ordering: `min ≤ p50 ≤ p99` and `wall_p50 ≥ gpu_p50` hold on all 5 benchmarks.
- `crystal_holo3d` speedup chain:
  - `535.24 → 152.61 ms` = **`3.51×`** (`-71.49%`)
  - `152.61 → 110.11 ms` = **`1.39×`** (`-27.85%`)
  - `110.11 → 33.6398 ms` = **`3.27×`** (`-69.45%`)
  - **Total:** `535.24 → 33.6398 ms` = **`15.91×`** (`-93.72%`)
  - Combined `bake + trace`: `3.6493 + 33.6398 = 37.2891 ms` (`26.82 FPS`; trace-only `29.73 FPS`).

| Hot Path / Metric | `min` (ms) | `p50` (ms) | `p99` (ms) | `wall p50` (ms) | `p99/min` | Throughput | vs. 60 FPS (`16.67 ms`) | Gap / Caveat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `grist_pack_100k` | `0.0383` | `0.0596` | `0.0737` | `1.1784` | `1.92×` | `1.679B grains/s` | `0.004×` | `6.4 MB / 59.6 µs ≈ 107 GB/s` effective (near M5 bandwidth floor). |
| `weave_micro` | `1.0500` | `4.0134` | `5.7874` | `5.1601` | **`5.51×`** | `516.67 MPix/s` | `0.24×` | Well inside 60 FPS; high `p99/min` variance (`warmup_runs: 2`). |
| `pcb` | `12.9228` | `13.1757` | `13.5025` | `14.9409` | `1.04×` | `157.38 MPix/s` | `0.79×` | Tight, stable inside 60 FPS. |
| `crystal` | `5.5087` | `14.1114` | `18.2486` | `17.2441` | **`3.31×`** | `146.95 MPix/s` | `0.85×` | `p50` inside 60 FPS, `p99` spikes `1.09×` over `16.67 ms`; variance regressed vs W3 (`1.44× → 3.31×`, `G5`). |
| `crystal_holo3d` (Hi-Z trace) | `28.5852` | **`33.6398`** | `34.7912` | `35.0136` | `1.22×` | `61.64 MPix/s` | **`2.02×` OVER** | `holo3d_bake_ms = 3.6493 ms` (total `37.29 ms`, `2.24×` over 60 FPS, `1.12×` over 30 FPS). |

---

## 4. Prioritized Gap Queue (Directly Consumable by `maxvalue` & `kintsugi`)

`EV = (Impact * Unlock * Prob) / Cost` (each `1–5`). Sort descending by Severity then EV.

| ID | Class | Sev | Gap (with `file:line` / measured evidence) | Impact | Unlock | Prob | Cost | EV | Route | Exact Close Proof | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `G1` | `REALITY` | `P1` | Steep-cliff vertical banding & Teal ridge noise remain in `docs/maxvalue/holo-beyond-nanite/assets/gpu_crystal_holo3d_1080p.png`: `holo_wall_slope` (`src/shaders/crystal_holo3d.wgsl:250,583`) estimates cliff normals via mip-0 bilinear texel finite diffs instead of analytical surface normals, producing pixel-striped iridescent walls on Obsidian/Labradorite and scalloped cutout noise on Teal Mineral. (`HOLO_CLIFF_TWIST` at `:41` is also unused.) | 4 | 4 | 5 | 2 | **40.0** | `kintsugi` | Use analytical surface normal on `m.is_cliff` hits (remove dead `HOLO_CLIFF_TWIST`), re-run `gpu_holo_bench`, visually inspect clean steep walls & Teal ridges at 1080p. | `OPEN` |
| `G2` | `REALITY` | `P1` | Macro visual artifacts directly visible in `docs/amok/sem-micro-holo/assets/terrain_micro_sheet.png`: `CrackedPlaya` `0.12 M MACRO` shows sharp triangular Voronoi-bisector seam spikes / dark wedge pinch at crack junctions; `FissuredBasalt` `0.12 M MACRO` & `0.50 M MID` show soft square bilinear `vnoise2` pillows on flat shelves. | 4 | 4 | 4 | 2 | **32.0** | `kintsugi` | Smooth/clamp secondary crack blend at primary triple junctions (`CrackedPlaya`) and swap high-freq `vnoise2` lattice noise for rotated/gradient micro-noise (`FissuredBasalt`); re-capture `terrain_micro_sheet.png` and verify clean `0.12 M` macro panels. | `OPEN` |
| `G4` | `PARITY` | `P2` | Rust↔WGSL edge-case drift in `src/shaders/terrain_micro.wgsl`: `\|p\| > 1e5` collapses to `0.0` (`:676-677`) vs wrapping in `src/terrain_micro.rs:174-184`; `wind_angle_rad` unsanitized (`:648`); `clamp(NaN, ...)` backend-dependent (`:646-652`); `px = 0.0` snaps to far-field flat `1e6` (`terrain_micro.rs:968`, `terrain_micro.wgsl:654`) unlike `crystal`/`pcb`/`weave_micro`. | 3 | 3 | 5 | 1 | **45.0** | `kintsugi` | Mirror `sanitize_coord` wrap & finite guards in `terrain_micro.wgsl`, align `px <= 0.0` convention (or document explicitly), add regression assertions in `tests/terrain_micro.rs`. | `OPEN` |
| `G5` | `PERF_FLOOR` | `P2` | High GPU timing variance (`crystal` `p99/min = 3.31×`, `weave_micro` `p99/min = 5.51×` with `warmup_runs: 2` in `gpu_holo_bench.json`) and stale `docs/maxvalue/holo-beyond-nanite/VALUE_LEDGER.md` (still cites W3 `15.42 ms` / `110.11 ms` instead of W4 `14.11 ms` / `33.64 ms`). | 3 | 3 | 5 | 1 | **45.0** | `kintsugi` | Increase `warmup_runs` (e.g. `8`), re-run `gpu_holo_bench` expecting `p99/min < 1.5×`, and sync `VALUE_LEDGER.md` to W4 numbers. | `OPEN` |
| `G3` | `REALITY` | `P2` | `terrain_micro.wgsl` is omitted from `tests/wgsl_validate.rs::required` (only checked inside `tests/terrain_micro.rs::naga_validates_terrain_micro_wgsl`). | 2 | 4 | 5 | 1 | **40.0** | `kintsugi` | Add `("terrain_micro.wgsl", mapsynth::terrain_micro::TERRAIN_MICRO_WGSL)` (wrapped entry point) to `tests/wgsl_validate.rs::required`; `cargo test --features gpu --test wgsl_validate` stays exit `0`. | `OPEN` |
| `G7` | `PARITY` | `P2` | `terrain_micro` is not yet wired into `src/holo_fit.rs` or `src/bin/mapsynth.rs` CLI (`mapsynth holo-*`), so real CC0 Poly Haven scans (`sand_01`, `dark_rock`) still fit only against isotropic `CrystalKind`. | 5 | 4 | 4 | 3 | **26.7** | `amok` | Add `fit_terrain_micro` + `mapsynth holo-terrain` / `--kind terrain` CLI wiring and re-fit `sand_01.mstat` + `dark_rock.mstat`. | `OPEN` |
| `G8` | `MAX_POTENTIAL` | `P2` | `crystal_holo3d.wgsl` (`33.64 ms` trace, `37.29 ms` bake+trace @ 1080p Apple M5) remains `2.02×` over 60 FPS (`16.67 ms`) — still blocks live 60 FPS holographic grazing worlds. | 5 | 5 | 3 | 3 | **25.0** | `moonshot` | Tighten mip-0 empty-space/bevel culling and half-res shadow Hi-Z (or 2×2 coarse visibility pre-pass) to hit `< 16.6 ms` trace-only (`≥ 60 FPS`) @ 1080p on Apple M5 Metal. | `OPEN` |
| `G6` | `REALITY` | `P2` | Minor `scripts/distill_datasets.py` helper edge cases: `_compute_slope_moments` returns `NaN` if called directly on non-finite arrays (`compute_micro_stats` sanitizes before calling); `detect_srgb_normal` treats `> 1.0` unsigned floats (e.g. `1.5`) as sRGB and clamps them. | 2 | 2 | 5 | 1 | **20.0** | `kintsugi` | Guard non-finite elements in `_compute_slope_moments` and flag `max(r,g,b) > 1.0` as non-sRGB/out-of-range in `detect_srgb_normal`; add unittest cases in `scripts/test_distill_datasets.py`. | `OPEN` |

---

## 5. Intentional Divergences (`SKIP_OBLIGATION` — Moats, Not Gaps)

| Incumbent Obligation Skipped | Why It Traps the Reference | Our Asymmetric Alternative |
| --- | --- | --- |
| Zero `pow()` textual ban inside `crystal_holo3d.wgsl` | Blindly banning guarded `pow(max(x, 1e-5), e)` (`holo_pow_pos`) forces multi-term polynomial approximations for fractional exponents (`0.55`, `0.95`, `1.85`) | Keep `holo_pow_pos` with explicit `max(x, 1.0e-5)` guard (`terrain_micro.wgsl` and `grist_crystal_draw.wgsl` remain 100% `pow()`-free). |

---

## 6. Unverified / Blocked Checks

| Check | Why Blocked | Exact Command to Run Later |
| --- | --- | --- |
| Live GPU re-run of `examples/gpu_holo_bench.rs` | Read-only audit wave; verified JSON math & rendered PNGs directly instead of overwriting bench artifacts | `CARGO_TARGET_DIR=/tmp/amok-w4-audit cargo run --release --features gpu --example gpu_holo_bench` |
| Discrete desktop GPU (CUDA/Vulkan/DX12) & WebGPU timing | Audit host is `aarch64-apple-darwin` Apple M5 Metal only | Run `gpu_holo_bench` on Linux Vulkan / Windows DX12 target |
| Cross-repo `fp-engine` / `mapsynth` pin bump | `fp-engine` contains unrelated pre-existing WIP; push/merge requires Andreas | After human merge of `amok/sem-micro-holo` |
