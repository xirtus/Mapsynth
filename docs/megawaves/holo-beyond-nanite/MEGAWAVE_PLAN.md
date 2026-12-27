# MEGAWAVE PLAN: `holo-beyond-nanite`

- **Target:** `xirtus/mapsynth` (`amok/sem-micro-holo` in `/Users/xmacbookm5/Projects/mapsynth-amok`) + ecosystem hooks into `Iguazu::Grist` (`xirtus/iguazu`) and `Tessera` (`xirtus/tessera` / `micromesh`).
- **Date:** 2026-12-26 | **Mode:** Chained (`/megawave → /maxvalue → /amok → /gaps-auditor → /kintsugi → /moonshot → /cynic → /comms`).

## Stage 1: `REALITY_ANCHOR`
- **Shipped baseline (just verified):**
  - `src/holo.rs`, `src/micro_stats.rs` (10/10 PASS), `src/crystal.rs` + `crystal.wgsl` (6/6 PASS), `src/pcb.rs` + `pcb.wgsl` (8/8 PASS), `src/weave_micro.rs` + `weave_micro.wgsl` (8/8 PASS), `scripts/distill_datasets.py` + `docs/DATASETS.md` (12/12 PASS, incl. `gokayfem/glsl-studies` MIT).
  - Real `holo_bridge_proof` telemetry: `crystal_obsidian` kurtosis **15.00** (5.7× vs `smooth_sine` 2.63), `pcb_emerald_enig` **111.39** (42.4×), `Tessera` RTIN **2.24×–2.92×** triangle reduction (≤58v/64t meshlets).
  - Open gap from prior ledger: **`G11`** (no in-repo `#[cfg(feature = "gpu")]` `naga` WGSL validation gate).
- **Repetition & Toil Radar (what we must turn into a factory):**
  1. Hand-tuning `CrystalParams` / `PcbParams` / `WeaveParams` by eye instead of fitting directly to `.mstat 1` targets.
  2. Validating WGSL shaders with ad-hoc `/tmp` probes instead of a permanent `cargo test --features gpu --test wgsl_validate` gate.
  3. Re-implementing thin-film iridescence, Schlick Fresnel, and subsurface scattering separately per shader instead of one shared `optics.rs` + `optics.wgsl`.
  4. Hand-assembling JSON descriptors and example scripts instead of first-class `mapsynth holo-*` CLI commands.

## Stage 2: `HORIZON_24x7` (Concrete 12-Month Peak of a 24/7 Multi-Agent Fleet)
1. **End-State Capabilities (Measurable):**
   - **Zero-byte-bloat universal materials:** Every surface in a game world ships as `< 1 KB` of parametric math + `.mstat 1` fit curves — infinite zoom from `100 m` down to `10 µm` (SEM-scale cleavage, 35 µm PCB copper/FR-4 weave, S/Z-twist 3-ply wool, silicon wafer diffraction).
   - **True grazing-angle holography without triangles:** Bounded SDF parallax ray-marching + horizon self-shadowing + thin-film interference (`Labradorite`, `Bismuth`, oiled obsidian, silicon die) + subsurface edge scattering (`TealMineral`, wool fibers).
   - **Closed-loop dataset distillation factory:** Any CC0/CC-BY scan from `gvecchio/MatSynth`, `ambientCG`, `Digital Rocks Portal`, `cigRockSEM`, `Cornell ctcloth`, or `DeepPCB` automatically distills → `.mstat 1` → coordinate-search fitted preset in seconds with zero raw image bloat.
   - **Live `Iguazu::Grist` grain rendering:** Clumps explode into up to 1,024 faceted cleavage crystals with per-grain thin-film glint, wet darkening, and exact 32-byte `GRIST_ATTRIBUTES` layout parity.
   - **Head-to-head Nanite/Niagara receipt:** Repeatable `--release` benchmark comparing dense triangles vs `Tessera` RTIN meshlets vs `MapSynth` pure-math + `Grist` on bytes, CPU/GPU ms, zoom depth, and mutability.
2. **Self-Built Factory (Meta-Leverage):** `holo_fit.rs` (closed-loop fitter) + `wgsl_validate.rs` (`naga` CI wall) + `mapsynth holo-*` CLI subcommands.
3. **Stack Sovereignty:** Zero neural-weight bloat, zero Megascans lock-in, zero external runtime dependencies beyond `image` (and optional `wgpu`/`bytemuck` under `gpu`). All pure `MPL-2.0`.

## Stage 3: `TIME_COMPRESSION` (`Leverage = Impact × Ecosystem_Multiplier / Serial_Spine_Cost`)
| Bucket | Item | Target | Leverage |
| --- | --- | --- | --- |
| **NOW** | Shared optical kernel (`optics.rs` + `optics.wgsl`: thin-film Airy RGB, Schlick Fresnel, GGX micro-glint, subsurface wrap) | Reused by crystal/PCB/weave/snow | Very High |
| **NOW** | True grazing-angle SDF parallax + horizon self-shadow + thin-film/SSS visual proof (`examples/crystal_holo3d.rs`) | Side-by-side 15° grazing comparison PNG | Very High |
| **NOW** | Closed-loop `.mstat 1` automatic fitter (`holo_fit.rs` + `tests/holo_fit.rs`) | **Factory Asset**: >50% distance drop on mismatched targets | Very High |
| **NOW** | Real `Iguazu::Grist` 32-byte grain packer + `grist_crystal_draw.wgsl` + permanent `naga` WGSL CI test (`wgsl_validate.rs`) | Closes `G11` permanently + real 100k-grain bench | Very High |
| **NOW** | `mapsynth holo-*` CLI (`holo-stats`, `holo-fit`, `holo-crystal`, `holo-pcb`, `holo-weave`) + `nanite_vs_holo_bench.rs` | Unified UX + repeatable `--release` receipt | High |
| **NEXT_WAVE** | Live `foreplay-iguazu` / `foreplay-render` `HardwareCompressedVisBufRenderer` integration PR (once `fp-engine` WIP settles) | Live 120 FPS interactive frame | High |
| **NEXT_WAVE** | Bulk offline distillation of 50+ CC0 samples from `gvecchio/MatSynth`, `Digital Rocks Portal`, `Cornell ctcloth` | Published calibrated preset pack | High |
| **TRUE_LONG_POLE** | Real-world Windows UE5 Nanite+Niagara vs Foreplay head-to-head oracle run on identical hardware/GPU | Hardware/external — Today Probe: `nanite_vs_holo_bench.rs` | Medium |

## Stage 4: `PREMORTEM` + `FLYWHEEL_MANDATE`
1. **Risk: `grist_crystal_draw.wgsl` drifts from `foreplay-iguazu`'s exact `GRIST_ATTRIBUTES`.** *Tripwire:* Hardcode exact `@location(0) vec4f`, `@location(1) vec4u`, 32-byte `#[repr(C)]` `GristGrainPacked` layout with static size assertion and validate via `wgpu::naga`.
2. **Risk: `holo_fit` coordinate search is slow or non-deterministic.** *Tripwire:* Fixed seed, coarse `64×64` evaluation budget during search, final check at `128×128`, wall-clock `< 3s` in `--release` and deterministic across runs.
3. **Risk: Grazing ray-march introduces NaN/infinite loops or dark acne.** *Tripwire:* Bounded fixed step count (≤24 steps + 4 binary-refine steps), explicit `px` & `view_dir.z.max(0.08)` floor, fuzz test with grazing 2° / NaN / Inf views.
4. **Risk: Clobbering `fp-engine` active WIP or adding Cargo bloat.** *Tripwire:* Work strictly in `/Users/xmacbookm5/Projects/mapsynth-amok`; zero new Cargo deps (`Cargo.toml` / `Cargo.lock` untouched!).
- **`FLYWHEEL_MANDATE`:** Ships **`holo_fit.rs`** + **`mapsynth holo-*` CLI** + **permanent `wgsl_validate.rs` (`naga`) test** so every future material engine gets fitted and shader-validated automatically.

## Stage 5: `WAVE_HANDOFF` (Slice DAG → Parallel `amok`)
- **Wave 0 (`S0`):** `src/lib.rs` exports + doc headers for `optics`, `holo_fit`, `grist_bridge` (coordinator).
- **Wave 1 (5 strictly disjoint parallel slices):**
  - `M1`: `src/optics.rs`, `src/shaders/optics.wgsl`, `tests/optics.rs`
  - `M2`: `src/holo_fit.rs`, `tests/holo_fit.rs`
  - `M3`: `src/grist_bridge.rs`, `src/shaders/grist_crystal_draw.wgsl`, `tests/wgsl_validate.rs`
  - `M4`: `examples/crystal_holo3d.rs` (true 15° grazing SDF ray-march + horizon self-shadow + Labradorite/Bismuth thin-film + TealMineral SSS proof PNG)
  - `M5`: `examples/nanite_vs_holo_bench.rs` + `src/bin/mapsynth.rs` (`holo-*` CLI commands)
- **Wave 2:** Fresh zero-history `/gaps-auditor` (4 classes: `REALITY`, `PARITY`, `PERF_FLOOR`, `MAX_POTENTIAL`).
- **Wave 3:** `/kintsugi` + `/moonshot` gold repair on top cracks/bottlenecks (with 7-line `KINTSUGI_RECEIPT`s).
- **Wave 4:** `/cynic` 8-lens trial + `/maxvalue` re-score + `/comms` `#980` envelope report + updated `review.html`.
