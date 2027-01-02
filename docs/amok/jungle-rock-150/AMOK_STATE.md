# AMOK State: `jungle-rock-150`

- **Worktree:** `/Users/xmacbookm5/Projects/mapsynth-jungle-amok` (`gemini/jungle-rock-moonshot`, off `origin/main` @ `4b2b402`)
- **Status:** COMPLETE (**`0 open P0 / 0 open P1`**)
- **Headline Result (Apple M5 Metal, `1280×720`, `4` warmup / `16` timed):**
  - **`material_texture_bytes = 0 B`** (zero sampled atlases/textures; infinite macro zoom!)
  - **`frame_p50 = 14.123 ms` (`70.8 FPS`, `min = 12.137 ms`, `p99 = 17.972 ms`)** — **`2.88×` faster** than pre-optimization Kintsugi pass (`40.686 ms`)!
  - **`gpu_bytes = 1,003,416 B` (`0.96 MiB`)** total geometry + instance + uniform VRAM!
  - **`wet_darken_pct = 28.82%`** (rock-only linear luminance, `wet=0.0` vs `wet=1.0`)!
  - **Scene:** `38,400` rock tris + `667` vine nodes (`8,076` smooth welded tris) + `548` analytic cards (`59 LeafA`, `387 LeafB`, `72 Flower`, `30 MossTuft`) + `273` `32 B` `Grist` epiphytes (`8,736 B`).

## Slices
| ID | Title | Wave | Owned Paths | Status | Verifier |
| --- | --- | --- | --- | --- | --- |
| S0 | Spine, ecosystem map, worktree | 0 | `docs/amok/jungle-rock-150/*` | done | clean worktree |
| S1 | `WB-1` Analytic `Leaf A/B/Flower/MossTuft` | 1+3 | `src/jungle_flora.{rs,wgsl}` | done | `8/8` tests + `naga` |
| S2 | `WB-3 + WB-5` Height-Softened Rock + Runoff | 1+3 | `src/jungle_rock.{rs,wgsl}` | done | `6/6` tests + `naga` |
| S3 | `WB-2 + WB-4` Crevice-Seeking 3D Vines + Epiphytes | 1+3 | `src/jungle_vines.rs` | done | `8/8` tests + `672k` tri stress |
| S4 | Live Metal proof (`jungle_rock_live.rs`) + `wgsl_validate` | 2+3 | `examples/jungle_rock_live.rs`, `tests/wgsl_validate.rs` | done | `21/21` lib + `7/7` `naga` + 4 PNGs |
| S5 | Fresh Zero-Trust `GAP_AUDITOR` + Kintsugi closure | 3 | `GAP_LEDGER.md` | done | **`0 open P0 / 0 open P1`** |
| S6 | Standalone `review.html` + PR + cleanup | 4 | `docs/amok/jungle-rock-150/{review.html,assets/*}` | in_progress | PR open & clean |
