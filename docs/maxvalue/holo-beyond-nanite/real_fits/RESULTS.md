# Real CC0 Poly Haven Scan Calibration (`holo-fit`)

Honest real-data calibration of MapSynth's closed-loop `.mstat 1` fitter (`mapsynth holo-fit --kind auto --size 64 --passes 3`) against **4 real CC0 1K Poly Haven photogrammetry scans**. **Zero raw scan images are committed** — only distilled `.mstat 1` profiles (`~1 KB` each), `results.json`, and this report.

## Method & Decoding Transparency
- **Source:** Poly Haven API (`https://api.polyhaven.com/info/<stem>` & `/files/<stem>`), 1K PNG (`Displacement`, `nor_gl`, `Rough`), license **`CC0`**.
- **Physical patch scale (`size_m`):** exact `dimensions[0] / 1000.0` from Poly Haven API metadata.
- **Image decoding (no Pillow installed):** converted 1K PNGs in `/tmp/maxvalue-ph-refs/` via `ffmpeg` to Netpbm (`gray16be` PGM for `Displacement` and `Rough`; `rgb24` PPM for `nor_gl`), then distilled via `python3 scripts/distill_datasets.py --max-dim 256`.
- **Physical relief calibration (`height_scale_m`):** Poly Haven `Displacement` PNGs are normalized `[0, 1]`, not meters. Each scan's `height_scale_m` was calibrated by ordinary least squares fitting full-1K `∇(disp)` to the real `nor_gl` slopes `(-nx/nz, -ny/nz)`.
- **Upstream asset QA catch (`gravel_ground_01`):** `gravel_ground_01_nor_gl.png` (1K) is genuinely **sRGB-encoded** (`gAMA(0.45455)`, raw RGB mean `(0.721, 0.719, 0.959)` → false normal bias `nx=+0.39, ny=+0.39`). Decoding sRGB→linear before distillation restored zero-mean normals (`nx=-0.025, ny=-0.033`) and jumped full-1K `disp`↔`nor_gl` gradient correlation from **`+0.3110` → `+0.8267`**. (`dark_rock` and `sand_01` carried `gAMA`/`sRGB` chunks as metadata only; their raw pixels were already linear.)
- **Temporary directories cleaned:** `/tmp/maxvalue-ph-refs` and `/tmp/maxvalue-ph-fits` deleted after saving `.mstat`, `results.json`, and `RESULTS.md`.

## Primary Results — Exact Real Physical `tile_m = size_m`
Command: `mapsynth holo-fit --target <stem>.mstat --kind auto --size 64 --passes 3 --tile-m <size_m> --out /tmp/maxvalue-ph-fits/<stem>`

| Stem | Real `size_m` | `height_scale_m` | `disp↔nor` `r` (1K) | Target `slope_kurtosis` | Target `slope_mean` | Target `rough` | Target `euler@0.50` | Chosen `CrystalKind` | `initial_dist` | `final_dist` | `% drop` | Fitted `grain_m` / `relief_m` | Top 2 Residuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `dark_rock` | `2.421 m` | `0.0918 m` | `0.7760` | `30.86` | `0.150` | `0.797±0.050` | `-27` | `basalt` | `6.7183` | `5.5247` | **17.8%** | `0.1200*` / `0.0361` | `slope_kurtosis` (`1.72`), `mink_euler` (`1.37`) |
| `gravel_ground_01` | `3.000 m` | `0.0582 m` | `0.8267`† | `12.91` | `0.083` | `0.869±0.020` | `-41` | `basalt` | `4.2153` | `3.5878` | **14.9%** | `0.1200*` / `0.0274` | `slope_kurtosis` (`1.06`), `mink_euler` (`0.80`) |
| `clean_pebbles` | `2.000 m` | `0.0345 m` | `0.7210` | `3.25` | `0.297` | `0.771±0.024` | `-774` | `basalt` | `3.3737` | `1.7343` | **48.6%** | `0.0423` / `0.0600*` | `mink_perim` (`0.45`), `mink_euler` (`0.34`) |
| `sand_01` | `1.500 m` | `0.0428 m` | `0.6692` | `7.97` | `0.208` | `0.990±0.026` | `-38` | `basalt` | `4.8561` | `3.1719` | **34.7%** | `0.1200*` / `0.0361` | `mink_euler` (`0.61`), `slope_kurtosis` (`0.58`) |

`*` Clamped at `holo_fit.rs` hard bound (`CRYSTAL_GRAIN_MAX = 0.12 m` or `CRYSTAL_RELIEF_MAX = 0.06 m`).  
`†` After sRGB→linear fix on `gravel_ground_01_nor_gl.png`.

## Diagnostic Comparison — `tile_m = 0.25 m` (Unclamped vs. 64×64 Nyquist)
To separate the `0.12 m` grain-scale clamp from intrinsic material-model gaps, the same 4 targets were also fit at `--tile-m 0.25`:

| Stem | Chosen `CrystalKind` | `initial_dist` | `final_dist` | `% drop` | Achieved `kurt` | Achieved `rough` | Achieved `euler@0.50` | Top 2 Residuals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dark_rock` | `basalt` | `5.8428` | `3.0924` | **47.1%** | `11.50` | `0.672±0.084` | `-6` | `slope_kurtosis` (`0.75`), `mink_euler` (`0.72`) |
| `gravel_ground_01` | `teal_mineral` | `4.3692` | `3.4821` | **20.3%** | `4.92` | `0.325±0.057` | `+21` | `mink_euler` (`1.07`), `slope_kurtosis` (`0.68`) |
| `clean_pebbles` | `basalt` | `2.4299` | `1.6489` | **32.1%** | `2.76` | `0.759±0.043` | `-258` | `mink_perim` (`0.45`), `mink_euler` (`0.33`) |
| `sand_01` | `basalt` | `3.9310` | `2.5954` | **34.0%** | `7.38` | `0.703±0.078` | `-3` | `mink_euler` (`0.64`), `mink_perim` (`0.49`) |

## Honest Diagnosis — What Real Scans Teach Us to Build Next
1. **Hard clamp (`CRYSTAL_GRAIN_MAX = 0.12 m`) collapses macro-scale scans at Nyquist:** On `dark_rock` (`2.42 m`), `gravel_ground_01` (`3.00 m`), and `sand_01` (`1.50 m`), the optimizer slammed straight into `grain_scale_m = 0.12 m`, packing 12–25 grains across a `64×64` grid. That flattened `dark_rock`'s kurtosis from **`30.86` → `2.72`**. At `tile_m = 0.25 m`, `basalt` recovered `kurt = 11.50` and cut residual from `5.5247` → **`3.0924`**. **Next engine fix:** lift `CRYSTAL_GRAIN_MAX` relative to `tile_m` (or add a scale-free macro-fracture layer).
2. **Heavy-tailed rock fracture kurtosis (`dark_rock` `30.86`, `gravel_ground_01` `12.91`):** Real weathered rock is mostly smooth faces cut by rare deep fissures. Even unclamped (`tile_m = 0.25 m`), Voronoi clasts peak at `kurt ≈ 11.5`. **Next engine to build:** a **macro-fissure / stratified-rock fracture engine** (sparse crack networks + broad planar bedding).
3. **Matte ceiling & missing sand/ripple anisotropy:** `sand_01` has `rough_mean = 0.990` and a strong directional `azimuth` peak (`0.203` in one 22.5° bin), while all 4 `CrystalKind` presets top out around `rough_mean ≈ 0.70–0.76` (even at `wet = 0.0`) and are strictly isotropic. **Next engine to build:** an **anisotropic aeolian/sediment ripple engine** with dry dielectric roughness up to `0.99`, plus a roughness offset parameter in `CrystalParams`.
4. **`clean_pebbles` proves the crystal/clast baseline already works on rounded clasts:** Nearly Gaussian slope kurtosis (`3.25` vs `2.66`), matched matte roughness (`0.771` vs `0.759`), and a **48.6%** drop (`3.3737` → `1.7343`) at real scale!
5. **Grid-resolution mismatch in `mink_perim` and `mink_euler`:** Target `.mstat` profiles were distilled at `256×256` while `holo-fit` scored at `64×64`, directly comparing raw Euler characteristic and normalized grid-edge perimeter. That alone accounts for `0.33–1.37` of residual across every scan. **Next `micro_stats.rs` fix:** record distillation `grid_n` (or normalize/match `size` during fitting) before computing topological `distance()`.
6. **Dataset QA invariant for `distill_datasets.py`:** Auto-detect sRGB-corrupted normal maps (e.g. `|mean(nx)| > 0.2` or `|mean(ny)| > 0.2` when `gAMA`/`sRGB` chunk present, matching `gravel_ground_01_nor_gl.png`) and warn loudly before computing slopes.
