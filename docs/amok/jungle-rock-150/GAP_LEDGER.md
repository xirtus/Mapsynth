# GAP Ledger — `jungle-rock-150` (`gemini/jungle-rock-moonshot` vs `4b2b402`)

**Auditor:** Fresh zero-shared-history `GAP_AUDITOR`
**Scope:** `src/jungle_flora.rs`, `src/shaders/jungle_flora.wgsl`, `src/jungle_rock.rs`, `src/shaders/jungle_rock.wgsl`, `src/jungle_vines.rs`, `examples/jungle_rock_live.rs`, `docs/design/jungle-rock-live/*`, `tests/wgsl_validate.rs`, `src/lib.rs`
**Mode:** Read-only code & visual audit (no source edits, no `cargo build/test` executed)
**Verdict:** **PASS — `0 open P0`, `0 open P1`** (`1 P0 + 5 P1 + 4 P2` closed & verified on Apple M5 Metal; `2 P2` polish items logged in `PARKING_LOT.md`).

### Post-Fix Closure Summary (Verified in `task-1253`)
- **`P0-1` CLOSED:** `examples/jungle_rock_live.rs` now samples `eval_jungle_rock([x - CLIFF_W * 0.5, y - CLIFF_H * 0.5], ...)` so every vine, leaf, flower, moss tuft, and `32 B` `Grist` bud snaps directly onto the real rock cracks/ledges.
- **`P1-1` CLOSED:** Fixed `LeafB` cordate heart basal sinus cutout in `src/jungle_flora.{rs,wgsl}`; verified `y_at_x0 > y_at_lobe + 0.12` across all 4 variants (`leaf_b_has_cordate_basal_notch_below_sinus`).
- **`P1-2` CLOSED:** Replaced `vor_f1 * 62.0` bubble-wrap moss bump & `vor_f1 * 18.0` clump mask with warped anisotropic fBM velvet fuzz in `src/jungle_rock.{rs,wgsl}`, and softened `MossTuft` into an asymmetric bryophyte fuzz cushion (`min_edge_nz = 0.9999`).
- **`P1-3` CLOSED:** `build_vine_tube_mesh` now emits parallel-transport welded continuous chains, smooth UV-seam normals, and tapered closed CCW apex tips; darkened vine bark to wet jungle umber; guarded `CARD_MOSS_TUFT` to `hanging <= 0.12` (`8/8` tests, `672,948` tris stress-tested, `0` inverted).
- **`P1-4` CLOSED:** Restored `1.0×` natural epiphyte scale, matched `grist_ubuf` sun color to `sun_col`, separated `MossTuft` (`z+0.004`) vs `LeafB` (`z+0.016`) offsets, skipped moss cards on hanging tendrils. (Per-variant curved card meshes deferred in `PARKING_LOT.md`.)
- **`P1-5` CLOSED:** Renamed `texture_bytes` → `material_texture_bytes: 0` with `material_texture_note`; `wet_darken_pct: 28.82%` now measures rock-only linear-decoded luminance (`lum_dry = 0.14442 → lum_wet = 0.10279`) with inline `wet_measure_note`.
- **`P2-1` CLOSED:** `F2-Rock` cut `vnoise` `~5–6×` (`498 → ~78–100`) & `voronoi` `~2×`, gated moss bump `< 0.02`, and `F1-Flora` added transparent early-out → **`frame_p50`: `40.686 → 14.123 ms` (`2.88×` faster, `70.8 FPS`, `min = 12.137 ms`)**.
- **`P2-2` CLOSED:** Replaced `pow(..., 64.0)` with explicit multiplications in `ROCK_SHADE_WGSL`.
- **`P2-4` (partial) CLOSED:** Raised wet rock roughness floor `0.10 → 0.14`.
- **`P2-6` CLOSED:** Updated `AMOK_STATE.md` to final verified state.
- **Verification:** `cargo test --release --features gpu --lib jungle`: **21/21 PASS (`0.01s`)** · `tests/wgsl_validate.rs` (strict `naga`): **7/7 PASS (`0.03s`)** · `jungle_rock_live`: **PASS (`0.96 MiB`, `material_texture_bytes = 0 B`, `14.123 ms` p50, `-28.82%` wet darken)**.

---

## Summary Table

| ID | Severity | Area | Title |
| --- | --- | --- | --- |
| P0-1 | **P0** | `examples/jungle_rock_live.rs` | Coordinate frame mismatch between rock field (`[-1.3..1.3]`) and `grow_jungle_vines` (`[0..2.6]`) — vines, leaves, flowers, and epiphytes sit on the WRONG rock terrain |
| P1-1 | **P1** | `jungle_flora.{rs,wgsl}` | `LeafB` basal heart notch sign inversion (`y_eff = p.y + notch`) turns every cordate leaf into a rotated diamond/rhombus |
| P1-2 | **P1** | `jungle_rock.{rs,wgsl}`, `jungle_flora.{rs,wgsl}` | Regular `vor_f1` rock moss & 12-lobe `MossTuft` read as green polygonal bubble-wrap / grape clusters in `macro_zoom.png` |
| P1-3 | **P1** | `jungle_vines.rs`, `examples/jungle_rock_live.rs` | Unwelded per-edge vine cylinders create dark bamboo-joint kinks, blunt open hollow tips, and pale khaki bark ignoring rock AO |
| P1-4 | **P1** | `examples/jungle_rock_live.rs`, `jungle_vines.rs` | Hardcoded `variant = 0` curved card mesh, leaf/moss/vine clipping, unaligned petiole origin, mismatched `grist_ubuf` sun color & `1.65x` sticker-like epiphyte |
| P1-5 | **P1** | `examples/jungle_rock_live.rs`, `receipt.json` | `wet_darken_pct: 14.41%` averages raw sRGB post-ACES frame bytes (including foliage/sky/specular spikes); `texture_bytes: 0` is hardcoded literal |
| P2-1 | **P2** | `jungle_rock.wgsl`, `jungle_flora.wgsl` | `frame_p50` jumped `17.86 ms → 40.69 ms` (`p99 = 65.77 ms`): 11x `jr_eval_base_fields` / px + unconditional moss micro-bump + no transparent early-out in `jf_eval_flora` |
| P2-2 | **P2** | `examples/jungle_rock_live.rs` | `pow(max(dot(h, n), 0.0), 64.0)` in `ROCK_SHADE_WGSL` violates repo's explicit-multiply convention |
| P2-3 | **P2** | `examples/jungle_rock_live.rs` | Dead `CardInstGpu.tangent_var.w` field with inaccurate comment (`"variant+kind packed"`); unused `SceneUniform.rock_u.z` (`draw_flags`) |
| P2-4 | **P2** | `jungle_rock.{rs,wgsl}`, `examples/jungle_rock_live.rs` | Wet slate macro close-up reads slightly glossy/smooth-plastic (`rough` floor `0.10`, max freq `74 m⁻¹`); hard `alpha < 0.35` cutout |
| P2-5 | **P2** | `jungle_rock.wgsl`, `jungle_flora.wgsl`, `jungle_vines.rs` | Minor parity/documentation notes (`jr_is_finite` `v == v`, `safe_px` `1e30` cap, `vine_nodes` 576 vs 1500 cap, `cull_mode: None`) |
| P2-6 | **P2** | `AMOK_STATE.md` | Slice status table stale (`S1–S4` still `in_progress`/`pending` while proof artifacts exist) |

---

## P0 — Blockers

### P0-1: Non-periodic coordinate frame mismatch between rock rendering and vine/flora/epiphyte growth
- **Where:** `examples/jungle_rock_live.rs:607`, `:664–680`, `:698`, `:708`
- **Root cause:**
  - `build_rock_grid()` puts vertex `cliff_xy` in centered space `[-CLIFF_W/2, +CLIFF_W/2] × [-CLIFF_H/2, +CLIFF_H/2]` (`[-1.3, +1.3] × [-0.975, +0.975]`). Both `vs_rock` and `fs_rock` evaluate `jr_eval_base_height` / `jr_eval_jungle_rock` directly at `cliff_xy`.
  - `grow_jungle_vines()` samples `eval_jungle_rock([x, y], 0.008, &rock_params)` in `[0, CLIFF_W] × [0, CLIFF_H]` (`[0, 2.6] × [0, 1.95]`), and only *after* growth does `jungle_rock_live.rs` subtract `CLIFF_W * 0.5, CLIFF_H * 0.5` from `vine_mesh.pos`, `CardAnchor.pos`, and `EpiphyteGrain.at_radius`.
  - `eval_jungle_rock` is **not periodic** over `2.6 × 1.95`. Every vine, leaf, flower, moss tuft, and `Grist` epiphyte therefore sampled height, normal, `crevice_ao`, and `moisture` from a **completely different patch of cliff** (`Δ = (+1.3, +0.975) m`) than the mesh it is rendered on.
- **Visual proof:**
  - `docs/design/jungle-rock-live/jungle_rock_sequence_strip.png` tile `5. + 3D VINES`: vines march straight across exposed pale rock slabs and cut cleanly across deep diagonal fissures instead of hugging them.
  - `docs/design/jungle-rock-live/jungle_rock_hero.png`: red flowers, an orange crystal chip, and a green leaf float visibly detached in mid-air over shadowed cracks (upper-right-center & mid-right), while vine bases stab out of solid rock ridges.
- **Fix:** Sample `eval_jungle_rock([x - CLIFF_W * 0.5, y - CLIFF_H * 0.5], 0.008, &rock_params)` inside the `grow_jungle_vines` closure (so growth happens in the exact same coordinate frame as `vs_rock`/`fs_rock`), and add a live sanity check asserting vine hugging nodes satisfy `|z_vine - jr_eval_base_height(xy_vine)| < 0.03`.

---

## P1 — Real Gaps, Visual Defects & Honesty Issues

### P1-1: `LeafB` basal heart notch sign inversion produces diamond/rhombus leaves
- **Where:** `src/jungle_flora.rs` (`eval_leaf_b`, `y_eff = p[1] + notch`) & `src/shaders/jungle_flora.wgsl:378` (`let y_eff = p.y + notch;`)
- **Proof (verified numerically, variant 0 without warp/rot):**
  - Current (`+ notch`): `x=0.0 → y ∈ [-0.75, +0.76]` (base protrudes downward to a sharp diamond point), `x=0.25 → y ∈ [-0.52, +0.48]`, `x=0.45 → y ∈ [-0.34, +0.27]`.
  - Fixed (`- notch`): `x=0.0 → y ∈ [-0.13, +0.76]` (indented upward heart notch), `x=0.25 → y ∈ [-0.25, +0.48]`, `x=0.45 → y ∈ [-0.31, +0.27]` (broad rounded basal shoulders dipping below the center).
- **Visual proof:** In `jungle_rock_hero.png` and `jungle_rock_wet_ab.png`, all 344 `LeafB` instances read as sharp green rotated diamonds/kites with no cordate notch.
- **Why tests missed it:** `jungle_flora` unit tests only check coverage count, empty corners, and variant hash difference — no test verifies basal notch concavity (`alpha(0, -0.35) < 0.1` while flanking lobes at `(±0.32, -0.28)` have `alpha > 0.5`).
- **Fix:** Flip to `y_eff = p.y - notch` in both Rust and WGSL (tuning basal offset/notch amplitude so the cordate lobes stay full and rounded) and add a basal-notch shape assertion to `src/jungle_flora.rs` tests.

### P1-2: Regular `vor_f1` rock moss & 12-lobe `MossTuft` read as green pebbles / bubble-wrap
- **Where:**
  - `src/jungle_rock.rs` & `src/shaders/jungle_rock.wgsl:545–560, 610–617` (`mc_c = 1.0 - vor_f1(p * 62.0, ..., 0.92)`, `m_amp = 0.016`, `clump_ao = 0.62 + 0.38 * mc_c`)
  - `src/jungle_flora.rs:762–838` & `src/shaders/jungle_flora.wgsl:660–735` (12 ellipsoidal lobes with `seam_crevice` darkening)
- **Visual proof:** In `docs/design/jungle-rock-live/jungle_rock_macro_zoom.png`, the rock moss renders as a regular polygonal grid of bright green cones/fish-scales with dark Voronoi cell seams (looks like bubble-wrap or lizard scales), and the centered `MossTuft` card reads as a smooth green cluster of grapes / clay shell rather than fibrous velvety bryophyte moss.
- **Fix:** Replace single-scale `vor_f1 * 62.0` on rock moss with domain-warped multi-scale ridged/fuzzy fBM + sparse irregular micro-tuft modulation (attenuate `clump_ao` seam contrast heavily); replace smooth ellipsoid-lobe `seam_crevice` on `MossTuft` with noisy, feathered, multi-frequency fuzzy silhouette edges and fine hair/frond normal stipple.

### P1-3: Vine tubes look like segmented khaki bamboo pipes with blunt open hollow ends
- **Where:** `src/jungle_vines.rs:536–605` (`build_vine_tube_mesh`), `:637–653` (`propagate_pipe_radii`), `examples/jungle_rock_live.rs:256–269` (`fs_vine`)
- **Defects:**
  1. **Unwelded disconnected cylinders:** Each edge emits `2 * (sides + 1)` separate vertices with an independent `ref_up = [0, 0, 1]` frame (sudden twist flip when `|t[2]| >= 0.9`), no shared rings across joints, and no averaged vertex normals. Every bend shows a dark horizontal seam/wedge (`jungle_rock_hero.png`, tile 5).
  2. **Blunt open tube tips:** Terminal nodes keep `tip_w = 0.78..1.15` (so `r_tip` is thick) with zero taper to ~0 and no hemispherical/conical end cap — tips read as cut-off hollow bamboo pipes (`macro_zoom.png` center, tile 5).
  3. **Bark albedo/roughness too light & unoccluded:** `dry_bark = mix((0.11, 0.082, 0.055), (0.21, 0.165, 0.105), ...)` with olive patina `(0.12, 0.21, 0.075)` reads as pale khaki/tan against dark volcanic slate (`0.032..0.105`), and `fs_vine` applies zero rock `crevice_ao`/cavity darkening so vines glow inside black cracks.
- **Fix:** Share/average vertex rings along continuous chains (using parallel-transport frames to eliminate twist flips), add tapered tip caps, darken woody wet bark to `~0.025..0.065` linear RGB with mossy tint `(0.03, 0.06, 0.018)`, and pass/sample `crevice_ao` for vine occlusion.

### P1-4: Card mesh variant ignore, clipping, unaligned petioles, and sticker-like epiphyte
- **Where:** `examples/jungle_rock_live.rs:699–702, 711, 743, 945` and `src/jungle_vines.rs:766–808`
- **Defects:**
  - `build_curved_card_mesh(kind, 0, 3)` hardcodes **`variant = 0`** for all 4 variants of every card kind, ignoring variant-specific 3D curl/cup/twist geometry.
  - `LeafB` cards are centered on `anchor_pos` rather than anchored by their petiole base `(0, -0.8)`, and lack rock/vine clearance — in `jungle_rock_hero.png` (lower-left), a `MossTuft` visibly pokes straight through the middle of a `LeafB`, and leaves slice through vine stems.
  - `grist_ubuf` hardcodes `light_color = [2.6, 2.3, 1.9, 1.1]` instead of matching the rock/card sun `[3.2, 2.8, 2.25]`.
  - Scaling `at_radius[3] *= 1.65` in `jungle_rock_live.rs:711` makes the epiphyte on the center vine joint in `macro_zoom.png` read as a bright flat orange-peach pyramid sticker.
- **Fix:** Build 4 curved meshes per kind (or encode curl in vertex shader using `card_info.y`), offset `LeafB` locally so its petiole seats on the stem, sync `grist_ubuf.light_color` to `sun_col`, and reduce epiphyte scale bias (`1.0x`) / sink into rock/moss crevices.

### P1-5: `wet_darken_pct: 14.41%` metric honesty & hardcoded `texture_bytes: 0`
- **Where:** `examples/jungle_rock_live.rs:586–592`, `:1086–1095`, `docs/design/jungle-rock-live/receipt.json`
- **Defects:**
  - Arithmetic matches (`(0.35148 - 0.30082) / 0.35148 = 14.41%`), **but `mean_luma()` averages raw sRGB-encoded `Rgba8` bytes** post-ACES-tonemap over the entire image (sky clear, vines, leaves that only darken `18%`, and blazing white wet specular glints that *increase* brightness). It conflates sRGB gamma compression and specular energy with diffuse surface darkening.
  - `"texture_bytes": 0` is a hardcoded literal in the JSON format string (accurate for *material/asset textures* — zero `texture_2d` bindings — though render targets/depth buffers exist as framebuffer attachments).
- **Fix:** Compute linear luminance (`srgb_to_linear`) on the **bare rock pass** (or diffuse-only A/B) for `wet_darken_pct`, keep full-frame `frame_luma_delta_pct` clearly labeled separately, and rename/clarify `material_texture_bytes: 0`.

---

## P2 — Polish & Performance Opportunities

### P2-1: `frame_p50` regression `17.86 ms → 40.69 ms` (`p99 = 65.77 ms`) — heavy fragment redundancy
- **Where:** `src/shaders/jungle_rock.wgsl:444–560`, `src/shaders/jungle_flora.wgsl:793–800`, `docs/design/jungle-rock-live/receipt.json`
- **Cause:**
  - `jr_eval_jungle_rock` invokes `jr_eval_base_fields` **11 times per pixel**: 1 center + 4 central-diff normal taps + 4 Laplacian AO taps + 2 `crack_drainage` taps.
  - Each `jr_eval_base_fields` runs `4 × jr_fbm4 + 5 × jr_rfbm4 + 3 × two-pass jr_voronoi` (`36 vnoise + 54 Voronoi cell checks`). Total ≈ **396 `vnoise` + 594 Voronoi cell checks per pixel**, **before** layers 3–6 add 12 more `fbm4`/`rfbm4`, 3 `vor_f1`, and 6 `vnoise`.
  - Moss micro-bump (`mc_c/x/y`, `mf_c/x/y`) runs unconditionally even when `moss_mask == 0`, and rock micro-bump runs even when `moss_mask == 1`.
  - `jf_eval_flora` runs all 4 central-diff `jf_eval_kind` taps even when `center.sdf > feather` (transparent card corners waste ~80% of `MossTuft`'s 12-lobe cost).
- **Low-risk optimizations (2×–3× speedup):**
  1. Early-out in `jf_eval_flora` before the 4 FD height taps when `center.sdf > feather`.
  2. Guard `mc_*`/`mf_*` by `if (moss_mask > 0.001)` and `ch_*/g_*/f_*` by `if (rock_scale > 0.01)` in `jr_eval_jungle_rock`.
  3. Switch `base_normal` from 4-tap central to 3-tap forward differences (reuse `base_c.height`, saves 2 full calls per pixel).
  4. Replace 2 full `jr_eval_base_fields` taps in `jr_crack_drainage` with a single offset tap or analytic streak warp.
  5. Document the perf delta honestly in `receipt.json`/review notes until optimized.

### P2-2: `pow(max(..., 0.0), 64.0)` in `ROCK_SHADE_WGSL`
- **Where:** `examples/jungle_rock_live.rs:191`
- All 3 `pow()` calls in `jungle_flora.wgsl` safely use `max(tc, 1.0e-5)`. Only `ROCK_SHADE_WGSL` uses `pow(max(dot(normalize(l + v), n), 0.0), 64.0)`. Replace with 6 explicit squarings (`h2 = h*h; ... h64 = h32*h32;`) for guaranteed `NaN`-freedom and consistency with `tests/wgsl_validate.rs`'s explicit-multiply standard.

### P2-3: Unused GPU instance/uniform fields & stale comment
- **Where:** `examples/jungle_rock_live.rs:69`, `:102–103`, `:700–701`
- `CardInstGpu.tangent_var.w` packs `a.variant as f32` with comment `"w variant+kind packed"` (false — `kind` is not packed there) and is never read by `vs_card`, which reads `card_info` (`meta`) at `@location(6)`. `SceneUniform.rock_u.z` (`draw_flags`) is always `0` and unused.

### P2-4: Wet rock close-up sheen & hard cutout edges
- **Where:** `src/jungle_rock.rs` / `src/shaders/jungle_rock.wgsl:622–627`, `examples/jungle_rock_live.rs:356`
- In `macro_zoom.png`, bare wet rock highlights look slightly smooth/plastic because `rock_rough_wet` drops to `0.10` while micro-normal detail tops out at `74 m⁻¹`. Raising wet slate floor outside runoff streaks (`~0.16–0.22`) or adding a `220+ m⁻¹` micro-grit tap will restore micro-sparkle.
- `fs_card` uses binary `if (s.alpha < 0.35) { discard; }` without MSAA/alpha-to-coverage.

### P2-5: Minor parity & doc notes
- `jr_is_finite(v)` uses `v == v && abs(v) <= 3.402823e38` (matches `optics.wgsl` style; slightly below `f32::MAX = 3.4028235e38`, safe on Metal/naga today).
- `jf_eval_flora` `safe_px` rejects `px > 1.0e30` while Rust accepts any finite `px`. Harmless divergence.
- `src/jungle_vines.rs` emitted `576` nodes vs `max_segments = 1500` because `root_steps` clamps to `34`. Fine if intentional; document in `VineParams`.
- `rock_pipe`, `vine_pipe`, `card_pipe` use `cull_mode: None`, masking open tube ends / winding bugs.

### P2-6: Stale `AMOK_STATE.md`
- **Where:** `docs/amok/jungle-rock-150/AMOK_STATE.md`
- Still marks `S1/S2/S3` as `in_progress` and `S4` as `pending` despite generated proof PNGs & `receipt.json`.

---

## Verified Clean / Passing Checks
- **Cargo hygiene:** `git diff 4b2b402 -- Cargo.toml Cargo.lock` is empty (zero dependency/lockfile changes).
- **License headers:** Line 1 of every new file (`src/jungle_flora.rs`, `src/jungle_rock.rs`, `src/jungle_vines.rs`, `src/shaders/jungle_flora.wgsl`, `src/shaders/jungle_rock.wgsl`, `examples/jungle_rock_live.rs`) has `// SPDX-License-Identifier: MPL-2.0`.
- **Safety / stubs / stray files:** Zero `unsafe`, zero `TODO`/`FIXME`/`todo!`/`unimplemented!` (only prose mention `"unsafe"` in doc comment `src/jungle_vines.rs:10`). `git status -s` shows only expected modified/new files.
- **Zero-binding shaders:** Zero `@group`, `@binding`, `var<uniform>`, `var<storage>`, or `texture_` occurrences in either `jungle_flora.wgsl` or `jungle_rock.wgsl`.
- **Naga validation wall:** `tests/wgsl_validate.rs` includes both `jungle_flora.wgsl` and `jungle_rock.wgsl` in `required_holographic_wgsl_shaders_pass_strict_naga_validation`.
- **Rock decoupling:** `eval_base_height` / `jr_eval_base_height` never read `wetness`, `moss_cover`, `sediment`, or `layer_mask`.
- **Numeric parity:** Core constants match across Rust and WGSL twins for both `jungle_rock` and `jungle_flora`; all 3 `pow()` calls in `jungle_flora.wgsl` guard bases with `max(tc, 1.0e-5)`.
- **Vines & `Grist` ABI:** `EpiphyteGrain` is `#[repr(C)]`, exact `32 B` (`align = 4`, compile-time asserted vs `GRIST_STRIDE`), `cleavage_planes <= 8` enforced, byte layout matches `GristGrainPacked`; `propagate_pipe_radii` obeys `r_parent^2.3 = sum(r_child^2.3)` in reverse topological order; `build_vine_tube_mesh` index bounds strictly `< pos.len()` with outward CCW winding (`(t × n) × t = +n`).
- **Strong visuals:** Macro slate strata, sediment tucking, wet runoff progression (sequence strip tiles 1–3), `LeafA` 3-leaflet palmate clusters, and scarlet 5-petal `Flower` blossoms with golden stamens all read clearly and convincingly.
