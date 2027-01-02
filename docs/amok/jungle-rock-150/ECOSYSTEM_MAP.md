# Ecosystem Map — `jungle-rock-150`

- **Inspiration / Design Reference:** Chris Hodgson, *Jungle Rock Face / Substance Designer* (2016, `https://christopherhodgson.artstation.com/projects/lZ5EY`).
  - Adopted insights: strict height-layer decoupling ("Height Softening"), ecological strata (diagonal rock → water/underhang erosion → crevice sediment → top/bottom moss → burn height → wet/dry roughness), parametric botanical variants (`Leaf A` 3-leaflet palmate, `Leaf B` 4-variant curled heart leaf with veins, `Flower` 4-variant 5-petal cup), mask-fed multi-order branching vines.
  - Inverted obligations (Moonshot moat): deleted 2D tiling texel bake, deleted `512×512` raster atlases (**0 texture bytes**), deleted 5-stage Tile Sampler repetition.
- **Reused In-House Primitives (`xirtus/Matsynth` @ `4b2b402`, `MPL-2.0`):**
  - `src/holo.rs` (`HoloSample`, `hash3`, `keep`, `lerp3`, `norm3`, `ss`, `three_f32`, `unit_f32`, `dot3`) — shared resolution-invariant material contract.
  - `src/horizon.rs` — sky-occlusion concept informing crevice dampness retention (`dampness = mix(open, 1.0 - open, ...) * runoff`).
  - `src/rock.rs` & `src/terrain_micro.rs` — joint-fracture & `px`-attenuated micro-facet roughness collapse pattern.
  - `src/grist_bridge.rs` + `foreplay-iguazu` PR `#1151` (`63e86ee93`, `Grist::grind_packed_materials`) — 8-slot zero-mirror epiphyte/flower-bud/litter scatter ABI (`[f32;4]` pos+radius + `[u32;4]` packed normal/color+wet/seed/shape).
  - `flora/src/grow.rs` & `rockforge/src/rock_forge.rs` — design patterns reused in pure `mapsynth` (`pipe-model` radius exponent + `stochastic_rank` area-preserving LOD + `@crevice_ao` / `@moisture` / `@deposition` ecological channels).
- **CI Gate:** `naga` validates every `.wgsl` shader in `src/shaders/` (`#34`); `Cargo.toml` enforces `unsafe_op_in_unsafe_fn = "deny"`, `missing_debug_implementations = "warn"`, `clippy::todo = "warn"`.
