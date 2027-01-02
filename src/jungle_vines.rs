// SPDX-License-Identifier: MPL-2.0
//! Crevice-seeking 3D pipe-model branching vine generator and epiphyte anchor emitter.
//!
//! Replaces repeating 2D `Tile Sampler` mask chains with deterministic, non-repeating
//! 3D geometry that hugs rock crevices and moist drainage channels, detaches into
//! free-hanging wind-swaying tendrils across overhangs, and emits both botanical card
//! anchors (`LeafA`, `LeafB`, `Flower`, `MossTuft`) and 32-byte `Grist`-ready epiphyte
//! grain records aligned with [`crate::grist_bridge::GristGrainPacked`].
//!
//! Zero extra dependencies, zero `unsafe`, zero panics.

use std::f32::consts::TAU;

use crate::grist_bridge::{
    GRIST_STRIDE, GristGrainPacked, oct_pack_normal, pack_rgba8, pack_shape, unpack_shape,
};
use crate::rng::Rng;

/// Botanical card kind matching `jungle_flora::FloraCardKind`.
pub const CARD_LEAF_A: u32 = 0;
/// Heart-shaped vine leaf card matching `jungle_flora::FloraCardKind`.
pub const CARD_LEAF_B: u32 = 1;
/// Red five-petal flower blossom card matching `jungle_flora::FloraCardKind`.
pub const CARD_FLOWER: u32 = 2;
/// Damp moss micro-tuft card matching `jungle_flora::FloraCardKind`.
pub const CARD_MOSS_TUFT: u32 = 3;

/// Murray/West-Brown-Enquist-inspired botanical pipe-model exponent.
const PIPE_MODEL_EXP: f32 = 2.3;
/// Inverse pipe-model exponent (`1.0 / 2.3`).
const INV_PIPE_MODEL_EXP: f32 = 1.0 / PIPE_MODEL_EXP;
/// Maximum allowed crystal cleavage planes in `EpiphyteGrain`.
const MAX_CLEAVAGE_PLANES: u32 = 8;

/// Rock surface sample queried by [`grow_jungle_vines`] in cliff-local `(x, y)` metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockSurfaceProbe {
    /// Relief height out of the cliff face along `+Z` (metres).
    pub height: f32,
    /// Surface normal in cliff-local space (`+Z` toward the viewer, `+Y` up).
    pub normal: [f32; 3],
    /// Ambient occlusion in `[0, 1]` where lower values indicate deeper cracks.
    pub crevice_ao: f32,
    /// Surface moisture in `[0, 1]` where higher values indicate damper channels.
    pub moisture: f32,
    /// Moss suitability mask in `[0, 1]`.
    pub moss_mask: f32,
}

impl RockSurfaceProbe {
    #[inline]
    fn sanitized(self) -> Self {
        Self {
            height: finite_or(self.height, 0.0),
            normal: normalize3_or(self.normal, [0.0, 0.0, 1.0]),
            crevice_ao: clamp01(self.crevice_ao),
            moisture: clamp01(self.moisture),
            moss_mask: clamp01(self.moss_mask),
        }
    }
}

/// Deterministic parameters controlling [`grow_jungle_vines`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VineParams {
    /// Deterministic RNG seed.
    pub seed: u32,
    /// Cliff width (`x`) and height (`y`) in metres, e.g. `[2.4, 1.8]`.
    pub bounds_xy: [f32; 2],
    /// Number of primary woody roots seeded across the cliff.
    pub root_count: usize,
    /// Maximum branching hierarchy depth (`3` = primary -> secondary -> tertiary).
    pub max_order: u8,
    /// Hard cap on total emitted [`VineNode`] entries.
    pub max_segments: usize,
    /// Target radius of the thickest primary trunk at its root (metres).
    pub base_radius_m: f32,
    /// Probability weight for detaching into a free-hanging tendril.
    pub tendril_prob: f32,
    /// Density multiplier `[0, 1]` for flower blossom anchors and red buds.
    pub flower_density: f32,
}

impl Default for VineParams {
    fn default() -> Self {
        Self {
            seed: 1337,
            bounds_xy: [2.4, 1.8],
            root_count: 14,
            max_order: 3,
            max_segments: 900,
            base_radius_m: 0.015,
            tendril_prob: 0.28,
            flower_density: 0.35,
        }
    }
}

/// Single node in the 3D branching vine skeleton.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VineNode {
    /// Position in cliff-local metres (`x` horiz, `y` vertical up, `z` relief `+Z`).
    pub pos: [f32; 3],
    /// Unit forward tangent direction along the shoot.
    pub dir: [f32; 3],
    /// Pipe-model radius in metres (monotonically non-increasing from root to tip).
    pub radius: f32,
    /// Parent node index, or `None` for primary root nodes.
    pub parent: Option<usize>,
    /// Branching order (`0` primary, `1` secondary, `2` tertiary).
    pub order: u8,
    /// Tendril wind-sway mask (`0.0` hugging rock .. `1.0` free-hanging tendril).
    pub hanging: f32,
    /// Spatially decorrelated LOD survival rank in `[0, 1)`.
    pub stochastic_rank: f32,
    /// Local moisture sampled at this node in `[0, 1]`.
    pub moisture: f32,
}

/// Placement anchor for a botanical billboard/cluster card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardAnchor {
    /// Anchor position in cliff-local metres.
    pub pos: [f32; 3],
    /// Unit surface normal / card facing axis.
    pub normal: [f32; 3],
    /// Unit card tangent axis orthogonal to `normal`.
    pub tangent: [f32; 3],
    /// World-space card scale in metres.
    pub scale: f32,
    /// Card kind (`0=LeafA`, `1=LeafB`, `2=Flower`, `3=MossTuft`).
    pub kind: u32,
    /// Texture/shape variant index in `0..=3`.
    pub variant: u32,
    /// Wind-sway weight inherited from parent vine (`0.0` .. `1.0`).
    pub hanging: f32,
    /// Spatially decorrelated LOD rank in `[0, 1)`.
    pub stochastic_rank: f32,
    /// Deterministic per-card seed.
    pub seed: u32,
}

/// Compact 32-byte packed epiphyte grain aligned with `GristGrainPacked` and
/// `foreplay-iguazu::grist::GRIST_STRIDE` (`32` bytes).
///
/// Layout:
/// - `at_radius`: `[x, y, z, radius_m]`
/// - `packed[0]`: octahedral `2×16snorm` unit normal
/// - `packed[1]`: linear `RGB8 | wet<<24`
/// - `packed[2]`: deterministic `u32` seed
/// - `packed[3]`: `cleavage_planes (<=8) | angularity<<8 | glint<<16 | face_rough<<24`
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpiphyteGrain {
    /// World-space position `[x, y, z]` and radius `w` (metres).
    pub at_radius: [f32; 4],
    /// `[oct_normal, rgb8_wet, seed, cleavage_angularity_glint_rough]`.
    pub packed: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<EpiphyteGrain>() == GRIST_STRIDE);
const _: () = assert!(std::mem::align_of::<EpiphyteGrain>() == 4);

impl EpiphyteGrain {
    /// Zero-cost conversion to [`GristGrainPacked`] (identical 32-byte ABI).
    #[inline]
    pub fn to_grist_packed(self) -> GristGrainPacked {
        GristGrainPacked {
            at_radius: self.at_radius,
            packed: self.packed,
        }
    }

    /// Serialize to exact little-endian 32-byte instance payload.
    #[inline]
    pub fn to_bytes(self) -> [u8; GRIST_STRIDE] {
        self.to_grist_packed().to_bytes()
    }

    /// Decode cleavage plane count from `packed[3]`.
    #[inline]
    pub fn cleavage_planes(self) -> u32 {
        unpack_shape(self.packed[3]).0
    }
}

/// Complete generated jungle vine network with botanical cards and epiphyte grains.
#[derive(Debug, Clone, PartialEq)]
pub struct VineNetwork {
    /// Pipe-model branching skeleton nodes (parent index strictly less than child index).
    pub nodes: Vec<VineNode>,
    /// Botanical card anchors (`LeafA`, `LeafB`, `Flower`, `MossTuft`).
    pub cards: Vec<CardAnchor>,
    /// Packed 32-byte epiphyte grains (red buds, litter flakes, quartz chips, moss tufts).
    pub epiphytes: Vec<EpiphyteGrain>,
}

/// Indexed tapered tubular mesh built from a [`VineNetwork`].
#[derive(Debug, Clone, PartialEq)]
pub struct VineMesh {
    /// Vertex positions in cliff-local metres.
    pub pos: Vec<[f32; 3]>,
    /// Unit outward vertex normals.
    pub normal: Vec<[f32; 3]>,
    /// Cylindrical texture coordinates (`u` around circumference, `v` along arc length).
    pub uv: Vec<[f32; 2]>,
    /// Per-vertex wind-sway mask (`0.0` hugging .. `1.0` free-hanging).
    pub hanging: Vec<f32>,
    /// Triangle index list (strictly `< pos.len()`).
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy)]
struct TipState {
    node_idx: usize,
    order: u8,
    dir2d: [f32; 2],
    steps_remaining: usize,
    steps_taken: usize,
    hanging: f32,
    is_tendril: bool,
    detach_clearance: f32,
    prev_height: f32,
    curl_phase: f32,
    branch_cooldown: usize,
}

#[derive(Clone, Copy)]
enum EpiphyteKind {
    RedBud,
    LitterFlake,
    QuartzChip,
    MossMicroTuft,
}

/// Grow a deterministic, non-repeating crevice-seeking 3D vine network on a rock cliff.
pub fn grow_jungle_vines<F>(params: &VineParams, sample_rock: F) -> VineNetwork
where
    F: Fn(f32, f32) -> RockSurfaceProbe,
{
    let w = finite_or(params.bounds_xy[0], 2.4).max(0.05);
    let h = finite_or(params.bounds_xy[1], 1.8).max(0.05);
    let max_segments = params.max_segments;
    let max_order = params.max_order;
    let base_radius = finite_or(params.base_radius_m, 0.015).clamp(0.001, 0.2);
    let tendril_prob = clamp01(params.tendril_prob);
    let flower_density = clamp01(params.flower_density);

    if params.root_count == 0 || max_segments == 0 || max_order == 0 {
        return VineNetwork {
            nodes: Vec::new(),
            cards: Vec::new(),
            epiphytes: Vec::new(),
        };
    }

    let mut rng = Rng::new((params.seed as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x51A7_1B9D);
    let probe = |x: f32, y: f32| -> RockSurfaceProbe {
        sample_rock(x.clamp(0.0, w), y.clamp(0.0, h)).sanitized()
    };

    let mut nodes: Vec<VineNode> = Vec::with_capacity(max_segments.min(1024));
    let mut tips: Vec<TipState> = Vec::with_capacity(params.root_count * 4);

    // 1. Seed stratified primary roots snapped toward deepest, dampest local crevices.
    let target_roots = params.root_count.min(max_segments);
    for r in 0..target_roots {
        let u = (r as f32 + rng.range(0.15, 0.85)) / target_roots as f32;
        let base_x = (u * w).clamp(0.03 * w, 0.97 * w);
        // Bias roots slightly higher across the wall so trunks snake diagonally downward.
        let base_y = (rng.range(0.38, 0.97) * h).clamp(0.04 * h, 0.98 * h);

        let mut best_x = base_x;
        let mut best_y = base_y;
        let mut best_probe = probe(base_x, base_y);
        let mut best_score = crevice_score(best_probe);

        let search_rx = (w / target_roots as f32) * 0.72;
        let search_ry = 0.22 * h;
        for _ in 0..10 {
            let cx = (base_x + rng.range(-search_rx, search_rx)).clamp(0.02 * w, 0.98 * w);
            let cy = (base_y + rng.range(-search_ry, search_ry)).clamp(0.12 * h, 0.98 * h);
            let p = probe(cx, cy);
            let s = crevice_score(p);
            if s > best_score {
                best_score = s;
                best_x = cx;
                best_y = cy;
                best_probe = p;
            }
        }

        // Initial diagonal heading oriented mostly downward across fissures.
        let angle = rng.range(-0.95, 0.95) - std::f32::consts::FRAC_PI_2;
        let dir2d = normalize2_or([angle.cos(), angle.sin()], [0.0, -1.0]);
        let root_pos = [best_x, best_y, best_probe.height + 0.008];
        let root_dir = normalize3_or([dir2d[0], dir2d[1], -0.05], [0.0, -1.0, 0.0]);
        let idx = nodes.len();
        nodes.push(VineNode {
            pos: root_pos,
            dir: root_dir,
            radius: base_radius,
            parent: None,
            order: 0,
            hanging: 0.0,
            stochastic_rank: 0.0,
            moisture: best_probe.moisture,
        });

        let root_steps = (max_segments / target_roots).clamp(8, 34);
        tips.push(TipState {
            node_idx: idx,
            order: 0,
            dir2d,
            steps_remaining: root_steps,
            steps_taken: 0,
            hanging: 0.0,
            is_tendril: false,
            detach_clearance: 0.0,
            prev_height: best_probe.height,
            curl_phase: rng.range(0.0, TAU),
            branch_cooldown: rng.below(2) + 2,
        });
    }

    // 2. Grow primary trunks, secondary branches, tertiary twigs, and hanging tendrils.
    let mut cursor = 0usize;
    let max_active_tips = (max_segments * 2).max(64);
    while cursor < tips.len() && nodes.len() < max_segments {
        let mut tip = tips[cursor];
        cursor += 1;

        while tip.steps_remaining > 0 && nodes.len() < max_segments {
            let parent = nodes[tip.node_idx];
            let step_len = match tip.order {
                0 => rng.range(0.052, 0.082),
                1 => rng.range(0.038, 0.062),
                _ => rng.range(0.028, 0.048),
            };
            let order_f = tip.order as f32;

            let (next_pos, next_dir, next_dir2d, next_probe, next_hanging) = if tip.is_tendril {
                // Free-hanging wind-swaying tendril: drape downward with outward +Z clearance.
                let ramp = (tip.hanging + rng.range(0.24, 0.36)).clamp(0.0, 1.0);
                let sway = (tip.curl_phase + tip.steps_taken as f32 * 0.72).sin() * 0.24;
                let steer_x = tip.dir2d[0] * 0.58 + sway * 0.38;
                let steer_y = tip.dir2d[1] * 0.42 - 0.88;
                let d2 = normalize2_or([steer_x, steer_y], [0.0, -1.0]);
                let nx = (parent.pos[0] + d2[0] * step_len).clamp(0.005 * w, 0.995 * w);
                let ny = parent.pos[1] + d2[1] * step_len;
                if ny < 0.008 {
                    break;
                }
                let np = probe(nx, ny);
                let desired_z = np.height + tip.detach_clearance * (0.45 + 0.55 * ramp);
                let arch_z = parent.pos[2] + (desired_z - parent.pos[2]) * 0.58;
                let nz = arch_z.max(np.height + 0.032 * ramp);
                let delta = [nx - parent.pos[0], ny - parent.pos[1], nz - parent.pos[2]];
                let d3 = normalize3_or(delta, [d2[0], d2[1], 0.0]);
                ([nx, ny, nz], d3, d2, np, ramp)
            } else {
                // Crevice-seeking hugging steering across local neighbor fan.
                let look_dist = step_len * 1.15;
                let base_ang = tip.dir2d[1].atan2(tip.dir2d[0]);
                let mut best_ang = base_ang;
                let mut best_score = f32::NEG_INFINITY;
                let curl = (tip.curl_phase + tip.steps_taken as f32 * 0.65).sin() * 0.26;
                let grav_weight = if tip.order == 0 {
                    0.34
                } else {
                    0.22 + 0.08 * order_f
                };

                for k in 0..9 {
                    let frac = (k as f32 / 8.0) * 2.0 - 1.0;
                    let ang = base_ang + frac * 1.85;
                    let cx = parent.pos[0] + ang.cos() * look_dist;
                    let cy = parent.pos[1] + ang.sin() * look_dist;
                    if cx < 0.005 * w || cx > 0.995 * w || cy < 0.005 * h || cy > 0.995 * h {
                        continue;
                    }
                    let cp = probe(cx, cy);
                    let dx = ang.cos();
                    let dy = ang.sin();
                    let momentum = dx * tip.dir2d[0] + dy * tip.dir2d[1];
                    let score = -2.35 * cp.crevice_ao
                        + 1.15 * cp.moisture
                        + 0.35 * cp.moss_mask
                        + 0.42 * momentum
                        + grav_weight * (-dy)
                        + curl * (frac * 0.65)
                        + rng.range(-0.08, 0.08);
                    if score > best_score {
                        best_score = score;
                        best_ang = ang;
                    }
                }

                let steer = [best_ang.cos(), best_ang.sin()];
                let blended = normalize2_or(
                    [
                        tip.dir2d[0] * 0.32 + steer[0] * 0.68,
                        tip.dir2d[1] * 0.32 + steer[1] * 0.68,
                    ],
                    steer,
                );
                let mut nx = (parent.pos[0] + blended[0] * step_len).clamp(0.005 * w, 0.995 * w);
                let mut ny = (parent.pos[1] + blended[1] * step_len).clamp(0.005 * h, 0.995 * h);

                // Micro-snap perpendicular into deeper crack floor if drifting onto a bright ridge.
                let mut np = probe(nx, ny);
                let ortho = [-blended[1], blended[0]];
                let snap_d = step_len * 0.45;
                let left_x = (nx + ortho[0] * snap_d).clamp(0.005 * w, 0.995 * w);
                let left_y = (ny + ortho[1] * snap_d).clamp(0.005 * h, 0.995 * h);
                let right_x = (nx - ortho[0] * snap_d).clamp(0.005 * w, 0.995 * w);
                let right_y = (ny - ortho[1] * snap_d).clamp(0.005 * h, 0.995 * h);
                let lp = probe(left_x, left_y);
                let rp = probe(right_x, right_y);
                if lp.crevice_ao + 0.015 < np.crevice_ao && lp.crevice_ao <= rp.crevice_ao {
                    nx = left_x;
                    ny = left_y;
                    np = lp;
                } else if rp.crevice_ao + 0.015 < np.crevice_ao {
                    nx = right_x;
                    ny = right_y;
                    np = rp;
                }

                // Detect exit onto a ledge / underhang and potentially detach a tendril.
                let ledge_drop = (tip.prev_height - np.height) > 0.032 || np.normal[1] < -0.22;
                let can_detach = tip.steps_taken >= 2 && ny > 0.14 * h;
                if can_detach && tendril_prob > 0.0 {
                    let trigger_p = if ledge_drop {
                        (tendril_prob * 1.9).clamp(0.0, 0.92)
                    } else {
                        tendril_prob * (0.20 + 0.16 * order_f)
                    };
                    if rng.chance(trigger_p) {
                        tip.is_tendril = true;
                        tip.detach_clearance = rng.range(0.035, 0.135);
                        let ramp = 0.34;
                        let nz = np.height + tip.detach_clearance * ramp;
                        let d3 = normalize3_or(
                            [nx - parent.pos[0], ny - parent.pos[1], nz - parent.pos[2]],
                            [blended[0], blended[1], 0.25],
                        );
                        ([nx, ny, nz], d3, blended, np, ramp)
                    } else {
                        let nz = np.height + 0.005 + (max_order.saturating_sub(tip.order)) as f32 * 0.002;
                        let d3 = normalize3_or(
                            [nx - parent.pos[0], ny - parent.pos[1], nz - parent.pos[2]],
                            [blended[0], blended[1], 0.0],
                        );
                        ([nx, ny, nz], d3, blended, np, 0.0)
                    }
                } else {
                    let nz = np.height + 0.005 + (max_order.saturating_sub(tip.order)) as f32 * 0.002;
                    let d3 = normalize3_or(
                        [nx - parent.pos[0], ny - parent.pos[1], nz - parent.pos[2]],
                        [blended[0], blended[1], 0.0],
                    );
                    ([nx, ny, nz], d3, blended, np, 0.0)
                }
            };

            let move_dist2 = sq_dist3(next_pos, parent.pos);
            if move_dist2 < 1e-6 {
                break;
            }

            let new_idx = nodes.len();
            nodes.push(VineNode {
                pos: next_pos,
                dir: next_dir,
                radius: base_radius * 0.35,
                parent: Some(tip.node_idx),
                order: tip.order,
                hanging: next_hanging,
                stochastic_rank: 0.0,
                moisture: next_probe.moisture,
            });

            // Spawn child lateral branch (primary -> secondary -> tertiary) or hanging offshoot.
            if tip.branch_cooldown == 0 && tips.len() < max_active_tips && nodes.len() < max_segments
            {
                let can_order_branch = tip.order + 1 < max_order;
                if can_order_branch && !tip.is_tendril {
                    let branch_p = match tip.order {
                        0 => 0.44 + 0.16 * next_probe.moisture,
                        1 => 0.34 + 0.14 * next_probe.moisture,
                        _ => 0.0,
                    };
                    if rng.chance(branch_p) {
                        let side = if rng.chance(0.5) { 1.0 } else { -1.0 };
                        let turn = side * rng.range(0.48, 1.08);
                        let a = next_dir2d[1].atan2(next_dir2d[0]) + turn;
                        let bd = normalize2_or([a.cos(), a.sin()], [side, -0.5]);
                        let child_order = tip.order + 1;
                        let spawn_tendril = tendril_prob > 0.0
                            && next_pos[1] > 0.16 * h
                            && rng.chance(tendril_prob * 0.55);
                        let max_child_steps = match child_order {
                            1 => rng.below(6) + 7,
                            _ => rng.below(5) + 4,
                        };
                        tips.push(TipState {
                            node_idx: new_idx,
                            order: child_order,
                            dir2d: bd,
                            steps_remaining: max_child_steps,
                            steps_taken: 0,
                            hanging: 0.0,
                            is_tendril: spawn_tendril,
                            detach_clearance: if spawn_tendril {
                                rng.range(0.032, 0.138)
                            } else {
                                0.0
                            },
                            prev_height: next_probe.height,
                            curl_phase: rng.range(0.0, TAU),
                            branch_cooldown: rng.below(2) + 2,
                        });
                        tip.branch_cooldown = rng.below(2) + 2;
                    }
                }
            } else if tip.branch_cooldown > 0 {
                tip.branch_cooldown -= 1;
            }

            tip.node_idx = new_idx;
            tip.dir2d = next_dir2d;
            tip.hanging = next_hanging;
            tip.prev_height = next_probe.height;
            tip.steps_taken += 1;
            tip.steps_remaining = tip.steps_remaining.saturating_sub(1);
        }
    }

    // 3. Bottom-up pipe-model radius propagation (`r_parent^2.3 = sum(r_child^2.3)`).
    propagate_pipe_radii(&mut nodes, base_radius);

    // 4. Spatially decorrelated LOD stochastic rank in `[0, 1)`.
    assign_stochastic_ranks(&mut nodes, params.seed, [w, h]);

    // 5. Emit botanical cards and fused 32-byte `Grist` epiphyte grains.
    let mut cards = Vec::with_capacity(nodes.len() * 2);
    let mut epiphytes = Vec::with_capacity(nodes.len() * 2);
    emit_cards_and_epiphytes(
        &nodes,
        [w, h],
        flower_density,
        params.seed,
        &probe,
        &mut rng,
        &mut cards,
        &mut epiphytes,
    );

    VineNetwork {
        nodes,
        cards,
        epiphytes,
    }
}

/// Build an indexed, continuously smoothed tapered tubular mesh from a [`VineNetwork`].
///
/// Consecutive segments along each primary trunk and branch share bisector /
/// parallel-transport ring frames with seam-unified smooth vertex normals (no bamboo
/// kinks). Terminal tips taper down to `0.15 * radius` and close with a pointed apex
/// cap. `sides` is clamped to `4..=8`. Guarantees unit outward normals, finite
/// positions, and strictly valid CCW triangle indices (`< pos.len()`).
pub fn build_vine_tube_mesh(net: &VineNetwork, sides: u32) -> VineMesh {
    let sides = sides.clamp(4, 8) as usize;
    let ring_verts = sides + 1;
    let n_nodes = net.nodes.len();

    // Build valid parent -> children adjacency (skipping invalid or degenerate edges).
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut has_valid_parent = vec![false; n_nodes];
    for (i, node) in net.nodes.iter().enumerate() {
        let Some(p_idx) = node.parent else {
            continue;
        };
        if p_idx >= n_nodes || p_idx == i {
            continue;
        }
        let delta = sub3(node.pos, net.nodes[p_idx].pos);
        let seg_len = len3(delta);
        if !seg_len.is_finite() || seg_len < 1e-5 {
            continue;
        }
        children[p_idx].push(i);
        has_valid_parent[i] = true;
    }

    // Decompose the forest into continuous unbranched chains. At each fork, the
    // largest-radius (or best-aligned) child continues the parent's chain seamlessly
    // with shared bisector/parallel-transport rings; secondary children start their
    // own chain seated at the fork node.
    let mut chains: Vec<Vec<usize>> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut visited = vec![false; n_nodes];
    for i in 0..n_nodes {
        if !has_valid_parent[i] && !children[i].is_empty() {
            visited[i] = true;
            let best_child = pick_continuation_child(net, i, &children[i]);
            for &c in &children[i] {
                if c != best_child {
                    stack.push((i, c));
                }
            }
            stack.push((i, best_child));
        }
    }
    while let Some((start, first_child)) = stack.pop() {
        let mut chain = vec![start];
        let mut prev_t = normalize3_or(
            sub3(net.nodes[first_child].pos, net.nodes[start].pos),
            [0.0, -1.0, 0.0],
        );
        let mut curr = first_child;
        while !visited[curr] {
            visited[curr] = true;
            chain.push(curr);
            if children[curr].is_empty() {
                break;
            }
            let best = pick_continuation_child(net, curr, &children[curr]);
            for &c in &children[curr] {
                if c != best {
                    stack.push((curr, c));
                }
            }
            let next_t = normalize3_or(
                sub3(net.nodes[best].pos, net.nodes[curr].pos),
                prev_t,
            );
            // Break the continuous strip on >90° hairpin reversals so quads never pinch or invert.
            if dot3(prev_t, next_t) < 0.0 {
                stack.push((curr, best));
                break;
            }
            prev_t = next_t;
            curr = best;
        }
        if chain.len() >= 2 {
            chains.push(chain);
        }
    }

    let total_edges: usize = chains.iter().map(|c| c.len() - 1).sum();
    let mut pos = Vec::with_capacity((total_edges + chains.len()) * ring_verts + chains.len());
    let mut normal = Vec::with_capacity(pos.capacity());
    let mut uv = Vec::with_capacity(pos.capacity());
    let mut hanging = Vec::with_capacity(pos.capacity());
    let mut indices = Vec::with_capacity(total_edges * sides * 6 + chains.len() * sides * 3);

    for chain in &chains {
        let m = chain.len();
        let mut seg_t = Vec::with_capacity(m - 1);
        let mut seg_len = Vec::with_capacity(m - 1);
        let mut arc_v = Vec::with_capacity(m);
        arc_v.push(0.0f32);
        let mut acc_len = 0.0f32;
        for k in 0..(m - 1) {
            let d = sub3(net.nodes[chain[k + 1]].pos, net.nodes[chain[k]].pos);
            let l = len3(d).max(1e-5);
            seg_t.push(scale3(d, 1.0 / l));
            seg_len.push(l);
            acc_len += l;
            arc_v.push(acc_len);
        }

        // Smoothed bisector tangent at each interior joint keeps shared rings clean.
        let mut node_t = Vec::with_capacity(m);
        for k in 0..m {
            let t = if k == 0 {
                seg_t[0]
            } else if k + 1 == m {
                seg_t[m - 2]
            } else {
                normalize3_or(add3(seg_t[k - 1], seg_t[k]), seg_t[k])
            };
            node_t.push(t);
        }

        // Parallel-transport orthonormal ring frames along the chain to avoid twists.
        let (mut right, mut binormal) = initial_frame(node_t[0]);
        let chain_start_vert = pos.len();
        let chain_start_idx = indices.len();
        let mut radials: Vec<[f32; 3]> = Vec::with_capacity(m * ring_verts);
        let mut ring_bases: Vec<u32> = Vec::with_capacity(m);
        let last_node_is_tip = children[chain[m - 1]].is_empty();

        for k in 0..m {
            if k > 0 {
                let (nr, nb) = transport_frame(node_t[k - 1], node_t[k], right);
                right = nr;
                binormal = nb;
            }
            let node = net.nodes[chain[k]];
            let base_r = finite_or(node.radius, 0.002).max(0.0005);
            // Taper terminal tips cleanly down to 0.15 * radius for delicate ends.
            let r = if k + 1 == m && last_node_is_tip {
                (base_r * 0.15).clamp(0.00008, base_r)
            } else {
                base_r
            };
            let h = clamp01(node.hanging);
            let v_coord = arc_v[k] * 8.0;

            let ring_base = pos.len() as u32;
            ring_bases.push(ring_base);
            for s in 0..ring_verts {
                let u = s as f32 / sides as f32;
                let theta = u * TAU;
                let (sin_t, cos_t) = theta.sin_cos();
                let rad = normalize3_or(
                    add3(scale3(right, cos_t), scale3(binormal, sin_t)),
                    right,
                );
                pos.push(add3(node.pos, scale3(rad, r)));
                normal.push(rad);
                radials.push(rad);
                uv.push([u, v_coord]);
                hanging.push(h);
            }
        }

        // Emit continuous outward CCW quads connecting consecutive shared rings.
        for k in 0..(m - 1) {
            let r0 = ring_bases[k];
            let r1 = ring_bases[k + 1];
            for s in 0..(sides as u32) {
                let a = r0 + s;
                let b = r0 + s + 1;
                let c = r1 + s;
                let d = r1 + s + 1;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }

        // Close terminal tips with a short pointed apex cap (no blunt hollow cylinders).
        let tube_tri_end = indices.len();
        let has_cap = last_node_is_tip;
        if has_cap {
            let last_node = net.nodes[chain[m - 1]];
            let last_t = seg_t[m - 2];
            let base_r = finite_or(last_node.radius, 0.002).max(0.0005);
            let last_len = seg_len[m - 2];
            let tip_ext = (base_r * 1.4).min(last_len * 0.4).max(0.0003);
            let apex_pos = add3(last_node.pos, scale3(last_t, tip_ext));
            let apex_v = (arc_v[m - 1] + tip_ext) * 8.0;
            let apex_i = pos.len() as u32;
            pos.push(apex_pos);
            normal.push(last_t);
            uv.push([0.5, apex_v]);
            hanging.push(clamp01(last_node.hanging));

            let last_ring = ring_bases[m - 1];
            for s in 0..(sides as u32) {
                let a = last_ring + s;
                let b = last_ring + s + 1;
                indices.extend_from_slice(&[a, b, apex_i]);
            }
        }

        // Average area-weighted face normals across adjacent segments and unify the
        // `s == 0` / `s == sides` UV seam so joints bend smoothly with zero hard crease.
        let mut accum = vec![[0.0f32; 3]; m * ring_verts];
        for tri in indices[chain_start_idx..tube_tri_end].chunks_exact(3) {
            let ia = tri[0] as usize;
            let ib = tri[1] as usize;
            let ic = tri[2] as usize;
            let fn_area = cross3(sub3(pos[ib], pos[ia]), sub3(pos[ic], pos[ia]));
            for &vi in &[ia, ib, ic] {
                let local = vi - chain_start_vert;
                let ring_i = local / ring_verts;
                let s = local % ring_verts;
                let slot = ring_i * ring_verts + if s == sides { 0 } else { s };
                accum[slot] = add3(accum[slot], fn_area);
            }
        }
        if has_cap {
            for tri in indices[tube_tri_end..].chunks_exact(3) {
                let ia = tri[0] as usize;
                let ib = tri[1] as usize;
                let ic = tri[2] as usize;
                let fn_area = cross3(sub3(pos[ib], pos[ia]), sub3(pos[ic], pos[ia]));
                for &vi in &[ia, ib] {
                    let local = vi - chain_start_vert;
                    let ring_i = local / ring_verts;
                    let s = local % ring_verts;
                    let slot = ring_i * ring_verts + if s == sides { 0 } else { s };
                    accum[slot] = add3(accum[slot], fn_area);
                }
            }
        }

        for ring_i in 0..m {
            for s in 0..ring_verts {
                let local = ring_i * ring_verts + s;
                let slot = ring_i * ring_verts + if s == sides { 0 } else { s };
                let rad = radials[local];
                let avg = accum[slot];
                normal[chain_start_vert + local] = if dot3(avg, rad) > 1e-10 {
                    normalize3_or(avg, rad)
                } else {
                    rad
                };
            }
        }
    }

    VineMesh {
        pos,
        normal,
        uv,
        hanging,
        indices,
    }
}

#[inline]
fn pick_continuation_child(net: &VineNetwork, parent_idx: usize, kids: &[usize]) -> usize {
    let p_dir = normalize3_or(net.nodes[parent_idx].dir, [0.0, -1.0, 0.0]);
    let mut best = kids[0];
    let mut best_r = finite_or(net.nodes[best].radius, 0.0);
    let mut best_align = dot3(
        p_dir,
        normalize3_or(sub3(net.nodes[best].pos, net.nodes[parent_idx].pos), p_dir),
    );
    for &c in &kids[1..] {
        let r = finite_or(net.nodes[c].radius, 0.0);
        let align = dot3(
            p_dir,
            normalize3_or(sub3(net.nodes[c].pos, net.nodes[parent_idx].pos), p_dir),
        );
        if r > best_r + 1e-6 || ((r - best_r).abs() <= 1e-6 && align > best_align) {
            best = c;
            best_r = r;
            best_align = align;
        }
    }
    best
}

#[inline]
fn initial_frame(t: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_up = if t[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let right = normalize3_or(cross3(ref_up, t), [1.0, 0.0, 0.0]);
    let binormal = normalize3_or(cross3(t, right), [0.0, 1.0, 0.0]);
    (right, binormal)
}

#[inline]
fn transport_frame(
    t_prev: [f32; 3],
    t_curr: [f32; 3],
    right_prev: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let axis = cross3(t_prev, t_curr);
    let sin_len = len3(axis);
    let cos_a = dot3(t_prev, t_curr).clamp(-1.0, 1.0);
    let rotated = if sin_len > 1e-6 {
        let k = scale3(axis, 1.0 / sin_len);
        let k_dot_v = dot3(k, right_prev);
        let k_cross_v = cross3(k, right_prev);
        add3(
            add3(scale3(right_prev, cos_a), scale3(k_cross_v, sin_len)),
            scale3(k, k_dot_v * (1.0 - cos_a)),
        )
    } else if cos_a < 0.0 {
        scale3(right_prev, -1.0)
    } else {
        right_prev
    };
    let proj = sub3(rotated, scale3(t_curr, dot3(rotated, t_curr)));
    let (fb_r, fb_b) = initial_frame(t_curr);
    let right = normalize3_or(proj, fb_r);
    let binormal = normalize3_or(cross3(t_curr, right), fb_b);
    (right, binormal)
}

/// Propagate pipe-model cross-sectional flow bottom-up: `r_parent^2.3 = sum(r_child^2.3)`.
fn propagate_pipe_radii(nodes: &mut [VineNode], base_radius: f32) {
    let n = nodes.len();
    if n == 0 {
        return;
    }

    let mut has_child = vec![false; n];
    for node in nodes.iter() {
        if let Some(p) = node.parent {
            if p < n {
                has_child[p] = true;
            }
        }
    }

    let mut flow = vec![0.0f64; n];
    for (i, node) in nodes.iter().enumerate() {
        if !has_child[i] {
            let tip_w = if node.hanging > 0.35 {
                0.78f64
            } else {
                match node.order {
                    0 => 1.15,
                    1 => 0.96,
                    _ => 0.80,
                }
            };
            flow[i] = tip_w.powf(PIPE_MODEL_EXP as f64);
        }
    }

    // Because every node is appended after its parent (`parent < child`), reverse
    // order visits all children before their parent in a single O(n) pass.
    for i in (0..n).rev() {
        if let Some(p) = nodes[i].parent {
            if p < i {
                flow[p] += flow[i];
            }
        }
    }

    let mut max_raw_r = 0.0f64;
    for (i, node) in nodes.iter().enumerate() {
        if node.parent.is_none() {
            let raw_r = flow[i].max(1e-12).powf(INV_PIPE_MODEL_EXP as f64);
            if raw_r > max_raw_r {
                max_raw_r = raw_r;
            }
        }
    }
    let scale = if max_raw_r > 1e-12 {
        (base_radius as f64) / max_raw_r
    } else {
        base_radius as f64
    };

    for (i, node) in nodes.iter_mut().enumerate() {
        let r = (flow[i].max(1e-12).powf(INV_PIPE_MODEL_EXP as f64) * scale) as f32;
        node.radius = finite_or(r, base_radius * 0.15).max(1e-6);
    }
}

/// Assign spatially decorrelated LOD ranks in `[0, 1)` so any prefix spans the cliff evenly.
fn assign_stochastic_ranks(nodes: &mut [VineNode], seed: u32, bounds_xy: [f32; 2]) {
    let cell_w = (bounds_xy[0] / 16.0).max(0.05);
    let cell_h = (bounds_xy[1] / 12.0).max(0.05);
    for (i, node) in nodes.iter_mut().enumerate() {
        let cx = (node.pos[0] / cell_w).floor() as i32 as u32;
        let cy = (node.pos[1] / cell_h).floor() as i32 as u32;
        let h = spatial_hash_u32(cx, cy, i as u32, seed);
        node.stochastic_rank = (h >> 8) as f32 / (1u32 << 24) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cards_and_epiphytes<F>(
    nodes: &[VineNode],
    bounds_xy: [f32; 2],
    flower_density: f32,
    seed: u32,
    probe: &F,
    rng: &mut Rng,
    cards: &mut Vec<CardAnchor>,
    epiphytes: &mut Vec<EpiphyteGrain>,
) where
    F: Fn(f32, f32) -> RockSurfaceProbe,
{
    let [w, h] = bounds_xy;
    let mut count_leaf_a = 0usize;
    let mut count_leaf_b = 0usize;
    let mut count_flower = 0usize;
    let mut count_moss = 0usize;
    let mut count_bud = 0usize;
    let mut count_litter = 0usize;
    let mut count_quartz = 0usize;
    let mut count_moss_grain = 0usize;

    let mut leaf_side = 1.0f32;

    for (i, node) in nodes.iter().enumerate() {
        let p = probe(node.pos[0], node.pos[1]);
        let surf_n = if node.hanging > 0.45 {
            normalize3_or([p.normal[0] * 0.3, p.normal[1] * 0.2, 1.0], [0.0, 0.0, 1.0])
        } else {
            p.normal
        };
        let node_t = normalize3_or(
            sub3(node.dir, scale3(surf_n, dot3(node.dir, surf_n))),
            ortho_tangent(surf_n),
        );
        let side_vec = normalize3_or(cross3(surf_n, node_t), [1.0, 0.0, 0.0]);
        let wet = p.moisture;

        // `LeafB`: heart-shaped vine leaves along secondary/tertiary hugging vines and tendrils.
        if (node.order >= 1 || node.hanging > 0.25) && rng.chance(0.72) {
            let side = leaf_side;
            leaf_side = -leaf_side;
            let offset = node.radius * 1.15 + rng.range(0.008, 0.022);
            let anchor_pos = add3(
                add3(node.pos, scale3(side_vec, side * offset)),
                scale3(surf_n, rng.range(0.004, 0.012)),
            );
            let leaf_t = normalize3_or(
                add3(scale3(node_t, rng.range(0.25, 0.75)), scale3(side_vec, side)),
                side_vec,
            );
            let leaf_n = normalize3_or(
                add3(scale3(surf_n, 0.86), scale3(side_vec, side * 0.28)),
                surf_n,
            );
            let card_seed = hash_mix(seed, i as u32, 0x1B01);
            cards.push(CardAnchor {
                pos: anchor_pos,
                normal: leaf_n,
                tangent: leaf_t,
                scale: rng.range(0.048, 0.095) * (1.0 - 0.12 * node.order as f32).max(0.65),
                kind: CARD_LEAF_B,
                variant: card_seed & 3,
                hanging: node.hanging,
                stochastic_rank: rank_from_seed(card_seed),
                seed: card_seed,
            });
            count_leaf_b += 1;
        }

        // `LeafA`: palmate 3-leaflet clusters on damp ledges/roots.
        let damp_ledge = p.moisture > 0.42 && (node.order == 0 || p.normal[1] > 0.18);
        if damp_ledge && node.hanging < 0.2 && rng.chance(0.30) {
            let card_seed = hash_mix(seed, i as u32, 0x2A02);
            let anchor_pos = add3(
                add3(node.pos, scale3(side_vec, rng.range(-0.025, 0.025))),
                scale3(surf_n, rng.range(0.008, 0.020)),
            );
            cards.push(CardAnchor {
                pos: anchor_pos,
                normal: surf_n,
                tangent: node_t,
                scale: rng.range(0.075, 0.135),
                kind: CARD_LEAF_A,
                variant: card_seed & 3,
                hanging: node.hanging,
                stochastic_rank: rank_from_seed(card_seed),
                seed: card_seed,
            });
            count_leaf_a += 1;
        }

        // `Flower`: red 5-petal blossoms on mossy moist ledges (plus tiny red bud grains).
        let flower_site = p.moisture > 0.35 && p.moss_mask > 0.22;
        if flower_density > 0.0
            && rng.chance(flower_density * if flower_site { 0.42 } else { 0.10 })
        {
            let card_seed = hash_mix(seed, i as u32, 0x3C03);
            let anchor_pos = add3(
                add3(node.pos, scale3(side_vec, rng.range(-0.018, 0.018))),
                scale3(surf_n, rng.range(0.012, 0.024)),
            );
            cards.push(CardAnchor {
                pos: anchor_pos,
                normal: surf_n,
                tangent: node_t,
                scale: rng.range(0.036, 0.068),
                kind: CARD_FLOWER,
                variant: card_seed & 3,
                hanging: node.hanging,
                stochastic_rank: rank_from_seed(card_seed),
                seed: card_seed,
            });
            count_flower += 1;

            // Emit 1..=2 fused red flower bud epiphyte grains near each blossom.
            let buds = if rng.chance(0.55) { 2 } else { 1 };
            for b in 0..buds {
                let jitter = [
                    rng.range(-0.016, 0.016),
                    rng.range(-0.016, 0.016),
                    rng.range(0.002, 0.009),
                ];
                let gpos = add3(anchor_pos, jitter);
                epiphytes.push(make_epiphyte(
                    EpiphyteKind::RedBud,
                    gpos,
                    surf_n,
                    wet,
                    hash_mix(card_seed, b, 0xE101),
                    rng,
                ));
                count_bud += 1;
            }
        }

        // `MossTuft`: damp moss micro-cards on wet upward shelves (never on hanging tendrils).
        if node.hanging <= 0.12
            && p.moisture > 0.38
            && p.moss_mask > 0.24
            && p.normal[1] > -0.05
            && rng.chance(0.36)
        {
            let card_seed = hash_mix(seed, i as u32, 0x4D04);
            let anchor_pos = add3(
                add3(node.pos, scale3(side_vec, rng.range(-0.030, 0.030))),
                scale3(surf_n, rng.range(0.003, 0.010)),
            );
            cards.push(CardAnchor {
                pos: anchor_pos,
                normal: surf_n,
                tangent: node_t,
                scale: rng.range(0.050, 0.105),
                kind: CARD_MOSS_TUFT,
                variant: card_seed & 3,
                hanging: 0.0,
                stochastic_rank: rank_from_seed(card_seed),
                seed: card_seed,
            });
            count_moss += 1;

            epiphytes.push(make_epiphyte(
                EpiphyteKind::MossMicroTuft,
                add3(anchor_pos, scale3(surf_n, 0.003)),
                surf_n,
                wet,
                hash_mix(card_seed, i as u32, 0xE404),
                rng,
            ));
            count_moss_grain += 1;
        }

        // Crevice litter flakes along hugging nodes nested inside darker cracks.
        if node.hanging < 0.15 && p.crevice_ao < 0.68 && rng.chance(0.30) {
            let gpos = [
                (node.pos[0] + rng.range(-0.022, 0.022)).clamp(0.0, w),
                (node.pos[1] + rng.range(-0.022, 0.022)).clamp(0.0, h),
                p.height + rng.range(0.002, 0.008),
            ];
            epiphytes.push(make_epiphyte(
                EpiphyteKind::LitterFlake,
                gpos,
                surf_n,
                wet,
                hash_mix(seed, i as u32, 0xE202),
                rng,
            ));
            count_litter += 1;
        }

        // Quartz sparkle chips speckled along fractured rock adjacent to roots & fissures.
        if node.hanging < 0.15 && p.crevice_ao < 0.72 && rng.chance(0.22) {
            let gpos = [
                (node.pos[0] + rng.range(-0.045, 0.045)).clamp(0.0, w),
                (node.pos[1] + rng.range(-0.045, 0.045)).clamp(0.0, h),
                p.height + rng.range(0.001, 0.006),
            ];
            epiphytes.push(make_epiphyte(
                EpiphyteKind::QuartzChip,
                gpos,
                surf_n,
                wet,
                hash_mix(seed, i as u32, 0xE303),
                rng,
            ));
            count_quartz += 1;
        }
    }

    // Ensure every card kind and epiphyte class is represented on small or uniform test cliffs.
    if !nodes.is_empty() {
        let non_hanging: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (n.hanging <= 0.12).then_some(i))
            .collect();
        let mut ensure_card = |kind: u32, tag: u32, scale: f32| {
            let idx = if kind == CARD_MOSS_TUFT {
                if non_hanging.is_empty() {
                    return;
                }
                non_hanging[rng.below(non_hanging.len())]
            } else {
                rng.below(nodes.len())
            };
            let node = nodes[idx];
            let p = probe(node.pos[0], node.pos[1]);
            let t = ortho_tangent(p.normal);
            let card_seed = hash_mix(seed, idx as u32, tag);
            cards.push(CardAnchor {
                pos: add3(node.pos, scale3(p.normal, 0.008)),
                normal: p.normal,
                tangent: t,
                scale,
                kind,
                variant: card_seed & 3,
                hanging: if kind == CARD_MOSS_TUFT { 0.0 } else { node.hanging },
                stochastic_rank: rank_from_seed(card_seed),
                seed: card_seed,
            });
        };
        if count_leaf_a == 0 {
            ensure_card(CARD_LEAF_A, 0x2A99, 0.09);
        }
        if count_leaf_b == 0 {
            ensure_card(CARD_LEAF_B, 0x1B99, 0.07);
        }
        if count_flower == 0 && flower_density > 0.0 {
            ensure_card(CARD_FLOWER, 0x3C99, 0.05);
        }
        if count_moss == 0 {
            ensure_card(CARD_MOSS_TUFT, 0x4D99, 0.07);
        }

        let mut ensure_epiphyte = |kind: EpiphyteKind, tag: u32, target: usize| {
            let pool_len = if matches!(kind, EpiphyteKind::MossMicroTuft) && !non_hanging.is_empty() {
                non_hanging.len()
            } else {
                nodes.len()
            };
            for k in 0..target {
                let idx = if matches!(kind, EpiphyteKind::MossMicroTuft) && !non_hanging.is_empty() {
                    non_hanging[rng.below(pool_len)]
                } else {
                    rng.below(pool_len)
                };
                let node = nodes[idx];
                let p = probe(node.pos[0], node.pos[1]);
                let gpos = [
                    (node.pos[0] + rng.range(-0.02, 0.02)).clamp(0.0, w),
                    (node.pos[1] + rng.range(-0.02, 0.02)).clamp(0.0, h),
                    p.height + rng.range(0.002, 0.010),
                ];
                epiphytes.push(make_epiphyte(
                    kind,
                    gpos,
                    p.normal,
                    p.moisture,
                    hash_mix(seed, (idx + k) as u32, tag),
                    rng,
                ));
            }
        };
        if count_bud < 4 {
            ensure_epiphyte(EpiphyteKind::RedBud, 0xE199, 4 - count_bud);
        }
        if count_litter < 6 {
            ensure_epiphyte(EpiphyteKind::LitterFlake, 0xE299, 6 - count_litter);
        }
        if count_quartz < 6 {
            ensure_epiphyte(EpiphyteKind::QuartzChip, 0xE399, 6 - count_quartz);
        }
        if count_moss_grain < 6 {
            ensure_epiphyte(EpiphyteKind::MossMicroTuft, 0xE499, 6 - count_moss_grain);
        }
    }
}

fn make_epiphyte(
    kind: EpiphyteKind,
    pos: [f32; 3],
    normal: [f32; 3],
    wet: f32,
    seed: u32,
    rng: &mut Rng,
) -> EpiphyteGrain {
    let (radius, rgb, cleavage_planes, angularity, glint, face_rough) = match kind {
        EpiphyteKind::RedBud => (
            rng.range(0.0025, 0.0060),
            [
                rng.range(0.68, 0.88),
                rng.range(0.06, 0.14),
                rng.range(0.05, 0.12),
            ],
            5,
            rng.range(0.28, 0.44),
            rng.range(0.14, 0.28),
            rng.range(0.38, 0.56),
        ),
        EpiphyteKind::LitterFlake => (
            rng.range(0.0032, 0.0090),
            [
                rng.range(0.38, 0.58),
                rng.range(0.16, 0.29),
                rng.range(0.05, 0.11),
            ],
            4,
            rng.range(0.68, 0.88),
            rng.range(0.04, 0.14),
            rng.range(0.64, 0.84),
        ),
        EpiphyteKind::QuartzChip => (
            rng.range(0.0018, 0.0048),
            [
                rng.range(0.76, 0.92),
                rng.range(0.79, 0.94),
                rng.range(0.82, 0.96),
            ],
            if rng.chance(0.5) { 6 } else { 8 },
            rng.range(0.82, 0.96),
            rng.range(0.84, 0.98),
            rng.range(0.08, 0.22),
        ),
        EpiphyteKind::MossMicroTuft => (
            rng.range(0.0028, 0.0075),
            [
                rng.range(0.10, 0.21),
                rng.range(0.26, 0.42),
                rng.range(0.06, 0.13),
            ],
            5,
            rng.range(0.36, 0.58),
            rng.range(0.06, 0.18),
            rng.range(0.74, 0.92),
        ),
    };

    let safe_pos = [
        finite_or(pos[0], 0.0),
        finite_or(pos[1], 0.0),
        finite_or(pos[2], 0.0),
    ];
    let safe_n = normalize3_or(normal, [0.0, 0.0, 1.0]);
    let planes = cleavage_planes.min(MAX_CLEAVAGE_PLANES);

    EpiphyteGrain {
        at_radius: [safe_pos[0], safe_pos[1], safe_pos[2], radius],
        packed: [
            oct_pack_normal(safe_n),
            pack_rgba8(rgb, clamp01(wet)),
            seed,
            pack_shape(planes, angularity, glint, face_rough),
        ],
    }
}

#[inline]
fn crevice_score(p: RockSurfaceProbe) -> f32 {
    -2.2 * p.crevice_ao + 1.15 * p.moisture + 0.35 * p.moss_mask
}

#[inline]
fn spatial_hash_u32(cx: u32, cy: u32, idx: u32, seed: u32) -> u32 {
    let mut h = seed ^ cx.wrapping_mul(0x9E37_79B1);
    h = h.rotate_left(13).wrapping_mul(0x85EB_CA77);
    h ^= cy.wrapping_mul(0xC2B2_AE3D);
    h = h.rotate_left(15).wrapping_mul(0x27D4_EB2F);
    h ^= idx.wrapping_mul(0x1656_67B1);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h
}

#[inline]
fn hash_mix(a: u32, b: u32, c: u32) -> u32 {
    let mut h = a ^ b.wrapping_mul(0x9E37_79B9) ^ c.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

#[inline]
fn rank_from_seed(s: u32) -> f32 {
    (s >> 8) as f32 / (1u32 << 24) as f32
}

#[inline]
fn finite_or(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn clamp01(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sq_dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

#[inline]
fn normalize2_or(v: [f32; 2], fallback: [f32; 2]) -> [f32; 2] {
    if !v[0].is_finite() || !v[1].is_finite() {
        return fallback;
    }
    let l2 = v[0] * v[0] + v[1] * v[1];
    if l2 < 1e-12 || !l2.is_finite() {
        return fallback;
    }
    let inv = 1.0 / l2.sqrt();
    [v[0] * inv, v[1] * inv]
}

#[inline]
fn normalize3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return fallback;
    }
    let l2 = dot3(v, v);
    if l2 < 1e-12 || !l2.is_finite() {
        return fallback;
    }
    let inv = 1.0 / l2.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

#[inline]
fn ortho_tangent(n: [f32; 3]) -> [f32; 3] {
    let axis = if n[1].abs() < 0.85 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    normalize3_or(cross3(axis, n), [1.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grist_bridge::unpack_rgba8;

    /// Synthetic diagonal-fissured cliff with wet mossy ledges and an overhang shelf.
    fn synthetic_cliff(x: f32, y: f32) -> RockSurfaceProbe {
        // Two diagonal main fissures + sinusoidal secondary fracture lines.
        let c1 = ((x * 1.15 + y * 0.82 - 1.65).sin()).abs();
        let c2 = ((x * 1.9 - y * 1.35 + 0.4).sin()).abs();
        let crack = (1.0 - c1.min(c2) * 3.2).clamp(0.0, 1.0);

        // Overhang ledge running around y = 1.05.
        let ledge = ((y - 1.05) * 18.0).tanh() * 0.055;
        let overhang_band = (-((y - 1.02) / 0.09).powi(2)).exp();

        let height = 0.09 + ledge - crack * 0.055 + (x * 4.0).sin() * 0.015;
        let normal = normalize3_or(
            [
                (x * 4.0).cos() * 0.25,
                -overhang_band * 0.55 + (y * 3.1).sin() * 0.22,
                0.88,
            ],
            [0.0, 0.0, 1.0],
        );
        let crevice_ao = (0.94 - crack * 0.72).clamp(0.08, 1.0);
        let moisture = (0.18 + crack * 0.65 + (1.0 - (y / 1.8).clamp(0.0, 1.0)) * 0.2).clamp(0.0, 1.0);
        let moss_mask = (moisture * 0.85 * (0.4 + 0.6 * normal[1].max(0.0))).clamp(0.0, 1.0);

        RockSurfaceProbe {
            height,
            normal,
            crevice_ao,
            moisture,
            moss_mask,
        }
    }

    #[test]
    fn determinism_same_seed_exact_match() {
        let params = VineParams::default();
        let a = grow_jungle_vines(&params, synthetic_cliff);
        let b = grow_jungle_vines(&params, synthetic_cliff);
        assert_eq!(a, b);
        assert!(!a.nodes.is_empty());
        assert!(!a.cards.is_empty());
        assert!(!a.epiphytes.is_empty());

        let other = VineParams {
            seed: params.seed + 1,
            ..params
        };
        let c = grow_jungle_vines(&other, synthetic_cliff);
        assert_ne!(a.nodes, c.nodes);
    }

    #[test]
    fn crevice_seeking_bias_lower_ao_than_uniform() {
        let params = VineParams::default();
        let net = grow_jungle_vines(&params, synthetic_cliff);
        let hugging: Vec<f32> = net
            .nodes
            .iter()
            .filter(|n| n.hanging < 0.05)
            .map(|n| synthetic_cliff(n.pos[0], n.pos[1]).crevice_ao)
            .collect();
        assert!(hugging.len() > 40, "expected substantial hugging nodes");
        let vine_mean_ao = hugging.iter().sum::<f32>() / hugging.len() as f32;

        // Compare against uniform cliff grid baseline.
        let mut uniform_sum = 0.0f32;
        let mut uniform_n = 0usize;
        for iy in 0..24 {
            for ix in 0..32 {
                let x = (ix as f32 + 0.5) / 32.0 * params.bounds_xy[0];
                let y = (iy as f32 + 0.5) / 24.0 * params.bounds_xy[1];
                uniform_sum += synthetic_cliff(x, y).crevice_ao;
                uniform_n += 1;
            }
        }
        let uniform_mean_ao = uniform_sum / uniform_n as f32;
        assert!(
            vine_mean_ao < uniform_mean_ao - 0.08,
            "expected crevice bias: vine_mean_ao={vine_mean_ao:.3} vs uniform={uniform_mean_ao:.3}"
        );
    }

    #[test]
    fn pipe_model_monotonicity_and_area_conservation() {
        let params = VineParams::default();
        let net = grow_jungle_vines(&params, synthetic_cliff);
        let mut child_flow = vec![0.0f64; net.nodes.len()];
        let mut has_child = vec![false; net.nodes.len()];

        for node in &net.nodes {
            if let Some(p) = node.parent {
                assert!(
                    net.nodes[p].radius + 1e-6 >= node.radius,
                    "parent radius {} < child radius {}",
                    net.nodes[p].radius,
                    node.radius
                );
                has_child[p] = true;
                child_flow[p] += (node.radius as f64).powf(PIPE_MODEL_EXP as f64);
            }
        }

        for (i, node) in net.nodes.iter().enumerate() {
            if has_child[i] {
                let parent_flow = (node.radius as f64).powf(PIPE_MODEL_EXP as f64);
                let rel_err = (parent_flow - child_flow[i]).abs() / parent_flow.max(1e-12);
                assert!(
                    rel_err < 1e-3,
                    "pipe model violation at node {i}: rel_err={rel_err}"
                );
            }
        }
    }

    #[test]
    fn hanging_tendrils_detach_outward() {
        let params = VineParams {
            tendril_prob: 0.45,
            ..VineParams::default()
        };
        let net = grow_jungle_vines(&params, synthetic_cliff);
        let tendrils: Vec<&VineNode> = net.nodes.iter().filter(|n| n.hanging > 0.5).collect();
        assert!(!tendrils.is_empty(), "expected free-hanging tendrils");
        for node in tendrils {
            let surf = synthetic_cliff(node.pos[0], node.pos[1]);
            assert!(
                node.pos[2] > surf.height + 0.015,
                "tendril did not detach outward: z={} surface={}",
                node.pos[2],
                surf.height
            );
        }
    }

    #[test]
    fn epiphytes_valid_abi_and_all_four_types_present() {
        assert_eq!(std::mem::size_of::<EpiphyteGrain>(), 32);
        let params = VineParams::default();
        let net = grow_jungle_vines(&params, synthetic_cliff);

        let mut seen_bud = false;
        let mut seen_litter = false;
        let mut seen_quartz = false;
        let mut seen_moss = false;

        for g in &net.epiphytes {
            for v in g.at_radius {
                assert!(v.is_finite(), "non-finite epiphyte position/radius: {v}");
            }
            assert!(g.at_radius[3] > 0.0);
            let planes = g.cleavage_planes();
            assert!(planes <= 8, "cleavage_planes={planes} > 8");
            let (rgb, _wet) = unpack_rgba8(g.packed[1]);
            let (_p, _ang, glint, rough) = unpack_shape(g.packed[3]);

            if planes == 5 && rgb[0] > 0.55 && rgb[1] < 0.25 {
                seen_bud = true;
            } else if planes == 4 && rgb[0] > 0.3 && rgb[1] > 0.1 && rgb[2] < 0.2 {
                seen_litter = true;
            } else if (planes == 6 || planes == 8) && glint > 0.7 {
                seen_quartz = true;
            } else if planes == 5 && rgb[1] > rgb[0] && rough > 0.6 {
                seen_moss = true;
            }
        }

        assert!(seen_bud, "missing red flower bud epiphytes");
        assert!(seen_litter, "missing crevice litter flake epiphytes");
        assert!(seen_quartz, "missing quartz sparkle chip epiphytes");
        assert!(seen_moss, "missing moss micro-tuft epiphytes");
        assert_eq!(net.epiphytes[0].to_bytes().len(), GRIST_STRIDE);

        for kind in [CARD_LEAF_A, CARD_LEAF_B, CARD_FLOWER, CARD_MOSS_TUFT] {
            assert!(
                net.cards.iter().any(|c| c.kind == kind),
                "missing card anchor kind {kind}"
            );
        }
    }

    #[test]
    fn tube_mesh_valid_indices_unit_normals_and_finite() {
        let params = VineParams::default();
        let net = grow_jungle_vines(&params, synthetic_cliff);

        // Count terminal tips with valid incoming edges.
        let mut has_valid_child = vec![false; net.nodes.len()];
        let mut valid_edges = 0usize;
        for (i, n) in net.nodes.iter().enumerate() {
            if let Some(p) = n.parent {
                if p < net.nodes.len() && p != i {
                    let seg_len = len3(sub3(n.pos, net.nodes[p].pos));
                    if seg_len.is_finite() && seg_len >= 1e-5 {
                        has_valid_child[p] = true;
                        valid_edges += 1;
                    }
                }
            }
        }
        let terminal_tips = net
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, n)| {
                !has_valid_child[*i]
                    && n.parent
                        .is_some_and(|p| p < net.nodes.len() && p != *i && len3(sub3(n.pos, net.nodes[p].pos)) >= 1e-5)
            })
            .count();

        for sides in [2u32, 4, 6, 8, 16] {
            let mesh = build_vine_tube_mesh(&net, sides);
            let clamped = sides.clamp(4, 8) as usize;
            let expected_indices = valid_edges * clamped * 6 + terminal_tips * clamped * 3;
            assert_eq!(mesh.indices.len(), expected_indices);
            assert_eq!(mesh.pos.len(), mesh.normal.len());
            assert_eq!(mesh.pos.len(), mesh.uv.len());
            assert_eq!(mesh.pos.len(), mesh.hanging.len());
            assert!(!mesh.indices.is_empty());

            // Shared rings along chains reduce vertex count well below disconnected edge pairs.
            assert!(
                mesh.pos.len() < valid_edges * 2 * (clamped + 1),
                "expected shared joint rings across bent chains"
            );

            for p in &mesh.pos {
                assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            }
            for n in &mesh.normal {
                let l = len3(*n);
                assert!((l - 1.0).abs() < 1e-4, "non-unit normal length {l}");
            }
            for &idx in &mesh.indices {
                assert!((idx as usize) < mesh.pos.len());
            }
            for tri in mesh.indices.chunks_exact(3) {
                assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]);
                let a = mesh.pos[tri[0] as usize];
                let b = mesh.pos[tri[1] as usize];
                let c = mesh.pos[tri[2] as usize];
                let face_n = cross3(sub3(b, a), sub3(c, a));
                let avg_vn = add3(
                    add3(mesh.normal[tri[0] as usize], mesh.normal[tri[1] as usize]),
                    mesh.normal[tri[2] as usize],
                );
                assert!(
                    dot3(face_n, avg_vn) >= 0.0,
                    "inverted triangle winding detected"
                );
            }
        }
    }

    #[test]
    fn tube_mesh_continuous_bent_joints_and_tapered_closed_tip() {
        let net = VineNetwork {
            nodes: vec![
                VineNode {
                    pos: [0.0, 1.0, 0.0],
                    dir: [0.0, -1.0, 0.0],
                    radius: 0.02,
                    parent: None,
                    order: 0,
                    hanging: 0.0,
                    stochastic_rank: 0.0,
                    moisture: 0.5,
                },
                VineNode {
                    pos: [0.02, 0.9, 0.01],
                    dir: [0.35, -0.92, 0.15],
                    radius: 0.02,
                    parent: Some(0),
                    order: 0,
                    hanging: 0.2,
                    stochastic_rank: 0.2,
                    moisture: 0.5,
                },
                VineNode {
                    pos: [0.09, 0.82, 0.03],
                    dir: [0.70, -0.68, 0.20],
                    radius: 0.02,
                    parent: Some(1),
                    order: 0,
                    hanging: 0.6,
                    stochastic_rank: 0.4,
                    moisture: 0.5,
                },
            ],
            cards: Vec::new(),
            epiphytes: Vec::new(),
        };

        let sides = 6usize;
        let ring_verts = sides + 1;
        let mesh = build_vine_tube_mesh(&net, sides as u32);

        // 3 shared rings + 1 closed tip apex vertex (no duplicated joint rings!).
        assert_eq!(mesh.pos.len(), 3 * ring_verts + 1);
        assert_eq!(mesh.indices.len(), 2 * sides * 6 + sides * 3);

        // UV seam vertices share identical smoothed normals at the interior bend.
        assert_eq!(mesh.normal[ring_verts], mesh.normal[ring_verts + sides]);

        // Terminal ring is tapered to ~0.15 * radius around node 2, then capped at apex.
        let tip_center = net.nodes[2].pos;
        let tip_ring_start = 2 * ring_verts;
        for s in 0..ring_verts {
            let d = len3(sub3(mesh.pos[tip_ring_start + s], tip_center));
            assert!(
                (d - 0.02 * 0.15).abs() < 1e-4,
                "expected tapered tip radius ~0.003, got {d}"
            );
        }
        let apex = mesh.pos[3 * ring_verts];
        assert!(len3(sub3(apex, tip_center)) > 0.0003);
        // Every cap triangle meets the single closed apex vertex.
        let cap_tris = &mesh.indices[2 * sides * 6..];
        assert_eq!(cap_tris.len(), sides * 3);
        for tri in cap_tris.chunks_exact(3) {
            assert_eq!(tri[2] as usize, 3 * ring_verts);
        }
    }

    #[test]
    fn no_moss_anchored_on_hanging_tendrils() {
        let params = VineParams {
            tendril_prob: 0.85,
            root_count: 16,
            max_segments: 700,
            ..VineParams::default()
        };
        let net = grow_jungle_vines(&params, synthetic_cliff);
        let moss_cards: Vec<&CardAnchor> =
            net.cards.iter().filter(|c| c.kind == CARD_MOSS_TUFT).collect();
        assert!(!moss_cards.is_empty(), "expected moss cards on cliff");
        for c in moss_cards {
            assert!(c.hanging <= 0.12, "moss card hanging={} > 0.12", c.hanging);
            let near_non_hanging = net
                .nodes
                .iter()
                .any(|n| n.hanging <= 0.12 && len3(sub3(c.pos, n.pos)) <= 0.04);
            assert!(
                near_non_hanging,
                "moss card at {:?} is not anchored near any node with hanging <= 0.12",
                c.pos
            );
        }
    }
}
