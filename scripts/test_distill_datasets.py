#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for `scripts/distill_datasets.py` (pure Python 3 stdlib)."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import distill_datasets as dd  # noqa: E402


def _write_pgm_p5(path: Path, width: int, height: int, values: list[int], maxval: int = 255) -> None:
    header = f"P5\n# test pgm\n{width} {height}\n{maxval}\n".encode("ascii")
    if maxval <= 255:
        body = bytes(values)
    else:
        body = struct.pack(f">{len(values)}H", *values)
    path.write_bytes(header + body)


def _write_ppm_p6(path: Path, width: int, height: int, rgb_triplets: list[tuple[int, int, int]]) -> None:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    flat = bytearray()
    for r, g, b in rgb_triplets:
        flat.extend((r, g, b))
    path.write_bytes(header + bytes(flat))


class TestDistillDatasets(unittest.TestCase):
    def test_flat_surface(self) -> None:
        n = 32
        flat = dd.ScalarMap(n, n, [0.42] * (n * n))
        stats = dd.compute_micro_stats(
            name="flat_plane",
            size_m=0.1,
            height_map=flat,
            source="unit-test",
            license_tag="CC0",
        )
        self.assertEqual(stats.slope_mean, 0.0)
        self.assertEqual(stats.slope_std, 0.0)
        self.assertTrue(math.isfinite(stats.slope_skew))
        self.assertTrue(math.isfinite(stats.slope_kurtosis))
        self.assertAlmostEqual(sum(stats.azimuth_hist), 1.0, places=6)
        for v in stats.azimuth_hist:
            self.assertAlmostEqual(v, 1.0 / 16.0, places=6)
        self.assertAlmostEqual(stats.tilt_hist[0], 1.0, places=6)
        for m in stats.minkowski:
            self.assertEqual(m.euler, 0.0)
            self.assertEqual(m.perimeter, 0.0)

    def test_minkowski_single_island_euler_plus_one(self) -> None:
        n = 16
        vals = [0.0] * (n * n)
        for y in range(5, 10):
            for x in range(5, 10):
                vals[y * n + x] = 1.0
        m = dd.compute_minkowski_level(vals, n, n, 0.5)
        self.assertEqual(m.euler, 1.0)
        self.assertAlmostEqual(m.area, 25.0 / (n * n), places=6)
        self.assertAlmostEqual(m.perimeter, 20.0 / n, places=6)

    def test_minkowski_single_hole_euler_minus_one(self) -> None:
        n = 16
        vals = [1.0] * (n * n)
        for y in range(6, 10):
            for x in range(6, 10):
                vals[y * n + x] = 0.0
        m = dd.compute_minkowski_level(vals, n, n, 0.5)
        self.assertEqual(m.euler, -1.0)
        self.assertAlmostEqual(m.area, (n * n - 16) / (n * n), places=6)
        self.assertAlmostEqual(m.perimeter, 16.0 / n, places=6)

    def test_faceted_kurtosis_exceeds_sine(self) -> None:
        sine_h, sine_r, sine_sz = dd.synthesize_demo_surface("sine", n=96)
        crys_h, crys_r, crys_sz = dd.synthesize_demo_surface("faceted_crystal", n=96)
        s_sine = dd.compute_micro_stats("sine", sine_sz, sine_h, rough_map=sine_r)
        s_crys = dd.compute_micro_stats(
            "faceted_crystal", crys_sz, crys_h, rough_map=crys_r
        )
        self.assertGreater(s_crys.slope_kurtosis, s_sine.slope_kurtosis)
        self.assertGreater(s_crys.slope_kurtosis, 4.0)
        self.assertLess(s_sine.slope_kurtosis, 3.0)

    def test_mstat_schema_and_roundtrip(self) -> None:
        clay_h, clay_r, clay_sz = dd.synthesize_demo_surface("cracked_clay", n=64)
        orig = dd.compute_micro_stats(
            name="clay sample/01",
            size_m=clay_sz,
            height_map=clay_h,
            rough_map=clay_r,
            source="unit-test-clay",
            license_tag="CC-BY-4.0",
        )
        text = orig.to_mstat()
        lines = text.splitlines()
        self.assertEqual(lines[0], "# source: unit-test-clay")
        self.assertEqual(lines[1], "# license: CC-BY-4.0")
        self.assertEqual(lines[2], "mstat 1")
        self.assertEqual(lines[3], "name clay_sample_01")
        self.assertTrue(lines[4].startswith("size_m "))
        self.assertTrue(lines[5].startswith("slope "))
        self.assertTrue(lines[6].startswith("rough "))
        self.assertEqual(len(lines[7].split()), 17)  # azimuth + 16 floats
        self.assertEqual(len(lines[8].split()), 9)   # tilt + 8 floats
        self.assertEqual(len(lines[9].split()), 9)   # relief + 8 floats
        self.assertEqual(len(lines[10].split()), 5)  # octaves + 4 floats
        mink_lines = [ln for ln in lines if ln.startswith("mink ")]
        self.assertEqual(len(mink_lines), 5)

        parsed = dd.parse_mstat(text)
        self.assertEqual(parsed.name, "clay_sample_01")
        self.assertEqual(parsed.source, "unit-test-clay")
        self.assertEqual(parsed.license, "CC-BY-4.0")
        self.assertAlmostEqual(parsed.size_m, orig.size_m, places=5)
        self.assertAlmostEqual(parsed.slope_mean, orig.slope_mean, places=5)
        self.assertAlmostEqual(parsed.slope_std, orig.slope_std, places=5)
        self.assertAlmostEqual(parsed.slope_skew, orig.slope_skew, places=5)
        self.assertAlmostEqual(parsed.slope_kurtosis, orig.slope_kurtosis, places=5)
        self.assertAlmostEqual(parsed.rough_mean, orig.rough_mean, places=5)
        self.assertAlmostEqual(parsed.rough_std, orig.rough_std, places=5)
        self.assertEqual(parsed.relief_quantiles, sorted(parsed.relief_quantiles))
        for a, b in zip(parsed.minkowski, orig.minkowski):
            self.assertAlmostEqual(a.threshold, b.threshold, places=2)
            self.assertAlmostEqual(a.area, b.area, places=5)
            self.assertAlmostEqual(a.perimeter, b.perimeter, places=5)
            self.assertAlmostEqual(a.euler, b.euler, places=5)

    def test_license_guard_rejects_proprietary(self) -> None:
        with self.assertRaises(ValueError):
            dd.validate_license("Proprietary-All-Rights-Reserved")
        with self.assertRaises(ValueError):
            dd.validate_license("CC-NC-Unknown")

        script = SCRIPT_DIR / "distill_datasets.py"
        with tempfile.TemporaryDirectory() as tmp:
            h_path = Path(tmp) / "h.pgm"
            _write_pgm_p5(h_path, 8, 8, [128] * 64)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--height",
                    str(h_path),
                    "--license",
                    "Proprietary-Foo",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Unsupported or proprietary license tag", proc.stderr)

    def test_pgm_ppm_pfm_and_batch_mode(self) -> None:
        script = SCRIPT_DIR / "distill_datasets.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            h_path = tmp_path / "tile_height.pgm"
            n_path = tmp_path / "tile_nor_gl.ppm"
            r_path = tmp_path / "tile_rough.pgm"
            out_dir = tmp_path / "out"

            size = 16
            h_vals = [
                int(127 + 100 * math.sin(2.0 * math.pi * x / size))
                for _y in range(size)
                for x in range(size)
            ]
            _write_pgm_p5(h_path, size, size, h_vals)

            rgb_vals = []
            for _y in range(size):
                for x in range(size):
                    slope = math.cos(2.0 * math.pi * x / size) * 0.5
                    nx, ny, nz = dd._normalize3(-slope, 0.0, 1.0)
                    rgb_vals.append(
                        (
                            int((nx * 0.5 + 0.5) * 255),
                            int((ny * 0.5 + 0.5) * 255),
                            int((nz * 0.5 + 0.5) * 255),
                        )
                    )
            _write_ppm_p6(n_path, size, size, rgb_vals)
            _write_pgm_p5(r_path, size, size, [90] * (size * size))

            # Single-mode CLI
            mstat_out = out_dir / "tile.mstat"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--height",
                    str(h_path),
                    "--normal",
                    str(n_path),
                    "--rough",
                    str(r_path),
                    "--name",
                    "wave_tile",
                    "--size-m",
                    "0.25",
                    "--source",
                    "synthetic-pgm-ppm",
                    "--license",
                    "CC0",
                    "--out",
                    str(mstat_out),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = dd.parse_mstat(mstat_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed.name, "wave_tile")
            self.assertGreater(parsed.slope_mean, 0.0)
            self.assertAlmostEqual(parsed.rough_mean, 90.0 / 255.0, places=2)

            # Batch manifest mode (JSON output)
            manifest = tmp_path / "manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "name": "batch_wave",
                            "height": "tile_height.pgm",
                            "normal": "tile_nor_gl.ppm",
                            "rough": "tile_rough.pgm",
                            "size_m": 0.25,
                            "source": "batch-test",
                            "license": "CC-BY-4.0",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            proc_batch = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--batch",
                    str(manifest),
                    "--out",
                    str(out_dir),
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_batch.returncode, 0, msg=proc_batch.stderr)
            summary = json.loads(proc_batch.stdout)
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["name"], "batch_wave")
            self.assertTrue((out_dir / "batch_wave.mstat").is_file())

    def test_self_demo_cli(self) -> None:
        script = SCRIPT_DIR / "distill_datasets.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--self-demo",
                    "--demo-size",
                    "64",
                    "--out",
                    str(out_dir),
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rows = json.loads(proc.stdout)
            names = {r["name"] for r in rows}
            self.assertEqual(
                names, {"sine", "faceted_crystal", "cracked_clay", "weave_grid"}
            )
            for name in names:
                content = (out_dir / f"{name}.mstat").read_text(encoding="utf-8")
                parsed = dd.parse_mstat(content)
                self.assertEqual(parsed.name, name)
                self.assertEqual(parsed.license, "MPL-2.0")
                self.assertEqual(parsed.source, "synthetic-self-demo")

    def test_octave_slope_var_island_and_hole_16x16(self) -> None:
        n = 16
        island = [0.0] * (n * n)
        hole_asym = [1.0] * (n * n)
        hole_sym = [1.0] * (n * n)
        for y in range(5, 10):
            for x in range(5, 10):
                island[y * n + x] = 1.0
                hole_asym[y * n + x] = 0.0
        for y in range(6, 10):
            for x in range(6, 10):
                hole_sym[y * n + x] = 0.0

        s_island = dd.compute_micro_stats("island16", 1.0, dd.ScalarMap(n, n, island))
        s_hole_asym = dd.compute_micro_stats("hole16_asym", 1.0, dd.ScalarMap(n, n, hole_asym))
        s_hole_sym = dd.compute_micro_stats("hole16_sym", 1.0, dd.ScalarMap(n, n, hole_sym))

        # 16 -> 8 -> 4 -> 2: octave[3] runs on 2x2 using forward differences (matches micro_stats.rs).
        # Asymmetric island/hole have non-uniform 8x8 quadrants, so octave[3] must be > 0.0.
        self.assertGreater(s_island.octave_slope_var[3], 0.0)
        self.assertGreater(s_hole_asym.octave_slope_var[3], 0.0)
        # Centered 6..10 hole splits evenly across quadrant boundary 8, so its 2x2 downsample is flat.
        self.assertEqual(s_hole_sym.octave_slope_var[3], 0.0)

        # Independently verify 2x2 forward-difference slope variance formula matches Rust micro_stats.rs.
        def rust_ref_octaves(vals: list[float], side: int, size_m: float) -> list[float]:
            cur = list(vals)
            cur_n = side
            out = [0.0] * 4
            for k in range(4):
                if cur_n < 2:
                    break
                texel = size_m / float(cur_n)
                denom = 2.0 * texel if cur_n >= 3 else texel
                s = 0.0
                sq = 0.0
                for y in range(cur_n):
                    for x in range(cur_n):
                        def at(ix: int, iy: int) -> float:
                            return cur[(iy % cur_n) * cur_n + (ix % cur_n)]
                        if cur_n >= 3:
                            dx = (at(x + 1, y) - at(x - 1, y)) / denom
                            dy = (at(x, y - 1) - at(x, y + 1)) / denom
                        else:
                            dx = (at(x + 1, y) - at(x, y)) / denom
                            dy = (at(x, y) - at(x, y + 1)) / denom
                        s += dx + dy
                        sq += dx * dx + dy * dy
                cnt = float(cur_n * cur_n * 2)
                mean = s / cnt
                out[k] = max(0.0, sq / cnt - mean * mean)
                m = cur_n // 2
                if m == 0:
                    cur_n = 0
                    cur = []
                elif cur_n % 2 == 0:
                    nxt = [0.0] * (m * m)
                    for y in range(m):
                        for x in range(m):
                            sy, sx = 2 * y, 2 * x
                            nxt[y * m + x] = 0.25 * (
                                cur[sy * cur_n + sx]
                                + cur[sy * cur_n + sx + 1]
                                + cur[(sy + 1) * cur_n + sx]
                                + cur[(sy + 1) * cur_n + sx + 1]
                            )
                    cur, cur_n = nxt, m
                else:
                    scale = float(cur_n) / float(m)
                    def sample(fx_in: float, fy_in: float) -> float:
                        x0 = math.floor(fx_in)
                        y0 = math.floor(fy_in)
                        fx = fx_in - x0
                        fy = fy_in - y0
                        def at(ix: int, iy: int) -> float:
                            return cur[(iy % cur_n) * cur_n + (ix % cur_n)]
                        a = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx
                        b = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx
                        return a + (b - a) * fy
                    nxt = [0.0] * (m * m)
                    for y in range(m):
                        cy = (float(y) + 0.5) * scale - 0.5
                        for x in range(m):
                            cx = (float(x) + 0.5) * scale - 0.5
                            nxt[y * m + x] = 0.25 * (
                                sample(cx - 0.5, cy - 0.5)
                                + sample(cx + 0.5, cy - 0.5)
                                + sample(cx - 0.5, cy + 0.5)
                                + sample(cx + 0.5, cy + 0.5)
                            )
                    cur, cur_n = nxt, m
            return out

        for a, b in zip(s_island.octave_slope_var, rust_ref_octaves(island, n, 1.0)):
            self.assertAlmostEqual(a, b, places=10)
        for a, b in zip(s_hole_asym.octave_slope_var, rust_ref_octaves(hole_asym, n, 1.0)):
            self.assertAlmostEqual(a, b, places=10)
        for a, b in zip(s_hole_sym.octave_slope_var, rust_ref_octaves(hole_sym, n, 1.0)):
            self.assertAlmostEqual(a, b, places=10)

    def test_octave_slope_var_odd13_periodic_bilinear(self) -> None:
        n = 13
        # Impulse placed in the last row/column (index 12) which truncating n//2 would silently drop.
        vals = [0.0] * (n * n)
        vals[12 * n + 12] = 1.0
        vals[12 * n + 6] = 0.6
        vals[3 * n + 12] = 0.4
        s_odd = dd.compute_micro_stats("odd13", 1.3, dd.ScalarMap(n, n, vals))

        # Verify exact match with periodic bilinear 13 -> 6 -> 3 -> 1 cascade (octave[3] == 0.0).
        ds6 = dd._downsample_2x_periodic(dd.ScalarMap(n, n, vals))
        self.assertEqual((ds6.width, ds6.height), (6, 6))
        self.assertGreater(sum(ds6.data), 0.0)
        # Specifically verify the dropped-border impulse at (12, 12) contributed energy to 6x6.
        only_corner = [0.0] * (n * n)
        only_corner[12 * n + 12] = 1.0
        ds_corner = dd._downsample_2x_periodic(dd.ScalarMap(n, n, only_corner))
        self.assertGreater(sum(ds_corner.data), 0.0)

        # Also check exact agreement with Rust `micro_stats.rs` odd-grid resampling math.
        self.assertAlmostEqual(s_odd.octave_slope_var[3], 0.0, places=12)
        self.assertGreater(s_odd.octave_slope_var[0], 0.0)
        self.assertGreater(s_odd.octave_slope_var[1], 0.0)
        self.assertGreater(s_odd.octave_slope_var[2], 0.0)

        # Direct check of octave[1] against manual periodic bilinear downsample 13 -> 6.
        scale = 13.0 / 6.0
        expected_ds = []
        src = dd.ScalarMap(n, n, vals)
        for y in range(6):
            cy = (y + 0.5) * scale - 0.5
            for x in range(6):
                cx = (x + 0.5) * scale - 0.5
                expected_ds.append(
                    0.25
                    * (
                        src.sample(cx - 0.5, cy - 0.5)
                        + src.sample(cx + 0.5, cy - 0.5)
                        + src.sample(cx - 0.5, cy + 0.5)
                        + src.sample(cx + 0.5, cy + 0.5)
                    )
                )
        for a, b in zip(ds6.data, expected_ds):
            self.assertAlmostEqual(a, b, places=12)

        # Verify `octave[1]` equals the slope variance of `expected_ds`.
        gx, gy = dd._gradients_from_height(dd.ScalarMap(6, 6, expected_ds), 1.3)
        cnt = float(2 * len(gx))
        mean = (sum(gx) + sum(gy)) / cnt
        expected_var1 = max(0.0, sum(a * a + b * b for a, b in zip(gx, gy)) / cnt - mean * mean)
        self.assertAlmostEqual(s_odd.octave_slope_var[1], expected_var1, places=12)

    def test_parse_mstat_validation_and_multiword_name(self) -> None:
        sine_h, sine_r, sine_sz = dd.synthesize_demo_surface("sine", n=32)
        base = dd.compute_micro_stats("base", sine_sz, sine_h, rough_map=sine_r).to_mstat()

        # Multi-word name normalized with underscores (matching Rust from_mstat).
        multi = base.replace("name base\n", "name foo bar baz\n")
        parsed_multi = dd.parse_mstat(multi)
        self.assertEqual(parsed_multi.name, "foo_bar_baz")

        # "-" name maps to empty string (matching Rust from_mstat).
        dash = base.replace("name base\n", "name -\n")
        self.assertEqual(dd.parse_mstat(dash).name, "")

        bad_cases = [
            ("inf size_m", base.replace(f"size_m {sine_sz:.6f}", "size_m inf")),
            ("nan slope", base.replace("slope ", "slope nan ", 1).replace("slope nan ", "slope nan ", 1)),
            ("zero size_m", base.replace(f"size_m {sine_sz:.6f}", "size_m 0.0")),
            ("negative size_m", base.replace(f"size_m {sine_sz:.6f}", "size_m -0.5")),
            ("negative rough_mean", base.replace("rough " + base.split("rough ")[1].splitlines()[0], "rough -0.1 0.0")),
            ("negative rough_std", base.replace("rough " + base.split("rough ")[1].splitlines()[0], "rough 0.2 -0.1")),
            ("negative mink area", base.replace("mink 0.50 " + base.split("mink 0.50 ")[1].splitlines()[0], "mink 0.50 -5.0 1.0 0.0")),
            ("mink area > 1", base.replace("mink 0.50 " + base.split("mink 0.50 ")[1].splitlines()[0], "mink 0.50 1.5 1.0 0.0")),
            ("negative mink perimeter", base.replace("mink 0.50 " + base.split("mink 0.50 ")[1].splitlines()[0], "mink 0.50 0.5 -1.0 0.0")),
            ("mink threshold < 0", base.replace("mink 0.15 ", "mink -0.1 ", 1)),
            ("mink threshold > 1", base.replace("mink 0.85 ", "mink 1.2 ", 1)),
            ("inf in octaves", base.replace("octaves " + base.split("octaves ")[1].splitlines()[0], "octaves 0.0 inf 0.0 0.0")),
        ]
        # Replace slope line cleanly for nan check.
        slope_line = next(ln for ln in base.splitlines() if ln.startswith("slope "))
        bad_cases[1] = ("nan slope", base.replace(slope_line, "slope nan 0.1 0.0 2.0"))

        for label, bad_text in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    dd.parse_mstat(bad_text)

    def test_compute_micro_stats_sanitizes_non_finite_inputs(self) -> None:
        n = 16
        h_data = [
            0.05 * math.sin(2.0 * math.pi * x / n)
            for _y in range(n)
            for x in range(n)
        ]
        h_data[3] = float("nan")
        h_data[19] = float("inf")
        h_data[42] = float("-inf")

        r_data = [0.4] * (n * n)
        r_data[5] = float("nan")
        r_data[21] = float("inf")
        r_data[37] = float("-inf")

        stats = dd.compute_micro_stats(
            "dirty_inputs",
            0.5,
            height_map=dd.ScalarMap(n, n, h_data),
            rough_map=dd.ScalarMap(n, n, r_data),
        )
        for val in (
            stats.slope_mean,
            stats.slope_std,
            stats.slope_skew,
            stats.slope_kurtosis,
            stats.rough_mean,
            stats.rough_std,
            *stats.azimuth_hist,
            *stats.tilt_hist,
            *stats.relief_quantiles,
            *stats.octave_slope_var,
        ):
            self.assertTrue(math.isfinite(val))
        for q in stats.relief_quantiles:
            self.assertGreaterEqual(q, 0.0)
            self.assertLessEqual(q, 1.0)
        self.assertEqual(stats.relief_quantiles, sorted(stats.relief_quantiles))
        for m in stats.minkowski:
            self.assertTrue(math.isfinite(m.area))
            self.assertTrue(math.isfinite(m.perimeter))
            self.assertTrue(math.isfinite(m.euler))
        # Non-finite roughness entries fall back to 0.5 cleanly without leaking NaN/Inf.
        self.assertGreaterEqual(stats.rough_mean, 0.4)
        self.assertLessEqual(stats.rough_mean, 0.402)

    def test_detect_srgb_normal_valid_linear_flat_and_rippled(self) -> None:
        n = 16
        # Valid linear flat (0.5, 0.5, 1.0)
        flat_raw = [(0.5, 0.5, 1.0)] * (n * n)
        d_flat = dd.detect_srgb_normal(flat_raw)
        self.assertFalse(d_flat["likely_srgb"])

        # Valid linear rippled tangent normal map
        rippled_raw = []
        for y in range(n):
            for x in range(n):
                sx = 0.35 * math.cos(2.0 * math.pi * x / n)
                sy = 0.25 * math.sin(2.0 * math.pi * y / n)
                nx, ny, nz = dd._normalize3(-sx, -sy, 1.0)
                rippled_raw.append((nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5))
        d_rip = dd.detect_srgb_normal(rippled_raw)
        self.assertFalse(d_rip["likely_srgb"])

        # Valid linear genuinely tilted plane (0.4, 0.4, z): mean_r/g > 0.62 but |n| == 1 already
        tx, ty, tz = dd._normalize3(0.4, 0.4, 1.0)
        tilted_raw = [(tx * 0.5 + 0.5, ty * 0.5 + 0.5, tz * 0.5 + 0.5)] * (n * n)
        d_tilt = dd.detect_srgb_normal(tilted_raw)
        self.assertFalse(d_tilt["likely_srgb"])

        # CLI produces zero warning on valid linear rippled normal map
        script = SCRIPT_DIR / "distill_datasets.py"
        with tempfile.TemporaryDirectory() as tmp:
            n_path = Path(tmp) / "lin_nor_gl.ppm"
            _write_ppm_p6(
                n_path,
                n,
                n,
                [
                    (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
                    for r, g, b in rippled_raw
                ],
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--normal",
                    str(n_path),
                    "--name",
                    "lin_rippled",
                    "--license",
                    "CC0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("WARNING:", proc.stderr)
            self.assertNotIn("# warning: normal_map_likely_srgb", proc.stdout)

    def test_detect_srgb_normal_and_linearize_normal_cli(self) -> None:
        def linear_to_srgb(c: float) -> float:
            c = max(0.0, min(1.0, c))
            if c <= 0.0031308:
                return 12.92 * c
            return 1.055 * (c ** (1.0 / 2.4)) - 0.055

        n = 16
        # Synthetic sRGB-encoded rippled normal map (exact zero mean in linear space)
        srgb_raw = []
        rgb_u8 = []
        for y in range(n):
            for x in range(n):
                sx = 0.25 * math.cos(2.0 * math.pi * x / n)
                sy = 0.25 * math.sin(2.0 * math.pi * y / n)
                nx, ny, nz = dd._normalize3(-sx, -sy, 1.0)
                sr = linear_to_srgb(nx * 0.5 + 0.5)
                sg = linear_to_srgb(ny * 0.5 + 0.5)
                sb = linear_to_srgb(nz * 0.5 + 0.5)
                srgb_raw.append((sr, sg, sb))
                rgb_u8.append((int(round(sr * 255)), int(round(sg * 255)), int(round(sb * 255))))

        diag = dd.detect_srgb_normal(srgb_raw)
        self.assertTrue(diag["likely_srgb"])
        self.assertGreater(diag["raw_mean_rgb"][0], 0.62)
        self.assertGreater(diag["raw_mean_rgb"][1], 0.62)
        self.assertLess(abs(diag["lin_mean_n"][0]), 1e-2)
        self.assertLess(abs(diag["lin_mean_n"][1]), 1e-2)
        self.assertAlmostEqual(diag["lin_mean_len"], 1.0, delta=1e-2)

        script = SCRIPT_DIR / "distill_datasets.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            n_path = tmp_path / "srgb_nor_gl.ppm"
            _write_ppm_p6(n_path, n, n, rgb_u8)

            # 1) Detection-only run warns loudly on stderr and writes `# warning: normal_map_likely_srgb`
            proc_warn = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--normal",
                    str(n_path),
                    "--name",
                    "srgb_test",
                    "--license",
                    "CC0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_warn.returncode, 0, msg=proc_warn.stderr)
            self.assertIn("WARNING:", proc_warn.stderr)
            self.assertIn("normal_map_likely_srgb", proc_warn.stderr)
            self.assertIn("# warning: normal_map_likely_srgb", proc_warn.stdout)
            parsed_warn = dd.parse_mstat(proc_warn.stdout)
            self.assertTrue(any("normal_map_likely_srgb" in w for w in parsed_warn.warnings))

            # 2) `--linearize-normal` recovers exact zero-mean nx, ny and unit nz without warning
            proc_fix = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--normal",
                    str(n_path),
                    "--linearize-normal",
                    "--name",
                    "srgb_fixed",
                    "--license",
                    "CC0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_fix.returncode, 0, msg=proc_fix.stderr)
            self.assertNotIn("WARNING:", proc_fix.stderr)
            self.assertNotIn("# warning: normal_map_likely_srgb", proc_fix.stdout)
            self.assertIn("sRGB->linear applied", proc_fix.stdout)

            # Direct library recovery check on rippled sRGB normal map (matches original linear normals)
            recovered_rip = dd.load_normal_map(n_path, linearize=True)
            rip_nx = sum(v[0] for v in recovered_rip.data) / len(recovered_rip.data)
            rip_ny = sum(v[1] for v in recovered_rip.data) / len(recovered_rip.data)
            rip_nz = sum(v[2] for v in recovered_rip.data) / len(recovered_rip.data)
            expected_nz = sum(
                dd._normalize3(
                    -0.25 * math.cos(2.0 * math.pi * x / n),
                    -0.25 * math.sin(2.0 * math.pi * y / n),
                    1.0,
                )[2]
                for y in range(n)
                for x in range(n)
            ) / float(n * n)
            self.assertAlmostEqual(rip_nx, 0.0, delta=1e-2)
            self.assertAlmostEqual(rip_ny, 0.0, delta=1e-2)
            self.assertAlmostEqual(rip_nz, expected_nz, delta=1e-2)

            # Direct library recovery check on flat sRGB normal (188, 188, 255)
            flat_path = tmp_path / "srgb_flat_nor_gl.ppm"
            _write_ppm_p6(flat_path, 4, 4, [(188, 188, 255)] * 16)
            recovered = dd.load_normal_map(flat_path, linearize=True)
            mean_nx = sum(v[0] for v in recovered.data) / len(recovered.data)
            mean_ny = sum(v[1] for v in recovered.data) / len(recovered.data)
            mean_nz = sum(v[2] for v in recovered.data) / len(recovered.data)
            self.assertAlmostEqual(mean_nx, 0.0, delta=1e-2)
            self.assertAlmostEqual(mean_ny, 0.0, delta=1e-2)
            self.assertAlmostEqual(mean_nz, 1.0, delta=1e-2)

            # Also assert CLI-recovered `.mstat` slope_mean is far lower than raw sRGB-biased run
            parsed_fix = dd.parse_mstat(proc_fix.stdout)
            self.assertLess(parsed_fix.slope_mean, parsed_warn.slope_mean)
            self.assertAlmostEqual(parsed_fix.tilt_hist[0], 0.0, delta=0.5)
            self.assertGreater(parsed_fix.slope_mean, 0.0)
            self.assertLess(parsed_fix.slope_mean, 0.30)


if __name__ == "__main__":
    unittest.main()
