#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Offline dataset distiller for MapSynth `.mstat 1` micro-surface profiles.

Zero mandatory external dependencies (pure Python 3 stdlib). Supports:
  - PGM (P2/P5), PPM (P3/P6), PFM (Pf/PF), RAW little-endian float32, and CSV.
  - Optional Pillow support for PNG/JPEG/TIFF/BMP/WebP when installed.
  - Built-in `--self-demo` synthetic canonical surfaces (`sine`,
    `faceted_crystal`, `cracked_clay`, `weave_grid`).
  - Batch directory / JSON manifest processing with Markdown or JSON summaries.
  - Strict provenance & license guard (no raw scan images copied or bundled).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

MINKOWSKI_THRESHOLDS: Tuple[float, ...] = (0.15, 0.30, 0.50, 0.70, 0.85)
AZIMUTH_BINS = 16
TILT_BINS = 8
RELIEF_BINS = 8
OCTAVE_COUNT = 4

ALLOWED_LICENSES: Tuple[str, ...] = (
    "CC0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "MIT",
    "MPL-2.0",
    "Apache-2.0",
    "BSD-3-Clause",
    "Public-Domain",
    "Academic-NonCommercial-Warn",
)

_ALLOWED_LICENSE_SET = frozenset(ALLOWED_LICENSES)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_HEIGHT_TOKENS = ("_height", "_disp", "_displacement", "_depth", "_hgt", "_z")
_NORMAL_TOKENS = ("_nor_gl", "_normal_gl", "_normal", "_nor", "_nrm")
_ROUGH_TOKENS = ("_roughness", "_rough", "_rgh")
_SUPPORTED_EXTS = {
    ".pgm",
    ".ppm",
    ".pfm",
    ".raw",
    ".f32",
    ".bin",
    ".csv",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ScalarMap:
    width: int
    height: int
    data: List[float]  # row-major length width * height

    def at(self, x: int, y: int) -> float:
        return self.data[(y % self.height) * self.width + (x % self.width)]

    def sample(self, x: float, y: float) -> float:
        """Periodic bilinear sample at texel coordinates (matches `src/field.rs`)."""
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        ix0 = int(x0)
        iy0 = int(y0)
        a = self.at(ix0, iy0) + (self.at(ix0 + 1, iy0) - self.at(ix0, iy0)) * fx
        b = self.at(ix0, iy0 + 1) + (self.at(ix0 + 1, iy0 + 1) - self.at(ix0, iy0 + 1)) * fx
        return a + (b - a) * fy


@dataclass
class VectorMap:
    width: int
    height: int
    data: List[Tuple[float, float, float]]  # row-major unit/raw RGB vectors

    def at(self, x: int, y: int) -> Tuple[float, float, float]:
        return self.data[(y % self.height) * self.width + (x % self.width)]


@dataclass
class MinkowskiLevel:
    threshold: float
    area: float
    perimeter: float
    euler: float


@dataclass
class MicroStats:
    name: str
    size_m: float
    slope_mean: float
    slope_std: float
    slope_skew: float
    slope_kurtosis: float
    rough_mean: float
    rough_std: float
    azimuth_hist: List[float]
    tilt_hist: List[float]
    relief_quantiles: List[float]
    octave_slope_var: List[float]
    minkowski: List[MinkowskiLevel]
    source: str = ""
    license: str = ""
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_mstat(self) -> str:
        lines: List[str] = []
        if self.source:
            lines.append(f"# source: {_clean_comment(self.source)}")
        if self.license:
            lines.append(f"# license: {self.license}")
            if self.license == "Academic-NonCommercial-Warn":
                lines.append(
                    "# warning: academic/non-commercial source; stats only, do not bundle raw assets"
                )
        for warn in self.warnings:
            lines.append(f"# warning: {_clean_comment(warn)}")
        for note in self.notes:
            lines.append(f"# note: {_clean_comment(note)}")

        safe_name = sanitize_name(self.name)
        lines.append("mstat 1")
        lines.append(f"name {safe_name}")
        lines.append(f"size_m {_fmt(self.size_m)}")
        lines.append(
            f"slope {_fmt(self.slope_mean)} {_fmt(self.slope_std)} "
            f"{_fmt(self.slope_skew)} {_fmt(self.slope_kurtosis)}"
        )
        lines.append(f"rough {_fmt(self.rough_mean)} {_fmt(self.rough_std)}")
        lines.append("azimuth " + " ".join(_fmt(v) for v in self.azimuth_hist))
        lines.append("tilt " + " ".join(_fmt(v) for v in self.tilt_hist))
        lines.append("relief " + " ".join(_fmt(v) for v in self.relief_quantiles))
        lines.append("octaves " + " ".join(_fmt(v) for v in self.octave_slope_var))
        for m in self.minkowski:
            lines.append(
                f"mink {_fmt(m.threshold, 2)} {_fmt(m.area)} "
                f"{_fmt(m.perimeter)} {_fmt(m.euler)}"
            )
        return "\n".join(lines) + "\n"

    def to_summary_dict(self) -> dict:
        return {
            "name": sanitize_name(self.name),
            "size_m": round(self.size_m, 6),
            "slope_mean": round(self.slope_mean, 6),
            "slope_std": round(self.slope_std, 6),
            "slope_skew": round(self.slope_skew, 6),
            "slope_kurtosis": round(self.slope_kurtosis, 6),
            "rough_mean": round(self.rough_mean, 6),
            "rough_std": round(self.rough_std, 6),
            "euler_mid": round(self.minkowski[2].euler, 4),
            "source": self.source,
            "license": self.license,
        }


# ---------------------------------------------------------------------------
# Helpers & Provenance Guard
# ---------------------------------------------------------------------------

def _fmt(v: float, digits: int = 6) -> str:
    if not math.isfinite(v):
        v = 0.0
    if abs(v) < 1e-12:
        v = 0.0
    return f"{v:.{digits}f}"


def _clean_comment(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def sanitize_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name.strip()).strip("_")
    return cleaned or "unnamed"


def validate_license(license_tag: str) -> str:
    tag = (license_tag or "").strip()
    if tag not in _ALLOWED_LICENSE_SET:
        allowed = ", ".join(ALLOWED_LICENSES)
        raise ValueError(
            f"Unsupported or proprietary license tag {tag!r}. Allowed tags: {allowed}"
        )
    if tag == "Academic-NonCommercial-Warn":
        print(
            "WARNING: license 'Academic-NonCommercial-Warn' — emitting .mstat "
            "statistics only; do NOT copy, commit, or ship raw scan images.",
            file=sys.stderr,
        )
    return tag


def _parse_finite_float(tok: str, label: str) -> float:
    val = float(tok)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float {tok!r} for {label}")
    return val


def parse_mstat(text: str) -> MicroStats:
    """Parse `.mstat 1` text back into a `MicroStats` instance."""
    version_seen = False
    name = "unnamed"
    size_m = 1.0
    slope = (0.0, 0.0, 0.0, 0.0)
    rough = (0.5, 0.0)
    azimuth: List[float] = []
    tilt: List[float] = []
    relief: List[float] = []
    octaves: List[float] = []
    minkowski: List[MinkowskiLevel] = []
    source = ""
    license_tag = ""
    notes: List[str] = []
    warnings: List[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if body.startswith("source:"):
                source = body[len("source:"):].strip()
            elif body.startswith("license:"):
                license_tag = body[len("license:"):].strip()
            elif body.startswith("warning:"):
                msg = body[len("warning:"):].strip()
                if msg and not msg.startswith("academic/non-commercial source;"):
                    warnings.append(msg)
            elif body.startswith("note:"):
                notes.append(body[len("note:"):].strip())
            continue

        parts = line.split()
        key = parts[0]
        if key == "mstat":
            if len(parts) != 2 or parts[1] != "1":
                raise ValueError(f"Unsupported mstat header: {line!r}")
            version_seen = True
        elif key == "name":
            if len(parts) < 2:
                raise ValueError(f"Invalid name line: {line!r}")
            joined = "_".join(parts[1:])
            name = "" if joined == "-" else joined
        elif key == "size_m":
            if len(parts) != 2:
                raise ValueError(f"Invalid size_m line: {line!r}")
            size_m = _parse_finite_float(parts[1], "size_m")
            if size_m <= 0.0:
                raise ValueError(f"size_m must be positive, got {size_m!r}")
        elif key == "slope":
            if len(parts) != 5:
                raise ValueError(f"Invalid slope line: {line!r}")
            slope = tuple(_parse_finite_float(x, "slope") for x in parts[1:])  # type: ignore[assignment]
        elif key == "rough":
            if len(parts) != 3:
                raise ValueError(f"Invalid rough line: {line!r}")
            rough_mean = _parse_finite_float(parts[1], "rough_mean")
            rough_std = _parse_finite_float(parts[2], "rough_std")
            if rough_mean < 0.0:
                raise ValueError(f"rough_mean must be non-negative, got {rough_mean!r}")
            if rough_std < 0.0:
                raise ValueError(f"rough_std must be non-negative, got {rough_std!r}")
            rough = (rough_mean, rough_std)
        elif key == "azimuth":
            azimuth = [_parse_finite_float(x, "azimuth") for x in parts[1:]]
            if len(azimuth) != AZIMUTH_BINS:
                raise ValueError(f"Expected {AZIMUTH_BINS} azimuth bins, got {len(azimuth)}")
        elif key == "tilt":
            tilt = [_parse_finite_float(x, "tilt") for x in parts[1:]]
            if len(tilt) != TILT_BINS:
                raise ValueError(f"Expected {TILT_BINS} tilt bins, got {len(tilt)}")
        elif key == "relief":
            relief = [_parse_finite_float(x, "relief") for x in parts[1:]]
            if len(relief) != RELIEF_BINS:
                raise ValueError(f"Expected {RELIEF_BINS} relief quantiles, got {len(relief)}")
        elif key == "octaves":
            octaves = [_parse_finite_float(x, "octaves") for x in parts[1:]]
            if len(octaves) != OCTAVE_COUNT:
                raise ValueError(f"Expected {OCTAVE_COUNT} octaves, got {len(octaves)}")
        elif key == "mink":
            if len(parts) != 5:
                raise ValueError(f"Invalid mink line: {line!r}")
            threshold = _parse_finite_float(parts[1], "mink.threshold")
            area = _parse_finite_float(parts[2], "mink.area")
            perimeter = _parse_finite_float(parts[3], "mink.perimeter")
            euler = _parse_finite_float(parts[4], "mink.euler")
            if not (0.0 <= threshold <= 1.0):
                raise ValueError(f"mink threshold must be in [0.0, 1.0], got {threshold!r}")
            if not (0.0 <= area <= 1.0):
                raise ValueError(f"mink area must be in [0.0, 1.0], got {area!r}")
            if perimeter < 0.0:
                raise ValueError(f"mink perimeter must be non-negative, got {perimeter!r}")
            minkowski.append(
                MinkowskiLevel(
                    threshold=threshold,
                    area=area,
                    perimeter=perimeter,
                    euler=euler,
                )
            )
        else:
            raise ValueError(f"Unknown mstat directive: {key!r}")

    if not version_seen:
        raise ValueError("Missing 'mstat 1' header")
    if len(azimuth) != AZIMUTH_BINS:
        raise ValueError("Missing azimuth histogram")
    if len(tilt) != TILT_BINS:
        raise ValueError("Missing tilt histogram")
    if len(relief) != RELIEF_BINS:
        raise ValueError("Missing relief quantiles")
    if len(octaves) != OCTAVE_COUNT:
        raise ValueError("Missing octave slope variances")
    if len(minkowski) != len(MINKOWSKI_THRESHOLDS):
        raise ValueError(f"Expected {len(MINKOWSKI_THRESHOLDS)} mink lines, got {len(minkowski)}")

    return MicroStats(
        name=name,
        size_m=size_m,
        slope_mean=slope[0],
        slope_std=slope[1],
        slope_skew=slope[2],
        slope_kurtosis=slope[3],
        rough_mean=rough[0],
        rough_std=rough[1],
        azimuth_hist=azimuth,
        tilt_hist=tilt,
        relief_quantiles=relief,
        octave_slope_var=octaves,
        minkowski=minkowski,
        source=source,
        license=license_tag,
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Pure-stdlib Image Readers (PGM / PPM / PFM / RAW f32 / CSV + optional PIL)
# ---------------------------------------------------------------------------

def _read_netpbm_tokens(data: bytes, count: int) -> Tuple[List[bytes], int]:
    """Read `count` whitespace-delimited ASCII header tokens, skipping `#` comments."""
    tokens: List[bytes] = []
    n = len(data)
    pos = 0
    while len(tokens) < count:
        while pos < n:
            b = data[pos]
            if b in (9, 10, 11, 12, 13, 32):
                pos += 1
            elif b == 35:  # '#'
                while pos < n and data[pos] != 10:
                    pos += 1
            else:
                break
        if pos >= n:
            raise ValueError("Unexpected EOF in Netpbm header")
        start = pos
        while pos < n and data[pos] not in (9, 10, 11, 12, 13, 32, 35):
            pos += 1
        tokens.append(data[start:pos])
    # Consume exactly one whitespace byte after header for binary formats
    if pos < n and data[pos] in (9, 10, 11, 12, 13, 32):
        pos += 1
    return tokens, pos


def _read_ascii_numbers(data: bytes, pos: int) -> List[int]:
    out: List[int] = []
    n = len(data)
    while pos < n:
        b = data[pos]
        if b in (9, 10, 11, 12, 13, 32):
            pos += 1
        elif b == 35:
            while pos < n and data[pos] != 10:
                pos += 1
        else:
            start = pos
            while pos < n and data[pos] not in (9, 10, 11, 12, 13, 32, 35):
                pos += 1
            out.append(int(data[start:pos]))
    return out


def _read_netpbm_or_pfm(path: Path) -> Tuple[int, int, int, List[float]]:
    """Return `(width, height, channels, normalized_floats)` row-major top-to-bottom."""
    raw = path.read_bytes()
    if len(raw) < 2:
        raise ValueError(f"File too short to be Netpbm/PFM: {path}")
    magic = raw[:2]

    if magic in (b"Pf", b"PF"):
        tokens, pos = _read_netpbm_tokens(raw, 4)
        w = int(tokens[1])
        h = int(tokens[2])
        scale = float(tokens[3])
        if w <= 0 or h <= 0 or scale == 0.0:
            raise ValueError(f"Invalid PFM header in {path}")
        ch = 1 if magic == b"Pf" else 3
        endian = "<" if scale < 0.0 else ">"
        abs_scale = abs(scale)
        expected = w * h * ch * 4
        payload = raw[pos : pos + expected]
        if len(payload) < expected:
            raise ValueError(f"Truncated PFM payload in {path}")
        vals = list(struct.unpack(f"{endian}{w * h * ch}f", payload))
        # Netpbm PFM stores rows bottom-to-top; flip to top-to-bottom
        row_len = w * ch
        flipped: List[float] = [0.0] * len(vals)
        for y in range(h):
            src_y = h - 1 - y
            src_off = src_y * row_len
            dst_off = y * row_len
            flipped[dst_off : dst_off + row_len] = [v * abs_scale for v in vals[src_off : src_off + row_len]]
        return w, h, ch, flipped

    if magic in (b"P2", b"P3", b"P5", b"P6"):
        tokens, pos = _read_netpbm_tokens(raw, 4)
        w = int(tokens[1])
        h = int(tokens[2])
        maxval = int(tokens[3])
        if w <= 0 or h <= 0 or not (1 <= maxval <= 65535):
            raise ValueError(f"Invalid Netpbm header in {path}")
        ch = 1 if magic in (b"P2", b"P5") else 3
        total = w * h * ch
        inv = 1.0 / float(maxval)

        if magic in (b"P2", b"P3"):
            ints = _read_ascii_numbers(raw, pos)
            if len(ints) < total:
                raise ValueError(f"Truncated ASCII Netpbm payload in {path}")
            return w, h, ch, [float(v) * inv for v in ints[:total]]

        if maxval <= 255:
            payload = raw[pos : pos + total]
            if len(payload) < total:
                raise ValueError(f"Truncated binary Netpbm payload in {path}")
            return w, h, ch, [float(v) * inv for v in payload]

        expected = total * 2
        payload = raw[pos : pos + expected]
        if len(payload) < expected:
            raise ValueError(f"Truncated 16-bit binary Netpbm payload in {path}")
        vals16 = struct.unpack(f">{total}H", payload)
        return w, h, ch, [float(v) * inv for v in vals16]

    raise ValueError(f"Unsupported Netpbm/PFM magic {magic!r} in {path}")


def _read_csv_scalar(path: Path) -> ScalarMap:
    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            cleaned = [c.strip() for c in row if c.strip() and not c.strip().startswith("#")]
            if not cleaned:
                continue
            rows.append([float(c) for c in cleaned])
    if not rows:
        raise ValueError(f"Empty CSV height/roughness file: {path}")
    w = len(rows[0])
    if any(len(r) != w for r in rows):
        raise ValueError(f"Ragged CSV matrix in {path}")
    flat: List[float] = []
    for r in rows:
        flat.extend(r)
    return ScalarMap(width=w, height=len(rows), data=flat)


def _read_raw_f32(
    path: Path, width: Optional[int], height: Optional[int], channels: int
) -> Tuple[int, int, int, List[float]]:
    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError(
            f"RAW float32 file {path} requires explicit positive --width and --height"
        )
    raw = path.read_bytes()
    total = width * height * channels
    expected = total * 4
    if len(raw) < expected:
        raise ValueError(
            f"RAW file {path} too small: expected {expected} bytes for "
            f"{width}x{height}x{channels} float32, got {len(raw)}"
        )
    vals = list(struct.unpack(f"<{total}f", raw[:expected]))
    return width, height, channels, vals


def _read_with_pillow(path: Path, want_rgb: bool) -> Tuple[int, int, int, List[float]]:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Reading {path.suffix} requires optional Pillow (pip install pillow), "
            "or convert the input to PGM/PPM/PFM/RAW float32."
        ) from exc

    with Image.open(path) as img:
        w, h = img.size
        if want_rgb:
            rgb = img.convert("RGB")
            px = list(rgb.getdata())
            data: List[float] = []
            for r, g, b in px:
                data.extend((r / 255.0, g / 255.0, b / 255.0))
            return w, h, 3, data
        mode = img.mode
        if mode in ("I;16", "I;16B", "I;16L", "I"):
            px = list(img.getdata())
            scale = 65535.0 if max(px, default=1) > 255 else 255.0
            return w, h, 1, [float(v) / scale for v in px]
        if mode == "F":
            px = list(img.getdata())
            return w, h, 1, [float(v) for v in px]
        gray = img.convert("L")
        return w, h, 1, [float(v) / 255.0 for v in gray.getdata()]


def load_scalar_map(
    path: Path, width: Optional[int] = None, height: Optional[int] = None
) -> ScalarMap:
    ext = path.suffix.lower()
    if ext in (".pgm", ".ppm", ".pfm"):
        w, h, ch, vals = _read_netpbm_or_pfm(path)
        if ch == 1:
            return ScalarMap(w, h, vals)
        gray = [
            0.2126 * vals[i] + 0.7152 * vals[i + 1] + 0.0722 * vals[i + 2]
            for i in range(0, len(vals), 3)
        ]
        return ScalarMap(w, h, gray)
    if ext in (".raw", ".f32", ".bin"):
        w, h, _, vals = _read_raw_f32(path, width, height, 1)
        return ScalarMap(w, h, vals)
    if ext == ".csv":
        return _read_csv_scalar(path)
    w, h, _, vals = _read_with_pillow(path, want_rgb=False)
    return ScalarMap(w, h, vals)


def srgb_to_linear(c: float) -> float:
    """Exact IEC 61966-2-1 piecewise sRGB -> linear transfer."""
    if not math.isfinite(c):
        return 0.0
    c = max(0.0, min(1.0, c))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def detect_srgb_normal(normals_raw: Sequence[Tuple[float, float, float]]) -> dict:
    """Detect whether unsigned tangent-space RGB normals look sRGB-encoded.

    Compares mean `(nx, ny, nz)` and vector length deviation (`mean(||n| - 1|)`)
    in as-read `[0, 1] -> [-1, 1]` space against sRGB-linearized
    `srgb_to_linear(c) -> [-1, 1]` space.
    """
    finite = [
        (r, g, b)
        for r, g, b in normals_raw
        if math.isfinite(r) and math.isfinite(g) and math.isfinite(b)
    ]
    if not finite:
        return {
            "likely_srgb": False,
            "already_signed": False,
            "raw_mean_rgb": (0.0, 0.0, 0.0),
            "raw_mean_n": (0.0, 0.0, 1.0),
            "raw_mean_len": 1.0,
            "raw_len_dev": 0.0,
            "lin_mean_n": (0.0, 0.0, 1.0),
            "lin_mean_len": 1.0,
            "lin_len_dev": 0.0,
        }

    already_signed = any(min(r, g, b) < -1e-4 for r, g, b in finite)
    n = float(len(finite))
    if already_signed:
        sr = sg = sb = sl = sd = 0.0
        for nx, ny, nz in finite:
            sr += nx
            sg += ny
            sb += nz
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            sl += ln
            sd += abs(ln - 1.0)
        mean_n = (sr / n, sg / n, sb / n)
        mean_len = sl / n
        len_dev = sd / n
        return {
            "likely_srgb": False,
            "already_signed": True,
            "raw_mean_rgb": mean_n,
            "raw_mean_n": mean_n,
            "raw_mean_len": mean_len,
            "raw_len_dev": len_dev,
            "lin_mean_n": mean_n,
            "lin_mean_len": mean_len,
            "lin_len_dev": len_dev,
        }

    sum_r = sum_g = sum_b = 0.0
    sum_rnx = sum_rny = sum_rnz = 0.0
    sum_rlen = sum_rdev = 0.0
    sum_lnx = sum_lny = sum_lnz = 0.0
    sum_llen = sum_ldev = 0.0

    for r, g, b in finite:
        sum_r += r
        sum_g += g
        sum_b += b

        rnx = r * 2.0 - 1.0
        rny = g * 2.0 - 1.0
        rnz = b * 2.0 - 1.0
        rlen = math.sqrt(rnx * rnx + rny * rny + rnz * rnz)
        sum_rnx += rnx
        sum_rny += rny
        sum_rnz += rnz
        sum_rlen += rlen
        sum_rdev += abs(rlen - 1.0)

        lnx = srgb_to_linear(r) * 2.0 - 1.0
        lny = srgb_to_linear(g) * 2.0 - 1.0
        lnz = srgb_to_linear(b) * 2.0 - 1.0
        llen = math.sqrt(lnx * lnx + lny * lny + lnz * lnz)
        sum_lnx += lnx
        sum_lny += lny
        sum_lnz += lnz
        sum_llen += llen
        sum_ldev += abs(llen - 1.0)

    raw_mean_rgb = (sum_r / n, sum_g / n, sum_b / n)
    raw_mean_n = (sum_rnx / n, sum_rny / n, sum_rnz / n)
    raw_mean_len = sum_rlen / n
    raw_len_dev = sum_rdev / n
    lin_mean_n = (sum_lnx / n, sum_lny / n, sum_lnz / n)
    lin_mean_len = sum_llen / n
    lin_len_dev = sum_ldev / n

    raw_xy_bias = abs(raw_mean_n[0]) + abs(raw_mean_n[1])
    lin_xy_bias = abs(lin_mean_n[0]) + abs(lin_mean_n[1])
    likely_srgb = (
        raw_mean_rgb[0] > 0.62
        and raw_mean_rgb[1] > 0.62
        and lin_xy_bias < raw_xy_bias * 0.5
        and (raw_xy_bias - lin_xy_bias) > 0.15
        and lin_len_dev < raw_len_dev - 0.03
    )

    return {
        "likely_srgb": likely_srgb,
        "already_signed": False,
        "raw_mean_rgb": raw_mean_rgb,
        "raw_mean_n": raw_mean_n,
        "raw_mean_len": raw_mean_len,
        "raw_len_dev": raw_len_dev,
        "lin_mean_n": lin_mean_n,
        "lin_mean_len": lin_mean_len,
        "lin_len_dev": lin_len_dev,
    }


def _format_srgb_normal_warning(diag: dict, path: Optional[Path] = None) -> str:
    r, g, _b = diag["raw_mean_rgb"]
    rnx, rny, _rnz = diag["raw_mean_n"]
    lnx, lny, _lnz = diag["lin_mean_n"]
    label = f" ({path.name})" if path is not None else ""
    return (
        f"normal_map_likely_srgb{label}: mean_rgb=({r:.3f},{g:.3f}) "
        f"raw_xy=({rnx:+.3f},{rny:+.3f}) raw_len_dev={diag['raw_len_dev']:.3f} -> "
        f"linear_xy=({lnx:+.3f},{lny:+.3f}) linear_len_dev={diag['lin_len_dev']:.3f}; "
        "re-run with --linearize-normal"
    )


def load_normal_map(
    path: Path,
    width: Optional[int] = None,
    height: Optional[int] = None,
    linearize: bool = False,
    diagnostics: Optional[dict] = None,
) -> VectorMap:
    ext = path.suffix.lower()
    if ext in (".ppm", ".pfm"):
        w, h, ch, vals = _read_netpbm_or_pfm(path)
        if ch != 3:
            raise ValueError(f"Expected 3-channel normal map in {path}, got {ch} channel(s)")
    elif ext in (".raw", ".f32", ".bin"):
        w, h, _, vals = _read_raw_f32(path, width, height, 3)
    else:
        w, h, _, vals = _read_with_pillow(path, want_rgb=True)

    raw_triplets: List[Tuple[float, float, float]] = [
        (vals[i], vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)
    ]
    diag = detect_srgb_normal(raw_triplets)
    if diagnostics is not None:
        diagnostics.update(diag)

    if diag["likely_srgb"] and not linearize:
        print(
            f"WARNING: {_format_srgb_normal_warning(diag, path)}",
            file=sys.stderr,
        )

    # Detect [0, 1] encoded tangent-space normals vs already signed [-1, 1]
    decode_unsigned = not diag["already_signed"]

    vecs: List[Tuple[float, float, float]] = []
    for r, g, b in raw_triplets:
        if decode_unsigned:
            if linearize:
                r = srgb_to_linear(r)
                g = srgb_to_linear(g)
                b = srgb_to_linear(b)
            nx = r * 2.0 - 1.0
            ny = g * 2.0 - 1.0
            nz = b * 2.0 - 1.0
        else:
            nx, ny, nz = r, g, b
        vecs.append(_normalize3(nx, ny, max(nz, 1e-4)))
    return VectorMap(w, h, vecs)


def _normalize3(x: float, y: float, z: float) -> Tuple[float, float, float]:
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-8 or not math.isfinite(length):
        return (0.0, 0.0, 1.0)
    return (x / length, y / length, z / length)


def downsample_scalar(smap: ScalarMap, max_dim: int) -> ScalarMap:
    """Box-downsample iteratively until `max(width, height) <= max_dim`."""
    cur = smap
    while max(cur.width, cur.height) > max_dim and cur.width >= 2 and cur.height >= 2:
        nw = max(1, cur.width // 2)
        nh = max(1, cur.height // 2)
        out: List[float] = []
        for y in range(nh):
            y0 = y * 2
            y1 = min(cur.height - 1, y0 + 1)
            for x in range(nw):
                x0 = x * 2
                x1 = min(cur.width - 1, x0 + 1)
                v = 0.25 * (
                    cur.data[y0 * cur.width + x0]
                    + cur.data[y0 * cur.width + x1]
                    + cur.data[y1 * cur.width + x0]
                    + cur.data[y1 * cur.width + x1]
                )
                out.append(v)
        cur = ScalarMap(nw, nh, out)
    return cur


def downsample_normals(vmap: VectorMap, max_dim: int) -> VectorMap:
    cur = vmap
    while max(cur.width, cur.height) > max_dim and cur.width >= 2 and cur.height >= 2:
        nw = max(1, cur.width // 2)
        nh = max(1, cur.height // 2)
        out: List[Tuple[float, float, float]] = []
        for y in range(nh):
            y0 = y * 2
            y1 = min(cur.height - 1, y0 + 1)
            for x in range(nw):
                x0 = x * 2
                x1 = min(cur.width - 1, x0 + 1)
                a = cur.data[y0 * cur.width + x0]
                b = cur.data[y0 * cur.width + x1]
                c = cur.data[y1 * cur.width + x0]
                d = cur.data[y1 * cur.width + x1]
                out.append(
                    _normalize3(
                        a[0] + b[0] + c[0] + d[0],
                        a[1] + b[1] + c[1] + d[1],
                        max(1e-4, a[2] + b[2] + c[2] + d[2]),
                    )
                )
        cur = VectorMap(nw, nh, out)
    return cur


def reconstruct_height_from_normals(
    normals: VectorMap, size_m: float, iterations: int = 120
) -> ScalarMap:
    """Periodic Gauss-Seidel Poisson height integration when only a normal map is given."""
    w, h = normals.width, normals.height
    dx = size_m / float(w)
    dy = size_m / float(h)
    gx = [0.0] * (w * h)
    gy = [0.0] * (w * h)
    for idx, (nx, ny, nz) in enumerate(normals.data):
        inv_z = 1.0 / max(nz, 0.05)
        gx[idx] = max(-8.0, min(8.0, -nx * inv_z))
        gy[idx] = max(-8.0, min(8.0, -ny * inv_z))

    div = [0.0] * (w * h)
    for y in range(h):
        ym = (y - 1) % h
        yp = (y + 1) % h
        for x in range(w):
            xm = (x - 1) % w
            xp = (x + 1) % w
            dgx = (gx[y * w + xp] - gx[y * w + xm]) / (2.0 * dx)
            dgy = (gy[yp * w + x] - gy[ym * w + x]) / (2.0 * dy)
            div[y * w + x] = dgx + dgy

    z = [0.0] * (w * h)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    denom = 2.0 * (inv_dx2 + inv_dy2)
    omega = 1.7
    for _ in range(iterations):
        for y in range(h):
            ym = (y - 1) % h
            yp = (y + 1) % h
            row = y * w
            row_m = ym * w
            row_p = yp * w
            for x in range(w):
                xm = (x - 1) % w
                xp = (x + 1) % w
                rhs = (
                    (z[row + xm] + z[row + xp]) * inv_dx2
                    + (z[row_m + x] + z[row_p + x]) * inv_dy2
                    - div[row + x]
                )
                target = rhs / denom
                z[row + x] = z[row + x] + omega * (target - z[row + x])
    mean_z = sum(z) / float(len(z))
    return ScalarMap(w, h, [v - mean_z for v in z])


# ---------------------------------------------------------------------------
# Core Statistics & Minkowski Functional Engine
# ---------------------------------------------------------------------------

def _gradients_from_height(
    hmap: ScalarMap, size_m: float
) -> Tuple[List[float], List[float]]:
    w, h = hmap.width, hmap.height
    dx = size_m / float(max(w, 1))
    dy = size_m / float(max(h, 1))
    inv_denom_x = 0.5 / dx if w >= 3 else (1.0 / dx if w == 2 else 0.0)
    inv_denom_y = 0.5 / dy if h >= 3 else (1.0 / dy if h == 2 else 0.0)
    d = hmap.data
    gx = [0.0] * (w * h)
    gy = [0.0] * (w * h)
    for y in range(h):
        ym = (y - 1) % h
        yp = (y + 1) % h
        row = y * w
        row_m = ym * w
        row_p = yp * w
        for x in range(w):
            xm = (x - 1) % w
            xp = (x + 1) % w
            if w >= 3:
                gx[row + x] = (d[row + xp] - d[row + xm]) * inv_denom_x
            elif w == 2:
                gx[row + x] = (d[row + xp] - d[row + x]) * inv_denom_x
            # Image rows increase downward; match OpenGL +Y-up normal convention in src/micro_stats.rs
            if h >= 3:
                gy[row + x] = (d[row_m + x] - d[row_p + x]) * inv_denom_y
            elif h == 2:
                gy[row + x] = (d[row + x] - d[row_p + x]) * inv_denom_y
    return gx, gy


def _normals_from_gradients(
    gx: Sequence[float], gy: Sequence[float]
) -> List[Tuple[float, float, float]]:
    return [_normalize3(-sx, -sy, 1.0) for sx, sy in zip(gx, gy)]


def _compute_slope_moments(
    gx: Sequence[float], gy: Sequence[float]
) -> Tuple[float, float, float, float]:
    """Compute `(slope_mean, slope_std, slope_skew, slope_kurtosis)` matching `src/micro_stats.rs`.

    - `slope_mean`: mean gradient magnitude `|∇h|`.
    - `slope_std`, `slope_skew`, `slope_kurtosis`: centered moments over pooled signed
      slope components `(∂h/∂x, ∂h/∂y)`.
    - `slope_kurtosis` is raw Pearson kurtosis (`m4 / m2^2`): Gaussian ≈ 3.0,
      uniform ≈ 1.8, flat-faceted crystals / sharp steps > 4.0, flat = 0.0.
    """
    n = len(gx)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0)

    slope_mean = sum(math.hypot(sx, sy) for sx, sy in zip(gx, gy)) / float(n)

    comp_count = float(2 * n)
    comp_mean = (sum(gx) + sum(gy)) / comp_count
    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    for s in gx:
        d = s - comp_mean
        d2 = d * d
        m2 += d2
        m3 += d2 * d
        m4 += d2 * d2
    for s in gy:
        d = s - comp_mean
        d2 = d * d
        m2 += d2
        m3 += d2 * d
        m4 += d2 * d2
    m2 /= comp_count
    m3 /= comp_count
    m4 /= comp_count
    if m2 <= 1e-18:
        return (0.0, 0.0, 0.0, 0.0)
    slope_std = math.sqrt(m2)
    slope_skew = m3 / (slope_std * m2)
    slope_kurtosis = m4 / (m2 * m2)

    return (slope_mean, slope_std, slope_skew, slope_kurtosis)


def _compute_orientation_hists(
    normals: Sequence[Tuple[float, float, float]]
) -> Tuple[List[float], List[float]]:
    az = [0.0] * AZIMUTH_BINS
    tilt = [0.0] * TILT_BINS
    az_total = 0.0
    inv_2pi = 1.0 / (2.0 * math.pi)
    inv_half_pi = 2.0 / math.pi

    for nx, ny, nz in normals:
        nz_c = min(1.0, max(0.0, nz))
        t = math.acos(nz_c)
        t_bin = min(TILT_BINS - 1, int(t * inv_half_pi * TILT_BINS))
        tilt[t_bin] += 1.0

        w = math.sin(t)
        if w > 1e-8:
            angle = math.atan2(ny, nx)
            if angle < 0.0:
                angle += 2.0 * math.pi
            a_bin = int(angle * inv_2pi * AZIMUTH_BINS) % AZIMUTH_BINS
            az[a_bin] += w
            az_total += w

    n = float(len(normals)) if normals else 1.0
    tilt_hist = [v / n for v in tilt]
    if az_total < 1e-12:
        az_hist = [1.0 / float(AZIMUTH_BINS)] * AZIMUTH_BINS
    else:
        az_hist = [v / az_total for v in az]
    return az_hist, tilt_hist


def _normalize_height(hmap: ScalarMap) -> Tuple[List[float], bool]:
    """Normalize height to `[0, 1]`; returns `(norm_values, is_flat)`."""
    if not hmap.data:
        return [], True
    lo = min(hmap.data)
    hi = max(hmap.data)
    span = hi - lo
    if span <= 1e-12:
        return [0.0] * len(hmap.data), True
    inv = 1.0 / span
    return [(v - lo) * inv for v in hmap.data], False


def _compute_relief_quantiles(norm_h: Sequence[float]) -> List[float]:
    if not norm_h:
        return [0.0] * RELIEF_BINS
    s = sorted(norm_h)
    n = len(s)
    out: List[float] = []
    for i in range(RELIEF_BINS):
        pos = ((i + 0.5) / float(RELIEF_BINS)) * float(n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - float(lo)
        out.append(s[lo] * (1.0 - frac) + s[hi] * frac)
    return out


def compute_minkowski_level(
    norm_h: Sequence[float],
    width: int,
    height: int,
    threshold: float,
) -> MinkowskiLevel:
    """Compute wrapping torus Minkowski functionals `(V, S, χ)` for `{h >= threshold}`.

    Uses exact 2x2 wrapping bit-quad counting (8-connected Euler number):
        χ = (Q1 - Q3 - 2 * QD) / 4.0
    """
    total = width * height
    if total == 0:
        return MinkowskiLevel(threshold, 0.0, 0.0, 0.0)

    mask = [1 if v >= threshold else 0 for v in norm_h]
    area = float(sum(mask)) / float(total)

    edges = 0
    q1 = 0
    q3 = 0
    qd = 0
    for y in range(height):
        yp = (y + 1) % height
        row = y * width
        row_p = yp * width
        for x in range(width):
            xp = (x + 1) % width
            a = mask[row + x]
            b = mask[row + xp]
            c = mask[row_p + x]
            d = mask[row_p + xp]
            if a != b:
                edges += 1
            if a != c:
                edges += 1
            s = a + b + c + d
            if s == 1:
                q1 += 1
            elif s == 3:
                q3 += 1
            elif s == 2 and a == d:
                qd += 1

    scale = math.sqrt(float(total))
    perimeter = float(edges) / scale if scale > 0.0 else 0.0
    euler = float(q1 - q3 - 2 * qd) / 4.0
    return MinkowskiLevel(threshold=threshold, area=area, perimeter=perimeter, euler=euler)


def _downsample_2x_periodic(cur: ScalarMap) -> ScalarMap:
    """Periodic 2x box downsampling matching `src/micro_stats.rs::downsample_2x`."""
    w, h = cur.width, cur.height
    nw = w // 2
    nh = h // 2
    if nw == 0 or nh == 0:
        return ScalarMap(0, 0, [])
    ds: List[float] = []
    if w % 2 == 0 and h % 2 == 0:
        for y in range(nh):
            y0 = y * 2
            for x in range(nw):
                x0 = x * 2
                ds.append(
                    0.25
                    * (
                        cur.data[y0 * w + x0]
                        + cur.data[y0 * w + x0 + 1]
                        + cur.data[(y0 + 1) * w + x0]
                        + cur.data[(y0 + 1) * w + x0 + 1]
                    )
                )
    else:
        # Odd sizes: evenly map output texels onto [0, w) x [0, h) via periodic bilinear sampling.
        scale_x = float(w) / float(nw)
        scale_y = float(h) / float(nh)
        for y in range(nh):
            cy = (float(y) + 0.5) * scale_y - 0.5
            for x in range(nw):
                cx = (float(x) + 0.5) * scale_x - 0.5
                ds.append(
                    0.25
                    * (
                        cur.sample(cx - 0.5, cy - 0.5)
                        + cur.sample(cx + 0.5, cy - 0.5)
                        + cur.sample(cx - 0.5, cy + 0.5)
                        + cur.sample(cx + 0.5, cy + 0.5)
                    )
                )
    return ScalarMap(nw, nh, ds)


def _compute_octave_slope_var(hmap: ScalarMap, size_m: float) -> List[float]:
    cur = hmap
    out: List[float] = []
    for _ in range(OCTAVE_COUNT):
        if cur.width < 2 or cur.height < 2:
            out.append(0.0)
            continue
        gx, gy = _gradients_from_height(cur, size_m)
        count = float(2 * len(gx))
        mean = (sum(gx) + sum(gy)) / count
        var = max(
            0.0,
            (sum(sx * sx + sy * sy for sx, sy in zip(gx, gy)) / count) - mean * mean,
        )
        out.append(var)
        cur = _downsample_2x_periodic(cur)
    return out


def compute_micro_stats(
    name: str,
    size_m: float,
    height_map: Optional[ScalarMap] = None,
    normal_map: Optional[VectorMap] = None,
    rough_map: Optional[ScalarMap] = None,
    source: str = "",
    license_tag: str = "",
    notes: Optional[Sequence[str]] = None,
    warnings: Optional[Sequence[str]] = None,
) -> MicroStats:
    """Compute a complete `MicroStats` fingerprint from height/normal/rough maps."""
    if license_tag:
        validate_license(license_tag)
    if height_map is None and normal_map is None:
        raise ValueError("At least one of height_map or normal_map is required")
    if size_m <= 0.0 or not math.isfinite(size_m):
        raise ValueError(f"size_m must be finite and positive, got {size_m!r}")

    derived_notes = list(notes) if notes else []

    if normal_map is not None:
        normal_map = VectorMap(
            normal_map.width,
            normal_map.height,
            [
                _normalize3(nx, ny, nz)
                if (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz))
                else (0.0, 0.0, 1.0)
                for nx, ny, nz in normal_map.data
            ],
        )

    if height_map is None:
        assert normal_map is not None
        height_map = reconstruct_height_from_normals(normal_map, size_m)
        derived_notes.append("height reconstructed via periodic Poisson integration from normals")

    height_map = ScalarMap(
        height_map.width,
        height_map.height,
        [v if math.isfinite(v) else 0.0 for v in height_map.data],
    )

    gx, gy = _gradients_from_height(height_map, size_m)

    if normal_map is not None:
        normals = normal_map.data
        # If normal map supplied without explicit height, use normal slopes directly
        if any("reconstructed" in n for n in derived_notes):
            gx = []
            gy = []
            for nx, ny, nz in normals:
                inv_z = 1.0 / max(nz, 0.05)
                gx.append(-nx * inv_z)
                gy.append(-ny * inv_z)
    else:
        normals = _normals_from_gradients(gx, gy)

    slope_mean, slope_std, slope_skew, slope_kurtosis = _compute_slope_moments(gx, gy)
    azimuth_hist, tilt_hist = _compute_orientation_hists(normals)

    norm_h, is_flat = _normalize_height(height_map)
    relief_quantiles = _compute_relief_quantiles(norm_h)
    octave_slope_var = _compute_octave_slope_var(height_map, size_m)

    if is_flat:
        minkowski = [
            MinkowskiLevel(t, 0.0, 0.0, 0.0) for t in MINKOWSKI_THRESHOLDS
        ]
    else:
        minkowski = [
            compute_minkowski_level(norm_h, height_map.width, height_map.height, t)
            for t in MINKOWSKI_THRESHOLDS
        ]

    if rough_map is not None and rough_map.data:
        r_vals = [max(0.0, min(1.0, v)) if math.isfinite(v) else 0.5 for v in rough_map.data]
        r_mean = sum(r_vals) / float(len(r_vals))
        r_var = sum((v - r_mean) ** 2 for v in r_vals) / float(len(r_vals))
        r_std = math.sqrt(r_var)
    else:
        # Estimate perceptual roughness from slope variance if map absent
        r_mean = max(0.05, min(0.95, 0.15 + 0.55 * min(1.0, slope_mean)))
        r_std = 0.0

    return MicroStats(
        name=sanitize_name(name),
        size_m=size_m,
        slope_mean=slope_mean,
        slope_std=slope_std,
        slope_skew=slope_skew,
        slope_kurtosis=slope_kurtosis,
        rough_mean=r_mean,
        rough_std=r_std,
        azimuth_hist=azimuth_hist,
        tilt_hist=tilt_hist,
        relief_quantiles=relief_quantiles,
        octave_slope_var=octave_slope_var,
        minkowski=minkowski,
        source=source,
        license=license_tag,
        notes=derived_notes,
        warnings=list(warnings) if warnings else [],
    )


# ---------------------------------------------------------------------------
# Built-in Canonical Surface Generators (--self-demo)
# ---------------------------------------------------------------------------

def _hash2(x: int, y: int, seed: int) -> int:
    h = (x * 0x8DA6B343 + y * 0xD8163841 + seed * 0xCB1AB31F) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12
    h = (h * 0x297A2D39) & 0xFFFFFFFF
    return (h ^ (h >> 15)) & 0xFFFFFFFF


def _unit_hash2(x: int, y: int, seed: int) -> float:
    return (_hash2(x, y, seed) >> 8) / 16777216.0


def _periodic_voronoi(
    u: float, v: float, cells: int, seed: int
) -> Tuple[float, float, int]:
    """Return `(f1, f2, cell_hash)` on a periodic `[0, 1)^2` torus."""
    sx = u * cells
    sy = v * cells
    ix = int(math.floor(sx))
    iy = int(math.floor(sy))
    f1 = 1e9
    f2 = 1e9
    best_h = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx = (ix + dx) % cells
            cy = (iy + dy) % cells
            ox = _unit_hash2(cx, cy, seed)
            oy = _unit_hash2(cx, cy, seed + 101)
            px = (ix + dx + ox) - sx
            py = (iy + dy + oy) - sy
            dist = math.hypot(px, py)
            if dist < f1:
                f2 = f1
                f1 = dist
                best_h = _hash2(cx, cy, seed + 307)
            elif dist < f2:
                f2 = dist
    return f1, f2, best_h


def synthesize_demo_surface(
    kind: str, n: int = 96
) -> Tuple[ScalarMap, ScalarMap, float]:
    """Generate `(height_map, rough_map, size_m)` for canonical demo surfaces."""
    heights = [0.0] * (n * n)
    roughs = [0.5] * (n * n)

    if kind == "sine":
        size_m = 0.05
        amp = 0.0025
        for y in range(n):
            v = y / float(n)
            for x in range(n):
                u = x / float(n)
                h = amp * (
                    math.sin(2.0 * math.pi * 2.0 * u)
                    + math.sin(2.0 * math.pi * 2.0 * v)
                )
                idx = y * n + x
                heights[idx] = h
                roughs[idx] = 0.35 + 0.05 * math.cos(2.0 * math.pi * 2.0 * u)
        return ScalarMap(n, n, heights), ScalarMap(n, n, roughs), size_m

    if kind == "faceted_crystal":
        size_m = 0.01
        cells = 6
        for y in range(n):
            v = y / float(n)
            for x in range(n):
                u = x / float(n)
                _, _, ch = _periodic_voronoi(u, v, cells, seed=17)
                # Discrete flat plateaus with very crisp cleavage cliff steps
                tier = (ch % 5) / 4.0
                h = 0.0018 * tier
                idx = y * n + x
                heights[idx] = h
                roughs[idx] = 0.06 + 0.04 * (ch % 3)
        return ScalarMap(n, n, heights), ScalarMap(n, n, roughs), size_m

    if kind == "cracked_clay":
        size_m = 0.25
        cells = 7
        for y in range(n):
            v = y / float(n)
            for x in range(n):
                u = x / float(n)
                f1, f2, ch = _periodic_voronoi(u, v, cells, seed=42)
                edge = f2 - f1
                # Deep connected crack network around flat warped plates
                if edge < 0.09:
                    h = -0.012
                    r = 0.88
                else:
                    cup = 0.0012 * min(1.0, (edge - 0.09) * 3.0)
                    tilt = ((ch & 15) / 15.0 - 0.5) * 0.001
                    h = 0.003 + cup + tilt
                    r = 0.62 + 0.08 * ((ch >> 4) & 3) / 3.0
                idx = y * n + x
                heights[idx] = h
                roughs[idx] = r
        return ScalarMap(n, n, heights), ScalarMap(n, n, roughs), size_m

    if kind == "weave_grid":
        size_m = 0.02
        ends = 8
        for y in range(n):
            v = y / float(n)
            wy = v * ends
            iy = int(math.floor(wy))
            fy = wy - iy
            for x in range(n):
                u = x / float(n)
                wx = u * ends
                ix = int(math.floor(wx))
                fx = wx - ix
                warp_prof = max(0.0, math.sin(math.pi * fx)) ** 0.75
                weft_prof = max(0.0, math.sin(math.pi * fy)) ** 0.75
                parity = (ix + iy) & 1
                # Anisotropic plain weave: stronger warp amplitude than weft
                if parity == 0:
                    h_warp = 0.0014 * warp_prof * (0.55 + 0.45 * math.sin(math.pi * fy))
                    h_weft = 0.0005 * weft_prof
                else:
                    h_warp = 0.0006 * warp_prof
                    h_weft = 0.0011 * weft_prof * (0.55 + 0.45 * math.sin(math.pi * fx))
                idx = y * n + x
                heights[idx] = max(h_warp, h_weft)
                roughs[idx] = 0.72 + 0.14 * (1.0 - max(warp_prof, weft_prof))
        return ScalarMap(n, n, heights), ScalarMap(n, n, roughs), size_m

    raise ValueError(
        f"Unknown self-demo surface {kind!r}. Choose from: "
        "sine, faceted_crystal, cracked_clay, weave_grid"
    )


DEMO_SURFACES: Tuple[str, ...] = (
    "sine",
    "faceted_crystal",
    "cracked_clay",
    "weave_grid",
)


# ---------------------------------------------------------------------------
# Batch Manifest Discovery & Summary Formatting
# ---------------------------------------------------------------------------

def _classify_map(path: Path) -> Optional[str]:
    stem = path.stem.lower()
    for tok in _NORMAL_TOKENS:
        if stem.endswith(tok) or tok in stem:
            return "normal"
    for tok in _ROUGH_TOKENS:
        if stem.endswith(tok) or tok in stem:
            return "rough"
    for tok in _HEIGHT_TOKENS:
        if stem.endswith(tok) or tok in stem:
            return "height"
    return None


def _discover_batch_entries(
    batch_path: Path, default_size_m: float, default_source: str, default_license: str
) -> List[dict]:
    if batch_path.is_file():
        payload = json.loads(batch_path.read_text(encoding="utf-8"))
        entries = payload.get("entries", payload) if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            raise ValueError("JSON manifest must be a list or an object with 'entries'")
        base_dir = batch_path.parent
        resolved: List[dict] = []
        for entry in entries:
            item = dict(entry)
            for key in ("height", "normal", "rough"):
                if item.get(key):
                    p = Path(item[key])
                    item[key] = str(p if p.is_absolute() else base_dir / p)
            item.setdefault("size_m", default_size_m)
            item.setdefault("source", default_source or str(batch_path.name))
            item.setdefault("license", default_license)
            resolved.append(item)
        return resolved

    manifest_file = batch_path / "manifest.json"
    if manifest_file.is_file():
        return _discover_batch_entries(
            manifest_file, default_size_m, default_source, default_license
        )

    # Auto-discover material subdirectories or flat files in directory
    groups: dict = {}
    candidates = sorted(p for p in batch_path.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS)
    for path in candidates:
        role = _classify_map(path)
        if role is None:
            continue
        rel = path.relative_to(batch_path)
        if len(rel.parts) > 1:
            mat_name = rel.parts[0]
        else:
            stem = path.stem
            low = stem.lower()
            mat_name = stem
            for tok in _NORMAL_TOKENS + _ROUGH_TOKENS + _HEIGHT_TOKENS:
                idx = low.rfind(tok)
                if idx > 0:
                    mat_name = stem[:idx]
                    break
        bucket = groups.setdefault(
            mat_name,
            {
                "name": mat_name,
                "size_m": default_size_m,
                "source": default_source or f"local:{batch_path.name}",
                "license": default_license,
            },
        )
        bucket.setdefault(role, str(path))

    return [groups[k] for k in sorted(groups)]


def format_summary_markdown(stats_list: Sequence[MicroStats]) -> str:
    header = (
        "| Name | Size (m) | Slope Mean | Slope Std | Skew | Kurtosis | Rough Mean | Euler@0.50 | License |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    )
    rows = [
        f"| `{s.name}` | {s.size_m:.4f} | {s.slope_mean:.4f} | {s.slope_std:.4f} | "
        f"{s.slope_skew:.3f} | {s.slope_kurtosis:.3f} | {s.rough_mean:.3f} | "
        f"{s.minkowski[2].euler:+.2f} | `{s.license or 'unspecified'}` |"
        for s in stats_list
    ]
    return "\n".join([header] + rows) + "\n"


def format_summary_json(stats_list: Sequence[MicroStats]) -> str:
    return json.dumps([s.to_summary_dict() for s in stats_list], indent=2) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_mstat(out_dir: Path, stats: MicroStats) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{sanitize_name(stats.name)}.mstat"
    target.write_text(stats.to_mstat(), encoding="utf-8")
    return target


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Distill height/normal/roughness maps into MapSynth `.mstat 1` profiles."
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--self-demo",
        action="store_true",
        help="Synthesize canonical demo surfaces and emit their `.mstat` profiles.",
    )
    mode.add_argument(
        "--batch",
        type=Path,
        help="Directory or JSON manifest to distill in batch mode.",
    )

    p.add_argument("--height", type=Path, help="Height/displacement map path.")
    p.add_argument("--normal", type=Path, help="OpenGL tangent-space normal map path.")
    p.add_argument(
        "--linearize-normal",
        action="store_true",
        help="Apply exact piecewise sRGB->linear transfer to unsigned normal map channels before decoding.",
    )
    p.add_argument("--rough", type=Path, help="Linear roughness map path.")
    p.add_argument("--name", default="sample", help="Material/sample label.")
    p.add_argument(
        "--size-m",
        type=float,
        default=1.0,
        help="Physical patch width in metres (default: 1.0).",
    )
    p.add_argument(
        "--height-scale-m",
        type=float,
        default=1.0,
        help="Multiplier applied to raw height values to convert to metres.",
    )
    p.add_argument(
        "--width", type=int, default=None, help="Pixel width (required for RAW float32)."
    )
    p.add_argument(
        "--height-px",
        type=int,
        default=None,
        help="Pixel height (required for RAW float32).",
    )
    p.add_argument(
        "--max-dim",
        type=int,
        default=256,
        help="Downsample maps larger than this dimension (default: 256).",
    )
    p.add_argument(
        "--demo-size",
        type=int,
        default=96,
        help="Grid resolution for --self-demo surfaces (default: 96).",
    )
    p.add_argument(
        "--source",
        default="",
        help="Provenance identifier (e.g. DOI, dataset name, or URL).",
    )
    p.add_argument(
        "--license",
        dest="license_tag",
        default="",
        help=f"Required open license tag for dataset runs. Allowed: {', '.join(ALLOWED_LICENSES)}.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (batch/self-demo) or `.mstat` file/directory (single mode).",
    )
    p.add_argument(
        "--format",
        choices=("md", "json"),
        default="md",
        help="Summary table format for batch / self-demo runs (default: md).",
    )
    p.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional file path to write the batch / self-demo summary table.",
    )
    return p


def _process_single(
    name: str,
    size_m: float,
    height_scale_m: float,
    height_path: Optional[Path],
    normal_path: Optional[Path],
    rough_path: Optional[Path],
    width: Optional[int],
    height_px: Optional[int],
    max_dim: int,
    source: str,
    license_tag: str,
    linearize_normal: bool = False,
) -> MicroStats:
    validate_license(license_tag)

    hmap: Optional[ScalarMap] = None
    nmap: Optional[VectorMap] = None
    rmap: Optional[ScalarMap] = None
    notes: List[str] = []
    warnings: List[str] = []

    if height_path is not None:
        hmap = load_scalar_map(height_path, width=width, height=height_px)
        if height_scale_m != 1.0:
            hmap = ScalarMap(
                hmap.width, hmap.height, [v * height_scale_m for v in hmap.data]
            )
        if max_dim > 0:
            hmap = downsample_scalar(hmap, max_dim)

    if normal_path is not None:
        normal_diag: dict = {}
        nmap = load_normal_map(
            normal_path,
            width=width,
            height=height_px,
            linearize=linearize_normal,
            diagnostics=normal_diag,
        )
        if normal_diag.get("likely_srgb") and not linearize_normal:
            warnings.append(_format_srgb_normal_warning(normal_diag, normal_path))
        elif linearize_normal and not normal_diag.get("already_signed"):
            notes.append("normal map sRGB->linear applied (--linearize-normal)")
        if max_dim > 0:
            nmap = downsample_normals(nmap, max_dim)

    if rough_path is not None:
        rmap = load_scalar_map(rough_path, width=width, height=height_px)
        if max_dim > 0:
            rmap = downsample_scalar(rmap, max_dim)

    return compute_micro_stats(
        name=name,
        size_m=size_m,
        height_map=hmap,
        normal_map=nmap,
        rough_map=rmap,
        source=source,
        license_tag=license_tag,
        notes=notes,
        warnings=warnings,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.self_demo:
            lic = args.license_tag or "MPL-2.0"
            validate_license(lic)
            src = args.source or "synthetic-self-demo"
            stats_list: List[MicroStats] = []
            for kind in DEMO_SURFACES:
                hmap, rmap, sz = synthesize_demo_surface(kind, n=args.demo_size)
                stats = compute_micro_stats(
                    name=kind,
                    size_m=sz,
                    height_map=hmap,
                    rough_map=rmap,
                    source=src,
                    license_tag=lic,
                )
                stats_list.append(stats)
                if args.out is not None:
                    _write_mstat(args.out, stats)
            summary = (
                format_summary_json(stats_list)
                if args.format == "json"
                else format_summary_markdown(stats_list)
            )
            if args.summary is not None:
                args.summary.parent.mkdir(parents=True, exist_ok=True)
                args.summary.write_text(summary, encoding="utf-8")
            sys.stdout.write(summary)
            return 0

        if args.batch is not None:
            if not args.batch.exists():
                raise FileNotFoundError(f"Batch path does not exist: {args.batch}")
            entries = _discover_batch_entries(
                args.batch,
                default_size_m=args.size_m,
                default_source=args.source,
                default_license=args.license_tag,
            )
            if not entries:
                raise ValueError(f"No distillable material maps found in {args.batch}")
            out_dir = args.out if args.out is not None else Path("mstat_out")
            stats_list = []
            for entry in entries:
                lic = entry.get("license", "")
                if not lic:
                    raise ValueError(
                        f"Missing --license for batch entry {entry.get('name', '?')!r}"
                    )
                stats = _process_single(
                    name=entry["name"],
                    size_m=float(entry.get("size_m", args.size_m)),
                    height_scale_m=float(entry.get("height_scale_m", args.height_scale_m)),
                    height_path=Path(entry["height"]) if entry.get("height") else None,
                    normal_path=Path(entry["normal"]) if entry.get("normal") else None,
                    rough_path=Path(entry["rough"]) if entry.get("rough") else None,
                    width=entry.get("width", args.width),
                    height_px=entry.get("height_px", args.height_px),
                    max_dim=args.max_dim,
                    source=str(entry.get("source", args.source)),
                    license_tag=str(lic),
                    linearize_normal=bool(
                        entry.get("linearize_normal", args.linearize_normal)
                    ),
                )
                _write_mstat(out_dir, stats)
                stats_list.append(stats)
            summary = (
                format_summary_json(stats_list)
                if args.format == "json"
                else format_summary_markdown(stats_list)
            )
            if args.summary is not None:
                args.summary.parent.mkdir(parents=True, exist_ok=True)
                args.summary.write_text(summary, encoding="utf-8")
            sys.stdout.write(summary)
            return 0

        # Single-material mode
        if args.height is None and args.normal is None:
            parser.error("Provide --height and/or --normal, or use --self-demo / --batch.")
        if not args.license_tag:
            parser.error("--license is required to enforce open provenance.")

        stats = _process_single(
            name=args.name,
            size_m=args.size_m,
            height_scale_m=args.height_scale_m,
            height_path=args.height,
            normal_path=args.normal,
            rough_path=args.rough,
            width=args.width,
            height_px=args.height_px,
            max_dim=args.max_dim,
            source=args.source,
            license_tag=args.license_tag,
            linearize_normal=args.linearize_normal,
        )
        rendered = stats.to_mstat()
        if args.out is not None:
            if args.out.suffix == ".mstat":
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered, encoding="utf-8")
            else:
                _write_mstat(args.out, stats)
        else:
            sys.stdout.write(rendered)
        return 0

    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
