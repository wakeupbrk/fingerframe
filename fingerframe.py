#!/usr/bin/env python3
"""
FINGERFRAME - hand-tracked viewfinder with thermal / stylised vision themes.

Make a shape with your hands in front of the webcam; whatever falls inside that
shape is re-rendered as a thermal camera (or one of several other looks).

  poly   -> connects the dots between your extended fingertips (default)
  frame  -> two hands making Ls give the classic director's viewfinder
  lens   -> one hand, pinch open/closed to resize a circle
  hull   -> the outline of your hand itself becomes the window

Run it, then press ? in the window for the key list.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import math
import os
import re
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
CAPTURE_DIR = HERE / "captures"

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

# An open right hand, roughly life-size in pixels - used by --selftest so the
# shape modes can be checked without a camera.
DEMO_HAND = np.array([
    [250, 570],
    [190, 530], [155, 485], [130, 448], [108, 415],       # thumb
    [210, 440], [202, 375], [198, 335], [195, 300],       # index
    [250, 432], [252, 362], [253, 318], [254, 282],       # middle
    [290, 440], [298, 374], [302, 334], [305, 300],       # ring
    [326, 460], [340, 410], [348, 378], [354, 350],       # pinky
], dtype=np.float32)

HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


# --------------------------------------------------------------------------
# colour lookup tables
# --------------------------------------------------------------------------

def _ramp(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Build a 256-entry BGR LUT from (position, RGB) control points.

    Eased with smoothstep between stops rather than interpolated linearly:
    straight lines meet at visible kinks, and on a smooth gradient those kinks
    read as hard bands of colour.
    """
    pos = np.array([s[0] for s in stops], dtype=np.float32) * 255.0
    rgb = np.array([s[1] for s in stops], dtype=np.float32)
    x = np.arange(256, dtype=np.float32)

    seg = np.clip(np.searchsorted(pos, x, side="right") - 1, 0, len(pos) - 2)
    span = np.maximum(pos[seg + 1] - pos[seg], 1e-6)
    t = np.clip((x - pos[seg]) / span, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)                       # smoothstep
    lut = np.stack([rgb[seg, c] * (1 - t) + rgb[seg + 1, c] * t
                    for c in (2, 1, 0)], axis=1)
    return lut.clip(0, 255).astype(np.uint8).reshape(256, 1, 3)


# Palettes traced from real thermal-camera output rather than picked by eye.
# The mid-tones are what sell them: a lazy black-to-white ramp tinted orange
# reads as a colour filter, while the purple->magenta->amber transit through
# the middle is what makes ironbow look like an actual sensor.

THERMAL_LUT = _ramp([          # black-body: how hot metal actually glows
    (0.00, (0, 0, 4)),
    (0.12, (26, 6, 52)),
    (0.28, (86, 12, 90)),
    (0.44, (150, 26, 88)),
    (0.58, (204, 52, 58)),
    (0.72, (238, 106, 20)),
    (0.85, (252, 172, 12)),
    (0.94, (255, 226, 108)),
    (1.00, (255, 252, 216)),
])

IRONBOW_LUT = _ramp([          # FLIR ironbow
    (0.00, (0, 0, 0)),
    (0.10, (14, 4, 54)),
    (0.22, (52, 8, 104)),
    (0.35, (108, 10, 128)),
    (0.48, (170, 28, 106)),
    (0.60, (216, 62, 54)),
    (0.72, (244, 114, 16)),
    (0.84, (255, 170, 0)),
    (0.93, (255, 222, 76)),
    (1.00, (255, 255, 234)),
])

SPECTRUM_LUT = _ramp([         # "rainbow HC", the high-contrast survey palette
    (0.00, (10, 0, 40)),
    (0.14, (30, 0, 130)),
    (0.28, (0, 78, 200)),
    (0.42, (0, 158, 168)),
    (0.55, (0, 196, 92)),
    (0.68, (146, 216, 20)),
    (0.80, (252, 214, 0)),
    (0.90, (255, 132, 0)),
    (1.00, (255, 250, 240)),
])

ICE_LUT = _ramp([
    (0.00, (2, 4, 26)),
    (0.20, (6, 30, 96)),
    (0.42, (0, 92, 176)),
    (0.62, (0, 162, 222)),
    (0.80, (118, 216, 246)),
    (0.92, (198, 240, 252)),
    (1.00, (255, 255, 255)),
])

PREDATOR_LUT = _ramp([
    (0.00, (16, 0, 52)),
    (0.18, (0, 46, 176)),
    (0.36, (0, 168, 186)),
    (0.52, (0, 200, 74)),
    (0.66, (188, 220, 0)),
    (0.80, (250, 158, 0)),
    (0.91, (244, 62, 30)),
    (1.00, (255, 248, 244)),
])

XRAY_LUT = _ramp([
    (0.00, (6, 8, 24)),
    (0.28, (30, 56, 104)),
    (0.55, (112, 152, 196)),
    (0.80, (196, 218, 238)),
    (1.00, (255, 255, 255)),
])


# --------------------------------------------------------------------------
# themes - each takes a BGR patch, returns a BGR patch of the same size
# --------------------------------------------------------------------------

class TemporalDenoiser:
    """Average successive frames instead of blurring within one.

    Sensor noise is independent frame to frame; the scene is not. So averaging
    over time removes grain that no spatial filter can touch without also
    destroying real detail - measured 2.7x cleaner than the raw frame, where a
    bilateral filter actually scored *worse* than doing nothing.

    The blend rate rises when the picture changes, so moving subjects stay
    sharp and leave no trail. The motion test has a deadzone, because without
    one the noise itself reads as motion and the whole thing stops working.

    Only the box is ever updated, so the average is only valid where the
    previous frame's box was. Anything the shape newly uncovers starts from the
    current frame - otherwise long-gone video fades back in as a ghost.
    """

    def __init__(self, base_alpha: float = 0.22, deadzone: float = 14.0):
        self.base_alpha = base_alpha
        self.deadzone = deadzone
        self.acc: np.ndarray | None = None
        self.box: tuple[int, int, int, int] | None = None

    def reset(self) -> None:
        """Forget the history. Call this whenever a frame is skipped."""
        self.box = None

    def apply(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        if self.acc is None or self.acc.shape != frame.shape:
            self.acc = np.empty(frame.shape, np.float32)
            self.box = None
        x0, y0, x1, y1 = box
        cur = frame[y0:y1, x0:x1]
        prev = self.acc[y0:y1, x0:x1]
        if cur.size == 0:
            return cur
        self._seed_uncovered(cur, prev, box)
        self.box = box

        # global motion estimate, measured small - we only need one number
        small = (max(cur.shape[1] // 4, 8), max(cur.shape[0] // 4, 8))
        d = cv2.absdiff(cv2.resize(cur, small, interpolation=cv2.INTER_AREA),
                        cv2.resize(cv2.convertScaleAbs(prev), small,
                                   interpolation=cv2.INTER_AREA))
        motion = max(float(d.mean()) - self.deadzone, 0.0)
        alpha = min(self.base_alpha + motion * 0.15, 1.0)

        out = cv2.addWeighted(cur.astype(np.float32), alpha, prev, 1.0 - alpha, 0.0)
        self.acc[y0:y1, x0:x1] = out
        return cv2.convertScaleAbs(out)

    def _seed_uncovered(self, cur: np.ndarray, prev: np.ndarray,
                        box: tuple[int, int, int, int]) -> None:
        """Copy the current frame into the parts of box the last one missed."""
        x0, y0, x1, y1 = box
        ox0, oy0, ox1, oy1 = self.box or (0, 0, 0, 0)
        # the overlap with the last box, relative to this one
        left, right = max(ox0 - x0, 0), min(ox1, x1) - x0
        top, bottom = max(oy0 - y0, 0), min(oy1, y1) - y0
        if left >= right or top >= bottom:
            prev[:] = cur
            return
        prev[:top] = cur[:top]
        prev[bottom:] = cur[bottom:]
        prev[top:bottom, :left] = cur[top:bottom, :left]
        prev[top:bottom, right:] = cur[top:bottom, right:]


class ToneMapper:
    """Percentile black/white points, held steady over time.

    Recomputing the mapping from scratch each frame is what makes the colours
    crawl and pulse: the histogram inside a moving shape changes constantly, so
    the same object gets a different colour every frame. Easing the two
    endpoints instead pins the palette to the scene.
    """

    def __init__(self, lo_pct: float = 1.0, hi_pct: float = 99.5,
                 rate: float = 0.12):
        self.lo_pct, self.hi_pct, self.rate = lo_pct, hi_pct, rate
        self.lo: float | None = None
        self.hi: float | None = None

    def reset(self) -> None:
        self.lo = self.hi = None

    def apply(self, grey: np.ndarray) -> np.ndarray:
        hist = cv2.calcHist([grey], [0], None, [256], [0, 256]).ravel()
        cdf = np.cumsum(hist)
        total = cdf[-1]
        if total <= 0:
            return grey
        lo = float(np.searchsorted(cdf, total * self.lo_pct / 100.0))
        hi = float(np.searchsorted(cdf, total * self.hi_pct / 100.0))
        if hi - lo < 8:
            return grey
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:                                   # ease toward the new endpoints
            self.lo += (lo - self.lo) * self.rate
            self.hi += (hi - self.hi) * self.rate
        scale = 255.0 / max(self.hi - self.lo, 1.0)
        return cv2.convertScaleAbs(grey, alpha=scale, beta=-self.lo * scale)


TONE = ToneMapper()


def _stretch(grey: np.ndarray, lo_pct: float = 1.5,
             hi_pct: float = 99.0) -> np.ndarray:
    """Contrast stretch between percentiles rather than min/max.

    min/max normalisation is hostage to outliers - a single specular highlight
    or one black pixel in a corner squanders most of the output range and the
    whole image goes flat. Percentiles ignore those. Computed from a histogram
    because np.percentile on a full ROI costs several milliseconds.
    """
    hist = cv2.calcHist([grey], [0], None, [256], [0, 256]).ravel()
    cdf = np.cumsum(hist)
    total = cdf[-1]
    if total <= 0:
        return grey
    lo = float(np.searchsorted(cdf, total * lo_pct / 100.0))
    hi = float(np.searchsorted(cdf, total * hi_pct / 100.0))
    if hi - lo < 8:                       # near-flat patch; leave it alone
        return grey
    scale = 255.0 / (hi - lo)
    return cv2.convertScaleAbs(grey, alpha=scale, beta=-lo * scale)


@lru_cache(maxsize=4)
def _clahe(clip: float = 1.8, tiles: int = 8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))


def _heat(bgr: np.ndarray, clip: float = 1.4) -> np.ndarray:
    """Luminance prepped to read like a radiometric sensor.

    Deliberately no spatial denoising here. Measured against a clean reference,
    a bilateral filter scored *worse* than the untouched noisy frame - it
    removes real detail faster than it removes grain. Denoising happens in the
    time domain instead (see TemporalDenoiser), which is both cleaner and
    sharper, so all this has to do is map tone.
    """
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grey = TONE.apply(grey)
    grey = _clahe(clip).apply(grey)
    # restore micro-contrast CLAHE flattens, without amplifying grain
    return cv2.addWeighted(grey, 1.28, cv2.GaussianBlur(grey, (0, 0), 1.1),
                           -0.28, 0)


def _bloom(img: np.ndarray, strength: float = 0.45, sigma: float = 7.0,
           thresh: int = 165) -> np.ndarray:
    """Let the hot areas bleed into their surroundings.

    Every real IR sensor blooms around anything hot; without it the output
    looks like a colourised photo rather than a thermal image.
    """
    hot = cv2.threshold(img, thresh, 255, cv2.THRESH_TOZERO)[1]
    glow = cv2.GaussianBlur(hot, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0, glow, strength, 0.0)


@lru_cache(maxsize=8)
def _noise_buf(h: int, w: int) -> np.ndarray:
    # cv2.randn refills this in ~0.3ms; numpy's RNG costs 30ms+ on its first call
    return np.empty((h, w, 1), np.float32)


@lru_cache(maxsize=8)
def _vignette(h: int, w: int, strength: float) -> np.ndarray:
    yy = np.linspace(-1.0, 1.0, max(h, 1), dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, max(w, 1), dtype=np.float32)[None, :]
    r = np.sqrt(xx * xx + yy * yy) / 1.4142
    return np.clip(1.0 - strength * r ** 2, 0.0, 1.0)[..., None]


def theme_thermal(bgr: np.ndarray) -> np.ndarray:
    return _bloom(cv2.LUT(cv2.cvtColor(_heat(bgr), cv2.COLOR_GRAY2BGR), THERMAL_LUT), 0.34)


def theme_ironbow(bgr: np.ndarray) -> np.ndarray:
    out = cv2.LUT(cv2.cvtColor(_heat(bgr), cv2.COLOR_GRAY2BGR), IRONBOW_LUT)
    return _bloom(out, 0.42, 8.0, 178)


def theme_nightvision(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    grey = _heat(bgr, clip=2.4).astype(np.float32)
    grey = np.clip(grey * 1.18, 0, 255)
    out = np.empty((h, w, 3), dtype=np.float32)
    out[:, :, 0] = grey * 0.13          # B
    out[:, :, 1] = grey                  # G
    out[:, :, 2] = grey * 0.20           # R
    # grain scaled by darkness: image intensifiers are noisiest in the shadows
    noise = _noise_buf(h, w)
    cv2.randn(noise, 0.0, 1.0)
    out += noise * (16.0 - grey[..., None] * 0.045)
    out = _bloom(out.clip(0, 255).astype(np.uint8), 0.55, 9.0, 150)
    out = (out.astype(np.float32) * _vignette(h, w, 0.8))
    out[1::3, :, :] *= 0.86              # scanlines, subtler than a hard cut
    return out.clip(0, 255).astype(np.uint8)


def theme_predator(bgr: np.ndarray) -> np.ndarray:
    """Banded false colour. The bands are eased rather than hard-quantised so
    they read as isotherms instead of posterisation."""
    grey = _heat(bgr).astype(np.float32)
    bands = 9.0
    q = grey / 255.0 * bands
    f = q - np.floor(q)
    eased = (np.floor(q) + f * f * (3.0 - 2.0 * f)) / bands   # smoothstep
    banded = (eased * 255.0).clip(0, 255).astype(np.uint8)
    return _bloom(cv2.LUT(cv2.cvtColor(banded, cv2.COLOR_GRAY2BGR),
                          PREDATOR_LUT), 0.35)


def theme_xray(bgr: np.ndarray) -> np.ndarray:
    """Inverted, with the edges lifted - radiographs read by their outlines."""
    grey = _heat(bgr, clip=2.2)
    inv = 255 - grey
    edges = cv2.convertScaleAbs(cv2.Laplacian(grey, cv2.CV_16S, ksize=3))
    inv = cv2.addWeighted(inv, 1.0, edges, 0.35, 0)
    return cv2.LUT(cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR), XRAY_LUT)


def theme_neon(bgr: np.ndarray) -> np.ndarray:
    """Gradient magnitude, not binary Canny: real edge strength varies, so the
    lines vary in brightness instead of all being the same flat white."""
    h, w = bgr.shape[:2]
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    grey = cv2.bilateralFilter(grey, 5, 40, 40)
    gx = cv2.Scharr(grey, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(grey, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    mag = _stretch(cv2.convertScaleAbs(mag, alpha=0.35), 55.0, 99.5)
    hue = np.tile(np.linspace(85, 175, w, dtype=np.uint8), (h, 1))
    glow = cv2.cvtColor(cv2.merge([hue, np.full((h, w), 235, np.uint8), mag]),
                        cv2.COLOR_HSV2BGR)
    base = (bgr.astype(np.float32) * 0.13).astype(np.uint8)
    return _bloom(cv2.add(base, glow), 0.75, 6.0, 120)


def theme_spectrum(bgr: np.ndarray) -> np.ndarray:
    return _bloom(cv2.LUT(cv2.cvtColor(_heat(bgr), cv2.COLOR_GRAY2BGR), SPECTRUM_LUT), 0.30)


def theme_ice(bgr: np.ndarray) -> np.ndarray:
    out = cv2.LUT(cv2.cvtColor(_heat(bgr), cv2.COLOR_GRAY2BGR), ICE_LUT)
    return _bloom(out, 0.45, 8.0, 180)


@dataclass(frozen=True)
class Theme:
    name: str
    fn: object
    accent: tuple[int, int, int]   # BGR, used for the viewfinder chrome


# --------------------------------------------------------------------------
# photo mode - show a picture inside the shape instead of a filter
# --------------------------------------------------------------------------

PHOTO_DIR = HERE / "assets"
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
PHOTO_MAX_EDGE = 1200            # pre-shrink so the per-frame resize stays cheap


def _cover(img: np.ndarray, w: int, h: int, anchor_y: float = 0.35) -> np.ndarray:
    """Scale to fill w x h, preserving aspect, cropping the overflow.

    anchor_y biases the vertical crop upward, because on a tall photo the
    subject is usually nearer the top than dead centre.
    """
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = max(int(round(iw * scale)), w), max(int(round(ih * scale)), h)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    x0 = (nw - w) // 2
    y0 = int(np.clip(round((nh - h) * anchor_y), 0, nh - h))
    return resized[y0:y0 + h, x0:x0 + w]


def load_photos(extra: list[str] | None = None) -> list[tuple[str, np.ndarray]]:
    """Every image in assets/, plus anything passed with --photo."""
    paths: list[Path] = []
    if PHOTO_DIR.is_dir():
        paths += sorted(p for p in PHOTO_DIR.iterdir()
                        if p.suffix.lower() in PHOTO_SUFFIXES)
    paths += [Path(p) for p in (extra or [])]

    photos = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  could not read {path.name} - skipping")
            continue
        edge = max(img.shape[:2])
        if edge > PHOTO_MAX_EDGE:                 # keep the per-frame cost down
            k = PHOTO_MAX_EDGE / edge
            img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)),
                             interpolation=cv2.INTER_AREA)
        photos.append((path.stem, img))
    return photos


def photo_theme(name: str, img: np.ndarray) -> Theme:
    """Wrap a picture as a Theme so it drops into the existing pipeline -
    the mask still decides which pixels of it survive."""
    return Theme(f"PHOTO  {name}", lambda bgr: _cover(img, bgr.shape[1],
                                                      bgr.shape[0]),
                 (245, 245, 245))


THEMES: list[Theme] = [
    Theme("THERMAL", theme_thermal, (80, 170, 255)),
    Theme("IRONBOW", theme_ironbow, (60, 210, 255)),
    Theme("NIGHT VISION", theme_nightvision, (120, 255, 140)),
    Theme("PREDATOR", theme_predator, (60, 240, 240)),
    Theme("X-RAY", theme_xray, (255, 220, 170)),
    Theme("NEON EDGE", theme_neon, (255, 120, 220)),
    Theme("SPECTRUM", theme_spectrum, (170, 230, 90)),
    Theme("ICE", theme_ice, (255, 200, 90)),
]

SHAPE_MODES = ("POLY", "FRAME", "LENS", "HULL")
CYCLE_SECONDS = 0.4          # r: how long each filter is shown


# --------------------------------------------------------------------------
# shape extraction + smoothing
# --------------------------------------------------------------------------

@dataclass
class Shape:
    kind: str                                    # "rect" | "circle" | "polys"
    rect: tuple[float, float, float, float] | None = None   # x0,y0,x1,y1
    circle: tuple[float, float, float] | None = None        # cx,cy,r
    polys: list[np.ndarray] = field(default_factory=list)


# (tip, pip, mcp) per finger - the joints used to tell extended from curled
FINGERS = ((THUMB_TIP, 3, 2), (INDEX_TIP, 6, 5), (MIDDLE_TIP, 10, 9),
           (RING_TIP, 14, 13), (PINKY_TIP, 18, 17))


def hands_to_points(result, w: int, h: int) -> list[np.ndarray]:
    """Normalised landmarks -> a list of (21,2) pixel arrays."""
    return [np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
            for lms in (result.hand_landmarks or [])]


def extended_tips(pts: np.ndarray) -> list[int]:
    """Which fingertips are actually sticking out.

    A curled finger's tip should not become a corner of the shape, otherwise
    the polygon collapses inward every time you half-close your hand.
    """
    wrist = pts[WRIST]
    out = []
    for tip, pip, _ in FINGERS:
        if (np.linalg.norm(pts[tip] - wrist)
                > np.linalg.norm(pts[pip] - wrist) * 1.08):
            out.append(tip)
    return out


def enclosing_ring(points: np.ndarray) -> np.ndarray:
    """The simple polygon a set of fingertips encloses.

    Sorting by angle around the centroid looks right for a single hand but
    produces a self-intersecting star the moment two hands contribute separate
    clusters of points, so take the convex hull - always a simple polygon, and
    for one hand's radially-arranged tips it gives the same ring anyway.
    """
    if len(points) < 3:
        return points
    return cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)


def palm_centre(pts: np.ndarray) -> np.ndarray:
    return pts[[WRIST, 5, 17]].mean(axis=0)


def shape_from_hands(hands: list[np.ndarray], mode: str) -> Shape | None:
    """Turn tracked landmarks into the window we cut out of the frame."""
    if not hands:
        return None

    if mode == "POLY":
        # the literal ask: connect the dots between the fingers that are out
        pts = []
        for p in hands:
            tips = extended_tips(p)
            if len(tips) < 2:                  # fist - anchor on thumb + index
                tips = [THUMB_TIP, INDEX_TIP]
            pts.extend(p[t] for t in tips)
        if len(pts) < 3:                       # need 3 corners for a polygon
            pts.extend(palm_centre(p) for p in hands)
        if len(pts) < 3:
            return None
        return Shape("polys", polys=[enclosing_ring(np.array(pts, np.float32))])

    if mode == "HULL":
        return Shape("polys", polys=[
            cv2.convexHull(p.astype(np.int32)).reshape(-1, 2).astype(np.float32)
            for p in hands])

    if mode == "FRAME":
        if len(hands) < 2:
            return None
        corners = np.array([p[t] for p in hands[:2] for t in (THUMB_TIP, INDEX_TIP)])
        return Shape("rect", rect=(float(corners[:, 0].min()),
                                   float(corners[:, 1].min()),
                                   float(corners[:, 0].max()),
                                   float(corners[:, 1].max())))

    # LENS - pinch aperture on the first hand
    tip, thumb = hands[0][INDEX_TIP], hands[0][THUMB_TIP]
    centre = (tip + thumb) / 2.0
    r = max(float(np.linalg.norm(tip - thumb)), 28.0)
    return Shape("circle", circle=(float(centre[0]), float(centre[1]), r))


def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    """One Euro filter over an (N,2) landmark array.

    A plain EMA has to choose between jitter and lag. This adapts: it filters
    hard while your hand is still (killing tracker noise) and barely at all
    while it moves (so the shape doesn't trail behind your fingers).
    """

    def __init__(self, mincutoff: float = 1.5, beta: float = 0.02,
                 dcutoff: float = 1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float = 0.0

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x_prev is None or self.x_prev.shape != x.shape:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x
        dt = min(max(t - self.t_prev, 1e-3), 0.2)
        self.t_prev = t
        dx = (x - self.x_prev) / dt
        a_d = _alpha(self.dcutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        self.dx_prev = dx_hat
        a = _alpha(self.mincutoff + self.beta * np.abs(dx_hat), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


class HandTracker:
    """Keeps one filter per physical hand.

    Hands are matched to slots by nearest centroid rather than by MediaPipe's
    left/right label, which flips often enough to visibly swap the filters -
    and a swapped filter is exactly the kind of lurch that reads as 'wack'.
    """

    def __init__(self, smooth: float = 1.0, max_missing: int = 6):
        self.mincutoff = max(0.2, 1.5 * smooth)
        self.max_missing = max_missing
        self.slots: list[dict] = []

    def reset(self) -> None:
        self.slots.clear()

    def update(self, hands: list[np.ndarray], t: float) -> list[np.ndarray]:
        for slot in self.slots:
            slot["missing"] += 1

        out: list[np.ndarray] = []
        taken: set[int] = set()
        for pts in hands:
            centre = pts.mean(axis=0)
            best, best_d = None, 1e9
            for i, slot in enumerate(self.slots):
                if i in taken:
                    continue
                d = float(np.linalg.norm(slot["centre"] - centre))
                if d < best_d:
                    best, best_d = i, d
            # a hand cannot teleport half the frame between two frames
            if best is None or best_d > 260.0:
                slot = {"filt": OneEuro(self.mincutoff), "centre": centre,
                        "missing": 0}
                self.slots.append(slot)
                best = len(self.slots) - 1
            else:
                slot = self.slots[best]
            taken.add(best)
            slot["missing"] = 0
            slot["centre"] = centre
            out.append(slot["filt"](pts, t))

        self.slots = [s for s in self.slots if s["missing"] <= self.max_missing]
        return out


# --------------------------------------------------------------------------
# mask + compositing
# --------------------------------------------------------------------------

def build_mask(shape: Shape, w: int, h: int, pad: int,
               feather_px: int = -1) -> np.ndarray | None:
    """feather_px: -1 auto-scales with the shape, 0 is crisp, >0 is explicit."""
    mask = np.zeros((h, w), np.uint8)
    span = 0

    if shape.kind == "rect" and shape.rect:
        x0, y0, x1, y1 = shape.rect
        x0, y0 = int(x0 - pad), int(y0 - pad)
        x1, y1 = int(x1 + pad), int(y1 + pad)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        span = min(x1 - x0, y1 - y0)

    elif shape.kind == "circle" and shape.circle:
        cx, cy, r = shape.circle
        r = int(r + pad)
        if r < 6:
            return None
        cv2.circle(mask, (int(cx), int(cy)), r, 255, -1)
        span = 2 * r

    elif shape.kind == "polys" and shape.polys:
        for poly in shape.polys:
            pts = poly.astype(np.float32)
            if pad:
                c = pts.mean(axis=0)
                scale = 1.0 + (pad / max(np.abs(pts - c).max(), 1.0))
                pts = (pts - c) * scale + c
            # fillPoly, not fillConvexPoly: finger shapes are often concave
            cv2.fillPoly(mask, [pts.astype(np.int32)], 255, cv2.LINE_AA)
            span = max(span, int(np.ptp(pts, axis=0).min()))
    else:
        return None

    if not mask.any():
        return None

    if feather_px == 0:                     # crisp: antialias only
        return mask
    k = feather_px if feather_px > 0 else int(np.clip(span * 0.02, 3, 13))
    return cv2.GaussianBlur(mask, (k | 1, k | 1), 0)


def composite(frame: np.ndarray, mask: np.ndarray, theme: Theme,
              strength: float = 1.0, denoiser: "TemporalDenoiser | None" = None) -> np.ndarray:
    """Apply the theme only where the mask is lit, working on its bbox alone."""
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    if cols.size == 0 or rows.size == 0:
        return frame
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1

    roi = frame[y0:y1, x0:x1]
    clean = denoiser.apply(frame, (x0, y0, x1, y1)) if denoiser else roi
    themed = theme.fn(clean)
    alpha = (mask[y0:y1, x0:x1].astype(np.float32) / 255.0 * strength)[..., None]
    frame[y0:y1, x0:x1] = (roi * (1 - alpha) + themed * alpha).astype(np.uint8)
    return frame


# --------------------------------------------------------------------------
# chrome / HUD
# --------------------------------------------------------------------------

def draw_brackets(img: np.ndarray, shape: Shape, colour, pad: int) -> None:
    if shape.kind == "rect" and shape.rect:
        x0, y0, x1, y1 = (int(v) for v in shape.rect)
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        leg = max(14, int(min(x1 - x0, y1 - y0) * 0.18))
        for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1),
                               (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * leg, cy), colour, 3, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * leg), colour, 3, cv2.LINE_AA)

    elif shape.kind == "circle" and shape.circle:
        cx, cy, r = shape.circle
        cx, cy, r = int(cx), int(cy), int(r + pad)
        for a0 in (0, 90, 180, 270):
            cv2.ellipse(img, (cx, cy), (r, r), 0, a0 + 12, a0 + 78,
                        colour, 3, cv2.LINE_AA)
        cv2.line(img, (cx - 9, cy), (cx + 9, cy), colour, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy - 9), (cx, cy + 9), colour, 1, cv2.LINE_AA)

    elif shape.kind == "polys":
        for poly in shape.polys:
            pts = poly.astype(np.int32)
            cv2.polylines(img, [pts], True, colour, 2, cv2.LINE_AA)
            for p in pts:                      # the tracked dots themselves
                cv2.circle(img, tuple(p), 5, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(img, tuple(p), 4, colour, -1, cv2.LINE_AA)
                cv2.circle(img, tuple(p), 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, hands: list[np.ndarray]) -> None:
    for arr in hands:
        pts = [tuple(p) for p in arr.astype(np.int32)]
        live = set(extended_tips(arr))
        for a, b in HAND_BONES:
            cv2.line(img, pts[a], pts[b], (210, 210, 210), 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if i in live:                      # extended: a shape corner
                cv2.circle(img, p, 5, (90, 255, 255), -1, cv2.LINE_AA)
            elif i in FINGERTIPS:              # curled: ignored by POLY
                cv2.circle(img, p, 4, (90, 90, 190), 1, cv2.LINE_AA)
            else:
                cv2.circle(img, p, 2, (160, 160, 160), -1, cv2.LINE_AA)


def _text(img, s, org, scale=0.5, colour=(235, 235, 235), weight=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0),
                weight + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, colour,
                weight, cv2.LINE_AA)


HELP_LINES = [
    "n / p      next / previous theme",
    "r          auto-cycle the filters",
    "1 - 8      jump straight to a theme",
    "0          picture instead of a filter (assets/)",
    "m          shape: poly, frame, lens, hull",
    "f          freeze the window in place",
    "i          invert (theme everything outside)",
    "[ / ]      shrink / grow the window",
    "c          camera picker",
    "e          edge: crisp / soft",
    "l          show tracked joints",
    "s          save a still     v  record video",
    "h          hide this bar    ?  this help",
    "q / esc    quit",
]


def draw_camera_menu(img: np.ndarray, cams: list[tuple[int, str]],
                     active: int) -> None:
    h, w = img.shape[:2]
    rows = cams or [(0, "no cameras found")]
    bw, bh = 640, 92 + 40 * len(rows)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    x1, y1 = x0 + bw, y0 + bh

    panel = img[max(y0, 0):y1, max(x0, 0):x1]
    img[max(y0, 0):y1, max(x0, 0):x1] = (panel * 0.18).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x1, y1), (210, 210, 210), 1, cv2.LINE_AA)

    _text(img, "CAMERA", (x0 + 22, y0 + 36), 0.7, (255, 255, 255), 2)
    for i, (idx, name) in enumerate(rows):
        y = y0 + 74 + i * 40
        on = idx == active
        colour = (120, 255, 160) if on else (225, 225, 225)
        if camera_rank(name) >= 3:
            colour = (140, 160, 235) if not on else colour
        mark = ">" if on else " "
        tag = "  (virtual)" if camera_rank(name) >= 3 else ""
        _text(img, f"{mark} {i + 1}   {name}{tag}", (x0 + 22, y), 0.58, colour)
    _text(img, "press a number to switch    r rescan    esc close",
          (x0 + 22, y1 - 16), 0.46, (170, 170, 170))


def draw_hud(img: np.ndarray, st: "State", fps: float, tracking: bool,
             cam_name: str = "") -> None:
    h, w = img.shape[:2]
    theme = THEMES[st.theme_idx]

    if st.show_help:
        pane = img[60:60 + 26 * len(HELP_LINES) + 20, 40:40 + 430].copy()
        img[60:60 + 26 * len(HELP_LINES) + 20, 40:40 + 430] = (pane * 0.25).astype(np.uint8)
        for i, line in enumerate(HELP_LINES):
            _text(img, line, (60, 92 + i * 26), 0.52, (225, 225, 225))
        return

    if not st.show_hud:
        return

    bar = img[h - 44:h, :]
    img[h - 44:h, :] = (bar * 0.32).astype(np.uint8)

    label = (theme.name if st.photo_idx >= 0
             else f"{st.theme_idx + 1}/{len(THEMES)}  {theme.name}")
    _text(img, label, (16, h - 16), 0.62, theme.accent)
    mode = st.shape_mode + ("  FROZEN" if st.frozen else "")
    if st.invert:
        mode += "  INVERTED"
    _text(img, mode, (250, h - 16), 0.52, (215, 215, 215))

    status = "TRACKING" if tracking else "SHOW ME YOUR HANDS"
    _text(img, status, (w - 320, h - 16), 0.52,
          (140, 255, 150) if tracking else (120, 165, 255))
    _text(img, f"{fps:4.1f} fps", (w - 110, h - 16), 0.52, (190, 190, 190))
    _text(img, "?  keys" + (f"    ·    {cam_name}" if cam_name else ""),
          (16, 30), 0.5, (190, 190, 190))

    if st.recording:
        cv2.circle(img, (w - 30, 30), 8, (60, 60, 245), -1, cv2.LINE_AA)
        _text(img, "REC", (w - 82, 36), 0.55, (60, 60, 245))


# --------------------------------------------------------------------------
# app state
# --------------------------------------------------------------------------

@dataclass
class State:
    theme_idx: int = 0
    shape_mode: str = "POLY"
    show_hud: bool = True
    show_help: bool = False
    show_skeleton: bool = False
    invert: bool = False
    frozen: bool = False
    recording: bool = False
    pad: int = 0
    feather: int = -1        # -1 auto, 0 crisp, >0 explicit blur
    photo_idx: int = -1      # -1 = filters, >=0 = index into the photo list
    cam_menu: bool = False   # camera picker overlay is open
    cycling: bool = False    # r: auto-advance through the filters


@contextlib.contextmanager
def quiet_stderr():
    """MediaPipe's C++ layer logs straight to fd 2 and ignores every GLOG env
    var, so swallow it during setup - but replay it if setup actually fails."""
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile()
    failed = False
    try:
        sys.stderr.flush()
        os.dup2(tmp.fileno(), 2)
        yield
    except BaseException:
        failed = True
        raise
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        if failed:
            tmp.seek(0)
            sys.stderr.write(tmp.read().decode("utf-8", "replace"))
            sys.stderr.flush()
        tmp.close()


def build_landmarker(quiet: bool = True):
    """Create the hand tracker, warming it up so the first frame isn't slow."""
    ensure_model()
    with quiet_stderr() if quiet else contextlib.nullcontext():
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        warm = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.zeros((360, 640, 3), np.uint8))
        landmarker.detect_for_video(warm, 0)
    return landmarker, mp


def ensure_model() -> None:
    # A .task file is a zip, whose index comes last - so this also catches a
    # model cut short by an interrupted download.
    if zipfile.is_zipfile(MODEL_PATH):
        return
    import urllib.request
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"first run: downloading hand model -> {MODEL_PATH}")
    part = MODEL_PATH.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, part)
        if not zipfile.is_zipfile(part):
            sys.exit("the hand model did not download properly - try again")
        os.replace(part, MODEL_PATH)
    finally:
        part.unlink(missing_ok=True)
    print("done.")


# Virtual webcams register themselves as system capture plugins and enumerate
# *ahead* of real hardware, so index 0 is usually not the camera you want.
VIRTUAL_HINTS = ("manycam", "snap camera", "obs", "camtwist", "virtual",
                 "ndi", "epoccam", "droidcam", "mmhmm", "loom", "camo",
                 "xsplit", "streamlabs", "nvidia broadcast", "iriun",
                 "e2esoft", "vtube", "splitcam", "youcam")

# Cameras a laptop lid can switch off, or that need a phone nearby
BUILTIN_HINTS = ("facetime", "built-in", "builtin", "integrated", "internal")


CMIO_NOISE = re.compile(
    r"^\s*(CMIOObjectID:|Class:|Name:|Direction:|Channels:|Input Channels:|"
    r"Output Channels:)")
_filter_installed = False


def install_stdout_filter() -> None:
    """The ManyCam / Snap CMIO plugins dump a device inventory to *stdout* (not
    stderr) from a background thread at an unpredictable moment, so no scoped
    redirect can catch it. Pipe fd 1 through a filter thread instead: drop those
    lines and pass everything else straight through, order preserved."""
    global _filter_installed
    if _filter_installed:
        return
    try:
        read_fd, write_fd = os.pipe()
        real = os.dup(1)
        os.dup2(write_fd, 1)
        os.close(write_fd)
    except OSError:
        return
    _filter_installed = True

    def pump():
        with os.fdopen(read_fd, "rb", buffering=0) as src:
            for raw in iter(src.readline, b""):
                if not CMIO_NOISE.match(raw.decode("utf-8", "replace")):
                    os.write(real, raw)

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    # let the pump drain anything still buffered when we exit
    atexit.register(lambda: (sys.stdout.flush(), thread.join(0.25)))


def _cameras_macos() -> list[tuple[int, str]]:
    install_stdout_filter()           # virtual-cam plugins chatter on enumeration
    with quiet_stderr():
        import AVFoundation as AVF
        devices = AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeVideo)
        return [(i, str(d.localizedName())) for i, d in enumerate(devices)]


def _cameras_windows() -> list[tuple[int, str]]:
    # pygrabber enumerates DirectShow devices in the same order CAP_DSHOW indexes
    from pygrabber.dshow_graph import FilterGraph
    return list(enumerate(FilterGraph().get_input_devices()))


def _cameras_linux() -> list[tuple[int, str]]:
    import glob
    cams = []
    for node in sorted(glob.glob("/dev/video*")):
        digits = re.sub(r"\D", "", node)
        if not digits:
            continue
        idx = int(digits)
        label = Path(f"/sys/class/video4linux/video{idx}/name")
        name = label.read_text().strip() if label.exists() else f"camera {idx}"
        cams.append((idx, name))
    return cams


def list_cameras() -> list[tuple[int, str]]:
    """(index, name) in the same order OpenCV's backend indexes devices.

    Every platform needs a different mechanism, and any of them can be missing
    (no pyobjc, no pygrabber, no /sys). An empty list is fine - the caller falls
    back to bare indices.
    """
    finder = {"darwin": _cameras_macos,
              "win32": _cameras_windows}.get(sys.platform, _cameras_linux)
    try:
        return finder()
    except Exception:
        return []


def camera_rank(name: str) -> int:
    """Lower is more likely to be the camera pointed at your face."""
    n = name.lower()
    if any(v in n for v in VIRTUAL_HINTS):
        return 3
    if "desk view" in n:
        return 2
    if any(b in n for b in BUILTIN_HINTS):
        return 0
    return 1


def pick_camera(requested, cams: list[tuple[int, str]]) -> int:
    """requested: None to auto-pick, an int index, or a name substring."""
    if isinstance(requested, int):
        return requested
    if isinstance(requested, str):
        for i, name in cams:
            if requested.lower() in name.lower():
                return i
        sys.exit(f"No camera matching {requested!r}. Run with --list-cameras.")
    if not cams:
        return 0
    return min(cams, key=lambda c: (camera_rank(c[1]), c[0]))[0]


def capture_backends() -> list[int]:
    """Preferred cv2 backends for this OS, best first, then the default."""
    if sys.platform == "darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    if sys.platform == "win32":
        # DSHOW opens far more reliably than MSMF and its indices match pygrabber
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


def permission_hint() -> str:
    if sys.platform == "darwin":
        return ("On macOS the *terminal app* needs camera access:\n"
                "  System Settings -> Privacy & Security -> Camera -> enable "
                "your terminal,\nthen fully quit (Cmd-Q) and reopen it.\n")
    if sys.platform == "win32":
        return ("On Windows check camera privacy settings:\n"
                "  Settings -> Privacy & security -> Camera -> allow desktop "
                "apps to access your camera.\n")
    return ("On Linux your user usually needs to be in the 'video' group:\n"
            "  sudo usermod -aG video $USER   (then log out and back in)\n")


def open_camera(index: int, width: int, height: int,
                fatal: bool = True) -> cv2.VideoCapture | None:
    cap = None
    for backend in capture_backends():
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            break
        cap.release()
        cap = None
    if cap is None:
        if not fatal:
            return None
        sys.exit(f"\nCould not open camera {index}.\n" + permission_hint()
                 + "Run with --list-cameras to see what else is available.\n")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def first_frame(cap: cv2.VideoCapture, tries: int = 12):
    """Opening a device says nothing about whether it will hand over frames -
    a camera held by another app opens fine and then returns nothing."""
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return frame
        time.sleep(0.05)
    return None


def open_working_camera(candidates: list[tuple[int, str]], width: int, height: int):
    """Walk the candidates in preference order until one actually delivers."""
    for idx, name in candidates:
        cap = open_camera(idx, width, height, fatal=False)
        if cap is None:
            print(f"  [{idx}] {name}: will not open (in use, or no permission)")
            continue
        frame = first_frame(cap)
        if frame is None:
            print(f"  [{idx}] {name}: opens but delivers no frames")
            cap.release()
            continue
        if not frame.any():
            print(f"  [{idx}] {name}: delivering black frames - lens covered?")
        return cap, idx, name
    return None, None, None


def probe_cameras(width: int, height: int, include_virtual: bool = False) -> int:
    cams = list_cameras() or [(i, f"camera {i}") for i in range(5)]
    if not include_virtual:
        skipped = [n for _, n in cams if camera_rank(n) >= 3]
        cams = [c for c in cams if camera_rank(c[1]) < 3]
        if skipped:
            print(f"not touching virtual camera(s): {', '.join(skipped)}\n"
                  "  (opening one makes it grab the real webcam; "
                  "use --probe-all to test them anyway)")
    print("\nprobing each camera in turn\n")
    working = 0
    for idx, name in cams:
        tag = "virtual" if camera_rank(name) >= 3 else "real"
        cap = open_camera(idx, width, height, fatal=False)
        if cap is None:
            print(f"  [{idx}] {name:<26} ({tag:<7}) NOT OPENING")
            continue
        frame = first_frame(cap)
        if frame is None:
            print(f"  [{idx}] {name:<26} ({tag:<7}) opens, NO FRAMES")
        else:
            h, w = frame.shape[:2]
            lit = "black" if not frame.any() else f"mean {frame.mean():.0f}"
            print(f"  [{idx}] {name:<26} ({tag:<7}) OK  {w}x{h}  {lit}")
            working += 1
        cap.release()
    print(f"\n{working} of {len(cams)} camera(s) delivering frames")
    if not working:
        print("\nNone responded. Usually one of:\n"
              "  - the terminal lacks camera permission (see README)\n"
              "  - a virtual-camera helper has seized the webcam. Check with:\n"
              "      ps aux | grep -iE 'snapcamera|manycam'\n"
              "    and quit it, or quit ManyCam / Snap Camera / Zoom / Photo Booth")
    return 0 if working else 1


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------

def run(args) -> None:
    landmarker, mp = build_landmarker(quiet=not args.verbose)

    photos = load_photos(args.photo)
    if photos:
        print(f"photo mode (0): {', '.join(n for n, _ in photos)}")

    cams = list_cameras()
    names = dict(cams)
    wanted = pick_camera(args.camera, cams)

    if args.camera is not None or not cams:
        candidates = [(wanted, names.get(wanted, f"camera {wanted}"))]
    else:
        # Real cameras only. Opening a virtual camera makes its helper service
        # seize the physical webcam to use as *its* source, which then locks the
        # real camera out - so never touch one unless asked for by name.
        candidates = sorted((c for c in cams if camera_rank(c[1]) < 3),
                            key=lambda c: (camera_rank(c[1]), c[0]))
        if not candidates:
            candidates = [(wanted, names.get(wanted, f"camera {wanted}"))]

    cap, cam_idx, cam_name = open_working_camera(candidates, args.width, args.height)
    if cap is None:
        sys.exit(
            "\nNo camera would deliver frames.\n"
            "  1. Quit anything else using the camera (OBS, ManyCam, Snap, "
            "Zoom, Teams).\n"
            "  2. " + permission_hint().replace("\n", "\n     ").rstrip() + "\n"
            "  3. Re-run with --probe to test each device individually.\n"
        )
    if cam_idx != wanted:
        print(f"note: [{wanted}] {names.get(wanted, '?')} did not work, fell back")
    print(f"using [{cam_idx}] {cam_name}"
          + ("   (press c to switch)" if len(cams) > 1 else ""))
    st = State(theme_idx=args.theme - 1, shape_mode=args.shape.upper(),
               show_hud=not args.no_hud, feather=args.feather)
    tracker = HandTracker(smooth=args.smooth)
    denoiser = TemporalDenoiser()

    win = "FINGERFRAME"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    held_shape: Shape | None = None
    frozen_shape: Shape | None = None
    hold_left = 0
    last_ts = -1
    fps, t_prev = 0.0, time.monotonic()
    last_switch = t_prev
    writer: cv2.VideoWriter | None = None
    rec_size = (0, 0)
    blank_frames = 0

    print("camera up - press ? in the window for keys, q to quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                blank_frames += 1
                if blank_frames > 60:
                    print("\ncamera stopped returning frames - is another app using it?")
                    break
                continue
            blank_frames = 0

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(mp_img, ts)
            hands = tracker.update(hands_to_points(result, w, h), time.monotonic())

            shape = shape_from_hands(hands, st.shape_mode)
            if shape is not None:
                held_shape = shape
                hold_left = args.hold
            elif hold_left > 0:
                hold_left -= 1          # ride out a few dropped frames
                shape = held_shape
            else:
                held_shape = None

            if st.frozen:
                if frozen_shape is None:
                    frozen_shape = shape or held_shape
                shape = frozen_shape
            else:
                frozen_shape = None

            now = time.monotonic()
            if st.cycling and now - last_switch >= CYCLE_SECONDS:
                last_switch = now
                st.theme_idx = (st.theme_idx + 1) % len(THEMES)
            theme = (photo_theme(*photos[st.photo_idx])
                     if 0 <= st.photo_idx < len(photos) else THEMES[st.theme_idx])
            mask = (build_mask(shape, w, h, st.pad, st.feather)
                    if shape is not None else None)
            if mask is not None:
                if st.invert:
                    mask = 255 - mask
                frame = composite(frame, mask, theme, denoiser=denoiser)
            else:
                denoiser.reset()        # its history stops being current here

            if st.show_skeleton:
                draw_skeleton(frame, hands)

            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            clean = frame.copy()        # what gets saved: no bar, help or menu
            if writer is not None:
                if (w, h) == rec_size:
                    writer.write(clean)
                else:                   # OpenCV silently drops other sizes
                    writer.release()
                    writer = None
                    st.recording = False
                    print("recording stopped - the new camera's size differs")

            if st.cam_menu:
                draw_camera_menu(frame, cams, cam_idx)
            draw_hud(frame, st, fps, bool(hands), cam_name)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF

            if st.cam_menu:
                # modal: while the picker is open digits choose a camera, not a
                # theme. macOS has no system-wide camera setting, so this menu
                # is the only place the choice can be made.
                if key in (27, ord("c"), ord("q")):
                    st.cam_menu = False
                elif ord("1") <= key <= ord("9"):
                    pick = key - ord("1")
                    if pick < len(cams):
                        idx, name = cams[pick]
                        if idx != cam_idx:
                            cap.release()
                            new_cap = open_camera(idx, args.width, args.height,
                                                  fatal=False)
                            if new_cap is not None and first_frame(new_cap) is not None:
                                cap, cam_idx, cam_name = new_cap, idx, name
                                print(f"using [{idx}] {name}")
                            else:
                                if new_cap is not None:
                                    new_cap.release()
                                print(f"[{idx}] {name} would not deliver frames")
                                cap = open_camera(cam_idx, args.width, args.height)
                            tracker.reset()
                            denoiser.reset()
                            TONE.reset()
                        st.cam_menu = False
                elif key == ord("r"):
                    cams = list_cameras()          # rescan; devices come and go
                    names = dict(cams)
                    print(f"rescanned: {len(cams)} camera(s)")
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue

            if key in (ord("q"), 27):
                break
            elif key == ord("0"):
                if not photos:
                    print(f"no images found - drop a jpg or png in {PHOTO_DIR}")
                else:
                    nxt = st.photo_idx + 1
                    st.photo_idx = -1 if nxt >= len(photos) else nxt
            elif key in (ord("n"), 83):
                st.photo_idx = -1
                st.theme_idx = (st.theme_idx + 1) % len(THEMES)
            elif key in (ord("p"), 81):
                st.photo_idx = -1
                st.theme_idx = (st.theme_idx - 1) % len(THEMES)
            elif ord("1") <= key <= ord("8"):
                st.photo_idx = -1
                st.theme_idx = min(key - ord("1"), len(THEMES) - 1)
            elif key == ord("r"):
                st.cycling = not st.cycling
                st.photo_idx = -1
            elif key == ord("m"):
                st.shape_mode = SHAPE_MODES[
                    (SHAPE_MODES.index(st.shape_mode) + 1) % len(SHAPE_MODES)]
            elif key == ord("f"):
                st.frozen = not st.frozen
            elif key == ord("i"):
                st.invert = not st.invert
            elif key == ord("c"):
                cams = list_cameras() or cams      # rescan: Continuity Camera
                names = dict(cams)                 # appears/vanishes at will
                st.cam_menu = True
            elif key == ord("e"):
                st.feather = 0 if st.feather != 0 else -1
            elif key == ord("l"):
                st.show_skeleton = not st.show_skeleton
            elif key == ord("h"):
                st.show_hud = not st.show_hud
            elif key == ord("?") or key == ord("/"):
                st.show_help = not st.show_help
            elif key == ord("["):
                st.pad = max(st.pad - 10, -60)
            elif key == ord("]"):
                st.pad = min(st.pad + 10, 300)
            elif key == ord("s"):
                CAPTURE_DIR.mkdir(exist_ok=True)
                p = CAPTURE_DIR / f"shot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(p), clean)
                print(f"saved {p}")
            elif key == ord("v"):
                if writer is None:
                    CAPTURE_DIR.mkdir(exist_ok=True)
                    p = CAPTURE_DIR / f"clip_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    writer = cv2.VideoWriter(
                        str(p), cv2.VideoWriter_fourcc(*"mp4v"),
                        max(fps, 10.0), (w, h))
                    rec_size = (w, h)
                    st.recording = True
                    print(f"recording -> {p}")
                else:
                    writer.release()
                    writer = None
                    st.recording = False
                    print("recording stopped")

            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


# --------------------------------------------------------------------------
# offline check - renders every theme without needing a camera
# --------------------------------------------------------------------------

def selftest() -> int:
    print("themes ->")
    TONE.reset()
    src = _test_frame(560, 380)
    shape = Shape("rect", rect=(70, 60, 490, 320))
    mask = build_mask(shape, 560, 380, 0)
    assert mask is not None
    for theme in THEMES:                       # warm caches before timing
        composite(src.copy(), mask, theme)

    tiles = []
    for i, theme in enumerate(THEMES):
        f = src.copy()
        t0 = time.perf_counter()
        for _ in range(5):
            composite(src.copy(), mask, theme)
        ms = (time.perf_counter() - t0) / 5 * 1000
        f = composite(f, mask, theme)
        draw_brackets(f, shape, theme.accent, 0)
        _text(f, f"{i + 1}  {theme.name}", (18, 34), 0.62, theme.accent)
        tiles.append(f)
        print(f"  {theme.name:<13} {ms:6.1f} ms")

    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    sheet = np.vstack(rows)
    out = HERE / "themes.png"
    cv2.imwrite(str(out), sheet)
    print(f"contact sheet -> {out}")

    print("denoiser ->")
    # an object leaves while the shape is elsewhere; it must not reappear
    before = np.full((200, 400, 3), 60, np.uint8)
    before[50:150, 220:300] = 230
    after = np.full_like(before, 60)
    dn = TemporalDenoiser()
    dn.apply(before, (0, 0, 400, 200))
    dn.apply(after, (0, 0, 200, 200))
    ghost = int(dn.apply(after, (100, 0, 400, 200)).max()) - 60
    dn.apply(before, (0, 0, 400, 200))
    dn.reset()                                 # as when the hands go away
    ghost = max(ghost, int(dn.apply(after, (0, 0, 400, 200)).max()) - 60)
    print(f"  ghosting {ghost}")
    assert ghost == 0

    print("shapes ->")
    one = [DEMO_HAND]
    two = [DEMO_HAND, DEMO_HAND * np.array([-1, 1], np.float32)
           + np.array([900, 0], np.float32)]          # mirrored second hand
    cases = [("POLY   one hand", one, "POLY"),
             ("POLY   two hands", two, "POLY"),
             ("FRAME  two hands", two, "FRAME"),
             ("HULL   one hand", one, "HULL")]
    tiles = []
    for label, hands, mode in cases:
        f = _test_frame(900, 620)
        sp = shape_from_hands(hands, mode)
        m = build_mask(sp, 900, 620, 0, -1) if sp else None
        verts = len(sp.polys[0]) if sp and sp.kind == "polys" else 0
        if m is not None:
            f = composite(f, m, THEMES[0])
            draw_brackets(f, sp, THEMES[0].accent, 0)
        draw_skeleton(f, hands)
        _text(f, label, (20, 42), 0.75, (245, 245, 245), 2)
        tiles.append(f)
        print(f"  {label:<17} {sp.kind if sp else 'none':<7}"
              f" verts={verts:<3} lit={int((m > 0).sum()) if m is not None else 0}")
    out = HERE / "shapes.png"
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    print(f"  shape sheet -> {out}")

    print("model ->")
    lm, mp = build_landmarker()
    probe = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(_test_frame(1280, 720), cv2.COLOR_BGR2RGB))
    # timestamps must strictly increase, and build_landmarker already used 0
    for i in range(3):
        lm.detect_for_video(probe, (i + 1) * 33)
    t0 = time.perf_counter()
    for i in range(3, 18):
        lm.detect_for_video(probe, (i + 1) * 33)
    elapsed = time.perf_counter() - t0       # measure before close(); teardown is ~0.7s
    lm.close()
    print(f"  inference {elapsed / 15 * 1000:.1f} ms/frame @720p")
    print("\nall good.")
    return 0


def _test_frame(w: int, h: int) -> np.ndarray:
    """Synthetic scene with a wide tonal range, so themes are easy to judge."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (xx / w * 190 + yy / h * 55)
    img = np.dstack([base * 0.8, base * 0.9, base]).clip(0, 255).astype(np.uint8)
    cv2.circle(img, (int(w * 0.34), int(h * 0.5)), int(h * 0.26), (245, 250, 255), -1)
    cv2.circle(img, (int(w * 0.66), int(h * 0.52)), int(h * 0.17), (18, 20, 26), -1)
    for i in range(9):
        v = int(i * 255 / 8)
        cv2.rectangle(img, (int(w * 0.1) + i * int(w * 0.09), int(h * 0.82)),
                      (int(w * 0.1) + (i + 1) * int(w * 0.09), int(h * 0.93)),
                      (v, v, v), -1)
    cv2.putText(img, "FINGERFRAME", (int(w * 0.12), int(h * 0.22)),
                cv2.FONT_HERSHEY_DUPLEX, w / 700, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Hand-tracked thermal viewfinder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--camera", default=None, metavar="IDX|NAME",
                    help="camera index or name substring (e.g. 2, or facetime). "
                         "default: first real camera, skipping virtual ones")
    ap.add_argument("--list-cameras", action="store_true",
                    help="show every camera device and exit")
    ap.add_argument("--probe", action="store_true",
                    help="open each real camera in turn and report which deliver frames")
    ap.add_argument("--probe-all", action="store_true",
                    help="probe virtual cameras too (may seize the real webcam)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--theme", type=int, default=1,
                    help=f"1-{len(THEMES)}: " + ", ".join(t.name for t in THEMES))
    ap.add_argument("--shape", default="poly",
                    choices=[s.lower() for s in SHAPE_MODES])
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="One Euro cutoff scale: lower is steadier but laggier, "
                         "higher tracks faster but jitters more")
    ap.add_argument("--feather", type=int, default=-1,
                    help="mask edge softness in px; 0 is crisp, -1 auto-scales")
    ap.add_argument("--hold", type=int, default=10,
                    help="frames to keep the window after losing your hands")
    ap.add_argument("--no-mirror", action="store_true", help="do not flip the image")
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="render every theme to themes.png, no camera needed")
    ap.add_argument("--photo", action="append", metavar="PATH",
                    help="extra image for photo mode; repeatable. Anything in "
                         "assets/ is picked up automatically")
    ap.add_argument("--verbose", action="store_true",
                    help="show mediapipe's startup logging")
    args = ap.parse_args()

    if not 1 <= args.theme <= len(THEMES):
        ap.error(f"--theme must be 1-{len(THEMES)}")

    if args.camera is not None and args.camera.lstrip("-").isdigit():
        args.camera = int(args.camera)

    os.environ.setdefault("GLOG_minloglevel", "2")

    if args.list_cameras:
        cams = list_cameras()
        if not cams:
            print("could not enumerate devices - try indices 0-4 with --camera N")
            return 1
        default = pick_camera(None, cams)
        for i, name in cams:
            tags = []
            if camera_rank(name) >= 3:
                tags.append("virtual")
            if i == default:
                tags.append("default")
            print(f"  [{i}] {name}" + (f"   ({', '.join(tags)})" if tags else ""))
        return 0

    if args.probe or args.probe_all:
        return probe_cameras(args.width, args.height, include_virtual=args.probe_all)

    if args.selftest:
        return selftest()
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
