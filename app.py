"""
================================================================================
 Thermal + RGB Sensor-Fusion Detection & Tracking — Streamlit live demo
================================================================================
 Run:  streamlit run app.py

 Pipeline (single file, organized as the 6 logical modules):
   SyntheticDemoScene  -> auto-loaded demo data (works with zero hardware)
   ThermalSimulator    -> SIMULATED thermal from RGB (JET/INFERNO colormap +
                          brightness inversion in dark regions). DEMO ONLY.
   YoloDetector        -> YOLO11n (ultralytics), shared by both modalities
   BlobDetector        -> dependency-free fallback (heat threshold / motion)
   Calibrator          -> 4+ point homography: thermal coords -> RGB coords
   FusionEngine        -> late fusion: IoU match -> merge + confidence boost;
                          unmatched detections from EITHER modality are kept
   ByteTracker         -> ByteTrack-style two-stage association + IDs
   draw helpers        -> visualization (green=fused, blue=thermal, yellow=rgb)

 Controls:
   * Sidebar toggle or key "D" -> low-light stress test (darkens RGB only)
   * Sidebar -> Export 2-minute demo video (MP4)
================================================================================
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from dataclasses import dataclass
from itertools import count
from typing import List, Tuple

import cv2
import numpy as np
import streamlit as st

try:
    from ultralytics import YOLO  # type: ignore
    HAS_YOLO = True
    YOLO_IMPORT_ERR = ""
except Exception as e:  # pragma: no cover
    YOLO = None
    HAS_YOLO = False
    YOLO_IMPORT_ERR = str(e)

st.set_page_config(page_title="Thermal+RGB Fusion Tracker", page_icon="🔥", layout="wide")

# ----------------------------------------------------------------------------
# Config / constants
# ----------------------------------------------------------------------------
FRAME_W, FRAME_H = 640, 360
TARGET_FPS = 15
FRAME_BUDGET = 1.0 / TARGET_FPS
CHUNK_FRAMES = 45          # ~3s per Streamlit rerun -> far less flicker/jumping
NIGHT_FACTOR = 0.035       # RGB gain in low-light stress test

# BGR colors: green = fused/both, blue = thermal-only, yellow = RGB-only
COLOR_FUSED = (0, 220, 0)
COLOR_THERMAL_ONLY = (255, 128, 0)     # renders as sky-blue (BGR)
COLOR_RGB_ONLY = (0, 255, 255)
SOURCE_COLORS = {"fused": COLOR_FUSED, "thermal": COLOR_THERMAL_ONLY, "rgb": COLOR_RGB_ONLY}

DEFAULT_CAL_PTS = "80,40\n560,40\n560,320\n80,320"


# ----------------------------------------------------------------------------
# Geometry utilities (calibration.py helpers)
# ----------------------------------------------------------------------------
def iou_box(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(1e-9, (ax2 - ax1) * (ay2 - ay1)) + max(1e-9, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / union if union > 0 else 0.0


def warp_box(box_xyxy, H):
    """Map a box from thermal-frame coords into RGB-frame coords via H."""
    if H is None:
        return list(box_xyxy)
    x1, y1, x2, y2 = box_xyxy
    pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, H.astype(np.float32)).reshape(-1, 2)
    nx1, ny1 = dst.min(axis=0)
    nx2, ny2 = dst.max(axis=0)
    return [float(nx1), float(ny1), float(nx2), float(ny2)]


def parse_points(text: str):
    pts = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            x, y = [float(v) for v in line.replace(";", ",").split(",")[:2]]
            pts.append((x, y))
        except Exception:
            raise ValueError(f"Cannot parse point line: '{line}' (expected: x,y)")
    return pts


class Calibrator:
    """One-time cross-modal calibration: homography thermal -> RGB frame."""

    def __init__(self):
        self.H = np.eye(3, dtype=np.float64)
        self.error = 0.0

    def set_from_points(self, src_pts, dst_pts) -> float:
        H, _ = cv2.findHomography(np.float32(src_pts), np.float32(dst_pts), cv2.RANSAC, 3.0)
        if H is None:
            raise ValueError("Homography estimation failed (degenerate points?)")
        self.H = H
        proj = cv2.perspectiveTransform(np.float32(src_pts).reshape(-1, 1, 2), H).reshape(-1, 2)
        self.error = float(np.mean(np.linalg.norm(proj - np.float32(dst_pts), axis=1)))
        return self.error

    def reset_identity(self):
        self.H = np.eye(3, dtype=np.float64)
        self.error = 0.0

    def warp(self, box):
        return warp_box(box, self.H)


# ----------------------------------------------------------------------------
# Detection dataclass
# ----------------------------------------------------------------------------
@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str = "unknown"   # 'rgb' | 'thermal' | 'fused'
    cls: str = "object"

    @property
    def box(self):
        return [self.x1, self.y1, self.x2, self.y2]


# ----------------------------------------------------------------------------
# thermal_detector.py : simulated thermal feed + detectors
# ----------------------------------------------------------------------------
class ThermalSimulator:
    """RGB -> pseudo-thermal. JET/INFERNO colormap + brightness inversion in
    dark regions + sensor noise. Clearly labeled SIMULATED in the UI."""

    def __init__(self, colormap=None, dark_thresh=28, noise_sigma=3.5):
        self.colormap = colormap if colormap is not None else cv2.COLORMAP_INFERNO
        self.dark_thresh = dark_thresh
        self.noise_sigma = noise_sigma

    def render(self, rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        heat = gray.copy()
        dark = heat < self.dark_thresh
        heat[dark] = 255 - heat[dark]                 # brightness inversion (demo artifact)
        colored = cv2.applyColorMap(heat, self.colormap)
        noise = np.random.normal(0.0, self.noise_sigma, colored.shape)
        colored = np.clip(colored.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(colored, (3, 3), 0)


class YoloDetector:
    """YOLO11 detector (one shared model can serve both modalities)."""

    def __init__(self, model, source: str):
        self.model = model
        self.source = source

    def detect(self, frame: np.ndarray) -> List[Detection]:
        out: List[Detection] = []
        try:
            res = self.model.predict(frame, verbose=False, conf=0.20, iou=0.5)
            boxes = res[0].boxes
            if boxes is None:
                return out
            for b in boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                conf = float(b.conf[0])
                cls_id = int(b.cls[0])
                name = res[0].names.get(cls_id, str(cls_id))
                out.append(Detection(x1, y1, x2, y2, conf, source=self.source, cls=name))
        except Exception:
            pass
        return out


class BlobDetector:
    """Dependency-free fallback detector:
       thermal mode -> Otsu threshold on heat intensity
       rgb mode     -> MOG2 motion segmentation
    Extremely reliable on the built-in demo scene."""

    def __init__(self, mode: str, min_area_frac=0.0018, max_area_frac=0.55):
        self.mode = mode
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.bgsub = (cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=22,
                                                         detectShadows=False)
                      if mode == "rgb" else None)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        min_area = max(250, int(self.min_area_frac * w * h))
        max_area = int(self.max_area_frac * w * h)

        if self.mode == "thermal":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            thr, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if thr < 60:               # nothing "hot" in view
                return []
        else:
            mask = self.bgsub.apply(frame)
            _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dets: List[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            conf = float(min(0.97, 0.45 + area / 12000.0))
            dets.append(Detection(float(x), float(y), float(x + bw), float(y + bh),
                                  conf, source=self.mode))
        return dets


# ----------------------------------------------------------------------------
# rgb_detector.py / thermal_detector.py factory
# ----------------------------------------------------------------------------
def build_detectors(src_mode: str, det_choice: str):
    warnings: List[str] = []
    use_yolo = (det_choice == "YOLO11n") or (det_choice == "Auto" and src_mode == "webcam")
    if use_yolo:
        if not HAS_YOLO:
            warnings.append(f"ultralytics unavailable ({YOLO_IMPORT_ERR or 'import failed'}) — "
                            f"falling back to heuristic blob detector.")
        else:
            try:
                model = YOLO("yolo11n.pt")   # auto-downloads once, no API key
                return (YoloDetector(model, "rgb"), YoloDetector(model, "thermal"),
                        "YOLO11n (ultralytics)", warnings)
            except Exception as e:
                warnings.append(f"YOLO init failed ({e}) — falling back to blob detector.")
    if src_mode == "demo" and det_choice == "YOLO11n":
        warnings.append("Note: YOLO was trained on real photos — on the synthetic demo "
                        "scene the heuristic detector tracks more reliably.")
    return BlobDetector("rgb"), BlobDetector("thermal"), "Heuristic blob (heat/motion)", warnings


# ----------------------------------------------------------------------------
# tracker.py : ByteTrack-style two-stage association
# ----------------------------------------------------------------------------
_ID_COUNTER = count(1)


class Track:
    def __init__(self, det: Detection):
        self.id = next(_ID_COUNTER)
        self.x1, self.y1, self.x2, self.y2 = det.x1, det.y1, det.x2, det.y2
        self.vx, self.vy = 0.0, 0.0
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.source = det.source
        self.conf = det.conf

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def box(self):
        return [self.x1, self.y1, self.x2, self.y2]

    def predict(self):
        cx, cy = self.center
        cx += self.vx
        cy += self.vy
        w, h = self.x2 - self.x1, self.y2 - self.y1
        self.x1, self.y1 = cx - w / 2.0, cy - h / 2.0
        self.x2, self.y2 = cx + w / 2.0, cy + h / 2.0
        self.age += 1
        self.time_since_update += 1

    def update(self, det: Detection):
        old_cx, old_cy = self.center
        a = 0.65
        self.x1 = a * det.x1 + (1 - a) * self.x1
        self.y1 = a * det.y1 + (1 - a) * self.y1
        self.x2 = a * det.x2 + (1 - a) * self.x2
        self.y2 = a * det.y2 + (1 - a) * self.y2
        cx, cy = self.center
        self.vx = 0.7 * self.vx + 0.3 * (cx - old_cx)
        self.vy = 0.7 * self.vy + 0.3 * (cy - old_cy)
        self.hits += 1
        self.time_since_update = 0
        self.source = det.source
        self.conf = det.conf


def associate(tracks, dets, iou_thr):
    pairs = []
    for ti, tr in enumerate(tracks):
        tb = tr.box
        for di, d in enumerate(dets):
            v = iou_box(tb, d.box)
            if v >= iou_thr:
                pairs.append((v, ti, di))
    pairs.sort(key=lambda p: p[0], reverse=True)
    mt, md, matches = set(), set(), []
    for v, ti, di in pairs:
        if ti in mt or di in md:
            continue
        mt.add(ti)
        md.add(di)
        matches.append((ti, di))
    ut = [i for i in range(len(tracks)) if i not in mt]
    ud = [i for i in range(len(dets)) if i not in md]
    return matches, ut, ud


class ByteTracker:
    """ByteTrack-style: high-score association first, then low-score second
    pass to rescue occluded tracks; constant-velocity motion model."""

    def __init__(self, high_thresh=0.45, low_thresh=0.12, match_iou=0.22,
                 max_age=22, min_hits=2):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou = match_iou
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: List[Track] = []

    def update(self, dets: List[Detection]) -> List[Track]:
        for tr in self.tracks:
            tr.predict()
        high = [d for d in dets if d.conf >= self.high_thresh]
        low = [d for d in dets if self.low_thresh <= d.conf < self.high_thresh]

        matches1, u_tr_idx, u_det_idx = associate(self.tracks, high, self.match_iou)
        for ti, di in matches1:
            self.tracks[ti].update(high[di])

        remaining = [self.tracks[i] for i in u_tr_idx]
        matches2, _, _ = associate(remaining, low, self.match_iou * 0.8)
        for ti, di in matches2:
            remaining[ti].update(low[di])

        for di in u_det_idx:
            self.tracks.append(Track(high[di]))

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [t for t in self.tracks if t.time_since_update == 0 and t.hits >= self.min_hits]


# ----------------------------------------------------------------------------
# fusion.py : late fusion with homography alignment
# ----------------------------------------------------------------------------
class FusionEngine:
    def __init__(self, iou_thr=0.30):
        self.iou_thr = iou_thr
        self.last_stats = {"fused": 0, "thermal_only": 0, "rgb_only": 0}

    def fuse(self, rgb_dets: List[Detection], thermal_dets: List[Detection],
             calib: Calibrator) -> List[Detection]:
        # 1) align thermal boxes into RGB frame
        th_boxes = [calib.warp(d.box) for d in thermal_dets]

        # 2) greedy IoU matching
        pairs = []
        for ri, rd in enumerate(rgb_dets):
            for ti, tb in enumerate(th_boxes):
                v = iou_box(rd.box, tb)
                if v >= self.iou_thr:
                    pairs.append((v, ri, ti))
        pairs.sort(key=lambda p: p[0], reverse=True)

        used_r, used_t, out = set(), set(), []
        for v, ri, ti in pairs:
            if ri in used_r or ti in used_t:
                continue
            used_r.add(ri)
            used_t.add(ti)
            rd = rgb_dets[ri]
            b1, b2 = rd.box, th_boxes[ti]
            c1, c2 = rd.conf, thermal_dets[ti].conf
            wsum = max(1e-6, c1 + c2)
            merged = [(c1 * b1[k] + c2 * b2[k]) / wsum for k in range(4)]
            conf = min(0.99, 1.0 - (1.0 - c1) * (1.0 - c2))   # boosted confidence
            out.append(Detection(merged[0], merged[1], merged[2], merged[3],
                                 conf, source="fused"))

        # 3) keep unmatched from EITHER modality (thermal-only matters at night)
        for ri, rd in enumerate(rgb_dets):
            if ri not in used_r:
                out.append(Detection(rd.x1, rd.y1, rd.x2, rd.y2, rd.conf, source="rgb"))
        for ti, td in enumerate(thermal_dets):
            if ti not in used_t:
                wb = th_boxes[ti]
                out.append(Detection(wb[0], wb[1], wb[2], wb[3], td.conf, source="thermal"))

        self.last_stats = {
            "fused": sum(1 for d in out if d.source == "fused"),
            "thermal_only": len(thermal_dets) - len(used_t),
            "rgb_only": len(rgb_dets) - len(used_r),
        }
        return out


# ----------------------------------------------------------------------------
# Demo data : synthetic animated scene (auto-loaded, no hardware needed)
# ----------------------------------------------------------------------------
class SyntheticDemoScene:
    """A synthetic room with three walking 'people' (bright heat signatures)."""

    def __init__(self, w=FRAME_W, h=FRAME_H, seed=11):
        self.w, self.h = w, h
        self.actors = [
            {"cx": w * 0.30, "base_y": h * 0.62, "amp": w * 0.26, "speed": 0.55, "phase": 0.3,
             "scale": 1.00, "shirt": (70, 150, 215), "pants": (60, 60, 70), "skin": (150, 185, 235)},
            {"cx": w * 0.68, "base_y": h * 0.66, "amp": w * 0.22, "speed": 0.38, "phase": 2.4,
             "scale": 1.12, "shirt": (90, 200, 200), "pants": (50, 55, 80), "skin": (140, 175, 230)},
            {"cx": w * 0.50, "base_y": h * 0.58, "amp": w * 0.34, "speed": 0.80, "phase": 4.2,
             "scale": 0.82, "shirt": (120, 120, 240), "pants": (70, 60, 60), "skin": (160, 190, 240)},
        ]
        self.bg = self._build_background()

    def _build_background(self):
        w, h = self.w, self.h
        img = np.zeros((h, w, 3), np.uint8)
        for y in range(h):
            k = y / h
            img[y, :] = (int(42 + 22 * k), int(52 + 18 * k), int(60 + 16 * k))
        floor_line = int(h * 0.72)
        img[floor_line:, :] = (30, 34, 40)
        cv2.rectangle(img, (int(w * 0.06), int(h * 0.12)), (int(w * 0.20), int(h * 0.42)), (95, 85, 70), -1)
        cv2.rectangle(img, (int(w * 0.06), int(h * 0.12)), (int(w * 0.20), int(h * 0.42)), (25, 28, 32), 3)
        cv2.rectangle(img, (int(w * 0.80), int(h * 0.30)), (int(w * 0.96), floor_line), (58, 52, 66), -1)
        cv2.rectangle(img, (int(w * 0.30), int(h * 0.52)), (int(w * 0.55), floor_line), (66, 58, 50), -1)
        return img

    def _draw_person(self, img, x, foot_y, s, phase, a):
        shirt, pants, skin = a["shirt"], a["pants"], a["skin"]
        bob = 2.5 * math.sin(phase * 2.0)
        hip_y = int(foot_y - 46 * s + bob)
        sh_y = int(foot_y - 92 * s + bob)
        W_ = 40 * s
        swing = math.sin(phase * 3.1) * 8 * s
        cv2.line(img, (int(x - 6 * s), hip_y), (int(x - 8 * s + swing), int(foot_y)), pants, max(3, int(7 * s)))
        cv2.line(img, (int(x + 6 * s), hip_y), (int(x + 8 * s - swing), int(foot_y)), pants, max(3, int(7 * s)))
        cv2.rectangle(img, (int(x - W_ / 2), sh_y), (int(x + W_ / 2), hip_y), shirt, -1)
        cv2.line(img, (int(x - W_ / 2), int(sh_y + 6 * s)), (int(x - W_ / 2 - 6 * s - swing), int(hip_y - 6 * s)), shirt, max(2, int(6 * s)))
        cv2.line(img, (int(x + W_ / 2), int(sh_y + 6 * s)), (int(x + W_ / 2 + 6 * s + swing), int(hip_y - 6 * s)), shirt, max(2, int(6 * s)))
        cv2.circle(img, (int(x), int(foot_y - 103 * s + bob)), int(11.5 * s), skin, -1)

    def render(self, t: float) -> np.ndarray:
        img = self.bg.copy()
        for a in self.actors:
            x = a["cx"] + a["amp"] * math.sin(a["speed"] * t + a["phase"])
            self._draw_person(img, x, a["base_y"], a["scale"], a["speed"] * t * 2.2 + a["phase"], a)
            cv2.ellipse(img, (int(x), int(a["base_y"]) + 2), (int(24 * a["scale"]), 5),
                        0, 0, 360, (22, 24, 28), -1)
        noise = np.random.randint(-4, 5, img.shape, dtype=np.int16)
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# visualization.py helpers
# ----------------------------------------------------------------------------
def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def darken_frame(frame, factor):
    if factor >= 0.999:
        return frame
    out = frame.astype(np.float32) * float(factor)
    out[..., 0] *= 1.25                      # slight blue cast (BGR)
    return np.clip(out, 0, 255).astype(np.uint8)


def top_bar(img, text, bg=(24, 24, 30), fg=(255, 255, 255)):
    bar_h = 24
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], bar_h), bg, -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(img, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, fg, 1, cv2.LINE_AA)


def bottom_text(img, text, color=(200, 230, 255)):
    h = img.shape[0]
    cv2.putText(img, text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def put_label(img, text, org, color):
    x, y = int(org[0]), int(org[1])
    scale = 0.45
    (tw, th_), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (x - 2, y - th_ - 5), (x + tw + 3, y + 3), (10, 10, 14), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_tracks(img, tracks, fixed_color=None):
    for tr in tracks:
        color = fixed_color if fixed_color is not None else SOURCE_COLORS.get(tr.source, (230, 230, 230))
        x1, y1, x2, y2 = (int(v) for v in tr.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"ID {tr.id}" if fixed_color is not None else f"ID {tr.id} | {tr.source.upper()}"
        put_label(img, label, (x1, max(14, y1 - 6)), color)


def draw_panels(frame_full, rgb_stream, thermal_img, rgb_tracks, th_tracks,
                fu_tracks, stats, night):
    p_rgb = rgb_stream.copy()
    top_bar(p_rgb, "RGB CAMERA" + ("  |  LOW-LIGHT STRESS TEST" if night else ""),
            bg=(20, 30, 55))
    draw_tracks(p_rgb, rgb_tracks, fixed_color=COLOR_RGB_ONLY)
    if night:
        bottom_text(p_rgb, "RGB severely degraded - detector expected to fail", (120, 160, 255))

    p_th = thermal_img.copy()
    top_bar(p_th, "THERMAL FEED", bg=(40, 20, 20))
    draw_tracks(p_th, th_tracks, fixed_color=COLOR_THERMAL_ONLY)
    bottom_text(p_th, "SIMULATED THERMAL (colormap) - DEMO ONLY, not a real sensor", (140, 200, 255))

    p_fu = rgb_stream.copy()
    top_bar(p_fu, "FUSED VIEW (late fusion + ByteTrack IDs)", bg=(15, 45, 25))
    draw_tracks(p_fu, fu_tracks)
    bottom_text(p_fu,
                f"FUSED {stats['fused']}   THERMAL-ONLY {stats['thermal_only']}   RGB-ONLY {stats['rgb_only']}",
                (230, 230, 230))
    return {"rgb": p_rgb, "th": p_th, "fu": p_fu}


def error_frame(msg):
    img = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    img[:] = (30, 30, 36)
    cv2.putText(img, "NO WEBCAM FRAME", (FRAME_W // 2 - 150, FRAME_H // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 120, 255), 2)
    cv2.putText(img, msg[:62], (16, FRAME_H // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (200, 200, 210), 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
# Webcam capture
# ----------------------------------------------------------------------------
def read_webcam():
    cap = st.session_state.get("cap")
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
        st.session_state["cap"] = cap
    if not cap.isOpened():
        return None
    ok, fr = cap.read()
    if not ok or fr is None:
        return None
    return cv2.resize(fr, (FRAME_W, FRAME_H))


# ----------------------------------------------------------------------------
# 2-minute demo video exporter (scripted: lights on -> darkness -> lights on)
# ----------------------------------------------------------------------------
def darkness_at(t, total):
    a, b = 0.30 * total, 0.36 * total
    c, d = 0.72 * total, 0.80 * total
    lo = 0.035
    if t < a:
        return 1.0
    if t < b:
        return 1.0 - (1.0 - lo) * (t - a) / max(1e-6, b - a)
    if t < c:
        return lo
    if t < d:
        return lo + (1.0 - lo) * (t - c) / max(1e-6, d - c)
    return 1.0


def phase_label(t, total):
    a, b = 0.30 * total, 0.36 * total
    c, d = 0.72 * total, 0.80 * total
    if t < a:
        return "PHASE 1/4: NORMAL LIGHTING - fused detections (GREEN)"
    if t < b:
        return "PHASE 2/4: LIGHTS FAILING..."
    if t < c:
        return "PHASE 3/4: TOTAL DARKNESS - thermal-only tracking (BLUE) keeps IDs"
    if t < d:
        return "PHASE 4/4: LIGHTS RESTORED"
    return "PHASE 4/4: NORMAL LIGHTING AGAIN - fused again (GREEN)"


def render_demo_video(seconds=120, fps=15, progress_cb=None):
    scene = SyntheticDemoScene()
    tsim = ThermalSimulator()
    rgb_det, th_det = BlobDetector("rgb"), BlobDetector("thermal")
    trk_rgb, trk_th, trk_fu = ByteTracker(), ByteTracker(), ByteTracker()
    fusion, calib = FusionEngine(0.30), Calibrator()

    t = 0.0
    for _ in range(60):                       # warm up motion model
        t += 1.0 / fps
        rgb_det.detect(scene.render(t))

    W3, H3 = FRAME_W * 3, FRAME_H + 26
    path = os.path.join(tempfile.gettempdir(), f"fusion_demo_{seconds}s.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W3, H3))
    total = int(seconds * fps)

    for i in range(total):
        t += 1.0 / fps
        rt = i / fps
        frame = scene.render(t)
        k = darkness_at(rt, seconds)
        rgb_stream = frame if k >= 0.999 else darken_frame(frame, k)
        thermal_img = tsim.render(frame)

        rgb_dets = rgb_det.detect(rgb_stream)
        th_dets = th_det.detect(thermal_img)
        fused = fusion.fuse(rgb_dets, th_dets, calib)
        rt_rgb = trk_rgb.update(rgb_dets)
        rt_th = trk_th.update(th_dets)
        rt_fu = trk_fu.update(fused)

        panels = draw_panels(frame, rgb_stream, thermal_img, rt_rgb, rt_th, rt_fu,
                             fusion.last_stats, k < 0.5)
        triple = np.hstack([panels["rgb"], panels["th"], panels["fu"]])
        bar = np.zeros((26, W3, 3), np.uint8)
        bar[:] = (18, 18, 22)
        cv2.putText(bar, f"t={rt:06.1f}s  |  {phase_label(rt, seconds)}", (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        writer.write(np.vstack([triple, bar]))
        if progress_cb is not None and i % 20 == 0:
            progress_cb((i + 1) / total)

    writer.release()
    if progress_cb is not None:
        progress_cb(1.0)
    return path


# ----------------------------------------------------------------------------
# Streamlit state + context
# ----------------------------------------------------------------------------
def ss_init():
    ss = st.session_state
    ss.setdefault("running", True)
    ss.setdefault("sim_t", 0.0)
    ss.setdefault("frame_i", 0)
    ss.setdefault("fps_ema", 0.0)
    ss.setdefault("rebuild", False)
    ss.setdefault("calib", Calibrator())
    ss.setdefault("cal_src", DEFAULT_CAL_PTS)
    ss.setdefault("cal_dst", DEFAULT_CAL_PTS)
    ss.setdefault("last_panels", None)
    ss.setdefault("cap", None)
    ss.setdefault("video_bytes", None)
    ss.setdefault("video_name", "")
    ss.setdefault("warnings", [])


def ensure_context():
    ss = st.session_state
    key = (ss.src_mode, ss.det_choice)
    if ss.get("ctx_key") == key and ss.get("ctx") is not None and not ss.pop("rebuild", False):
        return ss["ctx"]

    if ss.src_mode == "demo" and ss.get("cap") is not None:
        try:
            ss["cap"].release()
        except Exception:
            pass
        ss["cap"] = None

    ctx = {}
    ctx["scene"] = SyntheticDemoScene() if ss.src_mode == "demo" else None
    ctx["thermal_sim"] = ThermalSimulator()
    rgb_det, th_det, det_name, warns = build_detectors(ss.src_mode, ss.det_choice)
    ctx["rgb_det"], ctx["th_det"], ctx["det_name"] = rgb_det, th_det, det_name
    ss["warnings"] = warns
    ctx["fusion"] = FusionEngine(ss.iou_thr)
    ctx["calib"] = ss["calib"]
    ctx["trk_rgb"] = ByteTracker(high_thresh=ss.conf_thr)
    ctx["trk_th"] = ByteTracker(high_thresh=ss.conf_thr)
    ctx["trk_fu"] = ByteTracker(high_thresh=ss.conf_thr)

    if ss.src_mode == "demo" and isinstance(rgb_det, BlobDetector):
        t = 0.0
        for _ in range(50):                    # warm up MOG2 before showing frames
            t += 1.0 / TARGET_FPS
            rgb_det.detect(ctx["scene"].render(t))
        ss["sim_t"] = t

    ss["ctx"], ss["ctx_key"] = ctx, key
    ss["frame_i"] = 0
    return ctx


def apply_live_params(ctx):
    ss = st.session_state
    ctx["fusion"].iou_thr = ss.iou_thr
    for tr in (ctx["trk_rgb"], ctx["trk_th"], ctx["trk_fu"]):
        tr.high_thresh = ss.conf_thr
    ctx["thermal_sim"].colormap = cv2.COLORMAP_JET if ss.cmap == "JET" else cv2.COLORMAP_INFERNO


# ----------------------------------------------------------------------------
# Live rendering
# ----------------------------------------------------------------------------
def run_chunk(ctx):
    ss = st.session_state
    fps_ema = ss.get("fps_ema", 0.0)

    for _ in range(CHUNK_FRAMES):
        if not ss.running:
            break
        t0 = time.time()

        if ss.src_mode == "demo":
            ss["sim_t"] = ss.get("sim_t", 0.0) + 1.0 / TARGET_FPS
            frame_full = ctx["scene"].render(ss["sim_t"])
        else:
            frame_full = read_webcam()

        if frame_full is None:
            eimg = error_frame("Check camera permission, or switch Source to demo scene")
            er = bgr2rgb(eimg)
            for ph in ss["ph"].values():
                ph.image(er, use_container_width=True)
            ss["status_ph"].error("Webcam unavailable — switch to the built-in demo scene.")
            break

        thermal_img = ctx["thermal_sim"].render(frame_full)     # thermal ignores 'night'
        rgb_stream = darken_frame(frame_full, NIGHT_FACTOR) if ss.night else frame_full

        rgb_dets = ctx["rgb_det"].detect(rgb_stream)
        th_dets = ctx["th_det"].detect(thermal_img)
        fused = ctx["fusion"].fuse(rgb_dets, th_dets, ctx["calib"])

        rt_rgb = ctx["trk_rgb"].update(rgb_dets)
        rt_th = ctx["trk_th"].update(th_dets)
        rt_fu = ctx["trk_fu"].update(fused)

        panels = draw_panels(frame_full, rgb_stream, thermal_img, rt_rgb, rt_th,
                             rt_fu, ctx["fusion"].last_stats, ss.night)
        ss["last_panels"] = panels
        ss["ph"]["rgb"].image(bgr2rgb(panels["rgb"]), use_container_width=True)
        ss["ph"]["th"].image(bgr2rgb(panels["th"]), use_container_width=True)
        ss["ph"]["fu"].image(bgr2rgb(panels["fu"]), use_container_width=True)

        ss["frame_i"] += 1
        dt = time.time() - t0
        inst = 1.0 / max(dt, 1e-6)
        fps_ema = inst if fps_ema <= 0 else 0.9 * fps_ema + 0.1 * inst
        ss["fps_ema"] = fps_ema

        # update the status line every frame (no layout shift, always visible)
        stats = ctx["fusion"].last_stats
        mode = "🌙 NIGHT (RGB degraded)" if ss.night else "☀ normal lighting"
        ss["status_ph"].markdown(
            f"**FPS** {fps_ema:0.0f} · **frame** {ss['frame_i']} · "
            f"**detector** {ctx['det_name']} · 🟩 fused {stats['fused']} · "
            f"🟦 thermal-only {stats['thermal_only']} · 🟨 RGB-only {stats['rgb_only']} · {mode}"
        )

        if dt < FRAME_BUDGET:
            time.sleep(FRAME_BUDGET - dt)


def show_paused():
    ss = st.session_state
    lp = ss.get("last_panels")
    if not lp:
        for ph in ss["ph"].values():
            ph.info("Paused — click Pause/Resume to start.")
        return
    for k, ph in ss["ph"].items():
        img = lp[k].copy()
        top_bar(img, "PAUSED", bg=(30, 30, 90))
        ph.image(bgr2rgb(img), use_container_width=True)
    ss["status_ph"].markdown("⏸ **Paused** — click **Pause/Resume** in the sidebar.")


def inject_key_handler():
    """Best-effort: pressing 'D' clicks the night-mode checkbox."""
    st.components.v1.html(
        """
        <script>
        (function(){
          try{
            var w = window.parent;
            if (w.__fusionKeyHook) return;
            w.__fusionKeyHook = true;
            w.document.addEventListener('keydown', function(e){
              if ((e.key === 'd' || e.key === 'D') && !e.repeat){
                var labels = w.document.querySelectorAll('label');
                for (var i = 0; i < labels.length; i++){
                  var txt = (labels[i].innerText || '').toLowerCase();
                  if (txt.indexOf('low-light') !== -1 || txt.indexOf('night') !== -1){
                    labels[i].click();
                    break;
                  }
                }
              }
            });
          }catch(err){}
        })();
        </script>
        """,
        height=0,
    )


def rerun():
    try:
        st.rerun()
    except AttributeError:  # very old Streamlit
        st.experimental_rerun()


# ============================================================================
# UI
# ============================================================================
ss_init()

with st.sidebar:
    st.markdown("### ⚙️ Controls")
    st.radio("Video source", ["demo", "webcam"], horizontal=True, key="src_mode",
             format_func=lambda s: "🎬 Built-in demo scene" if s == "demo" else "📷 Live webcam")
    st.selectbox("Detector", ["Auto", "Heuristic blob", "YOLO11n"], key="det_choice",
                 help="Auto = blob detector for the demo scene, YOLO11n for webcam (if installed).")
    st.radio("Thermal colormap (simulated)", ["INFERNO", "JET"], horizontal=True, key="cmap")
    st.checkbox("🌙 Low-light stress test (darken RGB) — key: D", key="night")
    st.slider("Fusion IoU threshold", 0.05, 0.70, 0.30, 0.05, key="iou_thr")
    st.slider("Tracker confidence threshold", 0.20, 0.70, 0.45, 0.05, key="conf_thr")

    b1, b2 = st.columns(2)
    pause_label = "⏸ Pause" if st.session_state.running else "▶ Resume"
    if b1.button(pause_label):
        st.session_state.running = not st.session_state.running
        rerun()
    if b2.button("♻ Reset trackers"):
        st.session_state.rebuild = True

    with st.expander("🎥 Export 2-minute demo video", expanded=False):
        st.caption("Renders the scripted demo (lights on → lights fail → total darkness → "
                   "lights restored) and gives you a downloadable MP4.")
        st.slider("Duration (s)", 30, 180, 120, 15, key="vid_secs")
        if st.button("⏺ Render demo video"):
            prog = st.progress(0.0)
            pbox = st.empty()

            def _cb(f):
                prog.progress(min(1.0, float(f)))
                pbox.caption(f"Rendering… {int(100 * min(1.0, float(f)))}%")

            path = render_demo_video(st.session_state.vid_secs, 15, _cb)
            with open(path, "rb") as fh:
                st.session_state.video_bytes = fh.read()
            st.session_state.video_name = f"thermal_rgb_fusion_demo_{st.session_state.vid_secs}s.mp4"
            pbox.caption("Done ✔")
        if st.session_state.get("video_bytes"):
            st.download_button("⬇ Download demo video (MP4)", st.session_state.video_bytes,
                               file_name=st.session_state.video_name, mime="video/mp4")

    with st.expander("🎯 Cross-modal calibration (homography)", expanded=False):
        st.caption("Map ≥4 landmark points from the thermal frame to the RGB frame. "
                   "Default = identity (the simulated thermal is pixel-aligned).")
        st.text_area("Thermal points (x,y per line)", key="cal_src", height=90)
        st.text_area("RGB points (x,y per line)", key="cal_dst", height=90)
        cb1, cb2 = st.columns(2)
        if cb1.button("Compute H"):
            try:
                src_pts = parse_points(st.session_state.cal_src)
                dst_pts = parse_points(st.session_state.cal_dst)
                if len(src_pts) != len(dst_pts) or len(src_pts) < 4:
                    st.error("Need ≥4 matching points in both lists.")
                else:
                    err = st.session_state.calib.set_from_points(src_pts, dst_pts)
                    st.success(f"Homography computed — reprojection error {err:.2f}px")
            except Exception as e:
                st.error(f"Calibration failed: {e}")
        if cb2.button("Reset (identity)"):
            st.session_state.calib.reset_identity()
        st.caption(f"Current reprojection error: {st.session_state.calib.error:.2f}px")

    with st.expander("ℹ About & architecture", expanded=False):
        st.markdown(
            """
**Pipeline (classes map to the modular layout):**
- `SyntheticDemoScene` — auto-loaded demo data (no hardware needed)
- `ThermalSimulator` — RGB → pseudo-thermal (JET/INFERNO + dark-region inversion). *Simulated, demo only.* → `thermal_detector.py`
- `YoloDetector` / `BlobDetector` — independent per-modality detectors → `rgb_detector.py` / `thermal_detector.py`
- `Calibrator` — 4+ point homography, thermal→RGB alignment → `calibration.py`
- `FusionEngine` — late fusion: IoU match → merge + confidence boost; unmatched boxes from either modality kept → `fusion.py`
- `ByteTracker` — ByteTrack-style two-stage association with persistent IDs → `tracker.py`
- draw helpers → `visualization.py`

**Disclaimer:** the thermal feed is a colormap simulation for demonstration;
with a real thermal camera, feed its frames in via the webcam path or a file.
            """
        )

st.title("🔥 Thermal + RGB Sensor-Fusion Detection & Tracking")
st.caption("Late fusion · homography-ready alignment · ByteTrack-style IDs · "
           "thermal feed is **SIMULATED** unless a real sensor is attached.")
st.markdown("Legend: 🟩 **fused** (seen by BOTH) &nbsp;·&nbsp; 🟦 **thermal-only** "
            "&nbsp;·&nbsp; 🟨 **RGB-only** &nbsp;|&nbsp; Toggle 🌙 (or press **D**) to darken RGB "
            "and watch thermal keep the track IDs alive.")

inject_key_handler()

c1, c2, c3 = st.columns(3)
st.session_state["ph"] = {"rgb": c1.empty(), "th": c2.empty(), "fu": c3.empty()}
st.session_state["status_ph"] = st.empty()

for w in st.session_state.get("warnings", []):
    st.warning(w)
st.session_state["warnings"] = []

ctx = ensure_context()
apply_live_params(ctx)

if st.session_state.running:
    run_chunk(ctx)
    rerun()
else:
    show_paused()