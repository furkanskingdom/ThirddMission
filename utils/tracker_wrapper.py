"""
TrackerWrapper: CPU üzerinde çalışan hafif görsel takip modülü.

Strateji:
    - Birincil: CSRT (doğruluk öncelikli, UAV görüntüsüne dayanıklı)
    - Fallback: KCF (hız öncelikli)
    - Güven skoru: PSR (Peak-to-Sidelobe Ratio) benzeri metrik
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TrackerState:
    is_tracking: bool = False
    last_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    confidence: float = 0.0
    frames_tracked: int = 0
    frames_lost: int = 0
    total_redetections: int = 0


class TrackerWrapper:
    """
    OpenCV tracker etrafında güvenli sarmalayıcı.
    """

    CONFIDENCE_THRESHOLD = 0.25
    CUMULATIVE_SIZE_TRESHOLD = 1.8
    MAX_CENTER_JUMP_RATIO = 0.10
    SIZE_CHANGE_THRESHOLD = 2.0
    MIN_BBOX_AREA = 100
    MAX_FRAMES_LOST = 5

    # [YENİ] init_center'dan maksimum kümülatif sapma (frame diagonal oranı)
    # UAV nesneyi takip ederken merkez bu orandan fazla kayarsa tracker drift
    # etmiş demektir. 0.35 = frame diagonal'in %35'i (~800px @ 1080p, ~560px @ 720p)
    MAX_CUMULATIVE_CENTER_DRIFT_RATIO = 0.35

    def __init__(self, tracker_type: str = "CSRT"):
        self.tracker_type = tracker_type
        self.state = TrackerState()
        self._tracker = None
        self._prev_area: Optional[float] = None
        self._init_area: Optional[float] = None
        self._prev_center: Optional[Tuple[float, float]] = None
        self._init_center: Optional[Tuple[float, float]] = None  # [YENİ]

    _backend_announced = False

    def _create_tracker(self):
        candidates = []
        if self.tracker_type == "CSRT":
            candidates = [
                ("cv2.TrackerCSRT_create", lambda: cv2.TrackerCSRT_create()),
                ("cv2.legacy.TrackerCSRT_create", lambda: cv2.legacy.TrackerCSRT_create()),
                ("cv2.TrackerKCF_create (CSRT bulunamadı, KCF'e düşüldü)", lambda: cv2.TrackerKCF_create()),
                ("cv2.legacy.TrackerKCF_create (CSRT bulunamadı, KCF'e düşüldü)", lambda: cv2.legacy.TrackerKCF_create()),
            ]
        else:
            candidates = [
                ("cv2.TrackerKCF_create", lambda: cv2.TrackerKCF_create()),
                ("cv2.legacy.TrackerKCF_create", lambda: cv2.legacy.TrackerKCF_create()),
            ]

        for name, factory in candidates:
            try:
                tracker = factory()
            except (AttributeError, cv2.error):
                tracker = None
            if tracker is not None:
                if not TrackerWrapper._backend_announced:
                    print(f"  [TRACKER] Kullanılan backend: {name}")
                    TrackerWrapper._backend_announced = True
                return tracker

        raise RuntimeError(
            "\n"
            "  [TRACKER] KRİTİK: Hiçbir OpenCV tracker (CSRT/KCF) bulunamadı.\n"
            "  pip uninstall opencv-python opencv-python-headless -y\n"
            "  pip install opencv-contrib-python\n"
        )

    def init_tracker(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> bool:
        x, y, w, h = [int(v) for v in bbox]
        fh, fw = frame.shape[:2]

        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = min(w, fw - x)
        h = min(h, fh - y)

        if w < 10 or h < 10:
            return False

        try:
            self._tracker = self._create_tracker()
            init_result = self._tracker.init(frame, (x, y, w, h))

            maybe_success = (init_result is None) or bool(init_result)

            success = False
            if maybe_success:
                verify_ok, _ = self._tracker.update(frame)
                success = bool(verify_ok)

            if success:
                self.state.is_tracking = True
                self.state.last_bbox = (x, y, w, h)
                self.state.confidence = 1.0
                self.state.frames_tracked = 0
                self.state.frames_lost = 0
                self._prev_area = float(w * h)
                self._init_area = float(w * h)
                init_cx = x + w / 2.0
                init_cy = y + h / 2.0
                self._prev_center = (init_cx, init_cy)
                self._init_center = (init_cx, init_cy)  # [YENİ] başlangıç merkezi sabitlendi
            return success

        except Exception as e:
            print(f"  [TRACKER] Init hatası: {e}")
            self._reset()
            return False

    def update(
        self,
        frame: np.ndarray
    ) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        if not self.state.is_tracking or self._tracker is None:
            return False, None

        try:
            success, raw_bbox = self._tracker.update(frame)

            if not success:
                self.state.frames_lost += 1
                if self.state.frames_lost >= self.MAX_FRAMES_LOST:
                    self._reset()
                return False, None

            x, y, w, h = [int(v) for v in raw_bbox]
            fh, fw = frame.shape[:2]

            if x < 0 or y < 0 or x + w > fw or y + h > fh:
                x = max(0, min(x, fw - w))
                y = max(0, min(y, fh - h))

            area = float(w * h)
            if area < self.MIN_BBOX_AREA:
                self.state.frames_lost += 1
                return False, None

            # ── Anlık boyut değişim kontrolü ──
            if self._prev_area is not None:
                area_ratio = max(area, self._prev_area) / (min(area, self._prev_area) + 1e-6)
                if area_ratio > self.SIZE_CHANGE_THRESHOLD:
                    self.state.confidence *= 0.5

            # ── Kümülatif boyut kayması ──
            CUMULATIVE_DRIFT_CONF_CAP = 0.15
            if self._init_area is not None and self._init_area > 0:
                cumulative_ratio = area / self._init_area
                if (cumulative_ratio > self.CUMULATIVE_SIZE_TRESHOLD
                        or cumulative_ratio < 1.0 / self.CUMULATIVE_SIZE_TRESHOLD):
                    self.state.confidence *= min(self.state.confidence, CUMULATIVE_DRIFT_CONF_CAP)

            cur_center = (x + w / 2.0, y + h / 2.0)
            frame_diagonal = (fw ** 2 + fh ** 2) ** 0.5

            # ── Anlık merkez sıçraması kontrolü ──
            center_jump_detected = False
            if self._prev_center is not None and frame_diagonal > 0:
                dx = cur_center[0] - self._prev_center[0]
                dy = cur_center[1] - self._prev_center[1]
                jump_dist = (dx ** 2 + dy ** 2) ** 0.5
                jump_ratio = jump_dist / frame_diagonal
                if jump_ratio > self.MAX_CENTER_JUMP_RATIO:
                    center_jump_detected = True

            # ── [YENİ] Kümülatif merkez kayması kontrolü ──
            # _prev_center her karede güncellendiği için anlık sıçramayı yakalar
            # ama kademeli kaymaları ıskalıyor. _init_center sabittir — tracker
            # yavaş yavaş yanlış bölgeye sürükleniyor olsa bile bunu yakalar.
            cumulative_drift_detected = False
            if self._init_center is not None and frame_diagonal > 0:
                dx_cum = cur_center[0] - self._init_center[0]
                dy_cum = cur_center[1] - self._init_center[1]
                cum_dist = (dx_cum ** 2 + dy_cum ** 2) ** 0.5
                cum_ratio = cum_dist / frame_diagonal
                if cum_ratio > self.MAX_CUMULATIVE_CENTER_DRIFT_RATIO:
                    cumulative_drift_detected = True

            # ── Güven skoru güncelle ──
            self.state.confidence = self._estimate_confidence(frame, (x, y, w, h))

            if center_jump_detected:
                self.state.confidence *= min(self.state.confidence, 0.15)

            if cumulative_drift_detected:
                self.state.confidence *= min(self.state.confidence, 0.15)

            # ── Debug logu ──
            init_area_dbg = self._init_area if self._init_area is not None else 0.0
            cumulative_ratio_dbg = (area / init_area_dbg) if init_area_dbg > 0 else -1.0
            init_cx_dbg = self._init_center[0] if self._init_center else -1
            init_cy_dbg = self._init_center[1] if self._init_center else -1
            cum_dist_dbg = 0.0
            if self._init_center is not None and frame_diagonal > 0:
                dx_c = cur_center[0] - self._init_center[0]
                dy_c = cur_center[1] - self._init_center[1]
                cum_dist_dbg = (dx_c ** 2 + dy_c ** 2) ** 0.5 / frame_diagonal

            print(f"  [DEBUG][TRACKER] frame_tracked={self.state.frames_tracked} "
                  f"bbox=({x},{y},{w},{h}) area={area:.0f} "
                  f"cum_size_ratio={cumulative_ratio_dbg:.2f} "
                  f"center_jump={center_jump_detected} "
                  f"cum_center_drift={cum_dist_dbg:.3f}(max={self.MAX_CUMULATIVE_CENTER_DRIFT_RATIO}) "
                  f"cumulative_drift={cumulative_drift_detected} "
                  f"confidence={self.state.confidence:.3f}(thr={self.CONFIDENCE_THRESHOLD})")

            # ── Başarısızlık dalları — _prev_center GÜNCELLENMEZ ──

            if cumulative_drift_detected:
                # Kümülatif drift: tracker yanlış bölgede — sıfırla
                print(f"  [TRACKER] Kümülatif merkez kayması tespit edildi "
                      f"(init=({init_cx_dbg:.0f},{init_cy_dbg:.0f}) "
                      f"cur=({cur_center[0]:.0f},{cur_center[1]:.0f}) "
                      f"ratio={cum_dist_dbg:.3f}). Tracker sıfırlanıyor.")
                self._reset()
                return False, None

            if self.state.confidence < self.CONFIDENCE_THRESHOLD:
                self.state.frames_lost += 1
                # _prev_center güncellenmez — kötü konum normalize edilmez
                if self.state.frames_lost >= self.MAX_FRAMES_LOST:
                    self._reset()
                return False, None

            # ── Başarılı güncelleme — YALNIZCA BURADA _prev_center güncellenir ──
            self.state.last_bbox = (x, y, w, h)
            self.state.frames_tracked += 1
            self.state.frames_lost = 0
            self._prev_area = area
            self._prev_center = cur_center  # [DÜZELTME] başarısız karede artık güncellenmez

            return True, (x, y, w, h)

        except Exception as e:
            print(f"  [TRACKER] Update hatası: {e}")
            self._reset()
            return False, None

    def _estimate_confidence(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> float:
        x, y, w, h = bbox
        fh, fw = frame.shape[:2]

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        confidence = min(lap_var / 300.0, 1.0)
        drift_penalty = max(0.0, 1.0 - self.state.frames_tracked / 200.0)
        return float(confidence * (0.7 + 0.3 * drift_penalty))

    def _reset(self):
        self._tracker = None
        prev_redetections = self.state.total_redetections
        prev_lost = self.state.frames_lost
        self.state = TrackerState()
        self.state.total_redetections = prev_redetections + 1
        self._prev_area = None
        self._init_area = None
        self._prev_center = None
        self._init_center = None  # [YENİ] reset'te de temizleniyor

    def force_reset(self):
        self._reset()

    @property
    def is_tracking(self) -> bool:
        return self.state.is_tracking

    def get_state_dict(self) -> dict:
        return {
            "is_tracking": self.state.is_tracking,
            "confidence": round(self.state.confidence, 2),
            "frames_tracked": self.state.frames_tracked,
            "redetections": self.state.total_redetections,
            "tracker_type": self.tracker_type,
        }