"""
PipelineDisplay: Gerçek zamanlı görselleştirme modülü.

Gösterimler:
    - Nesne tespiti bbox'ları (renk kodlu: tracker/matcher)
    - FPS ve gecikme metrikleri
    - Her nesne için modalite ve güven göstergesi
    - Heatmap overlay (DINOv2 çıktısı)
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Any


# Renk paleti (BGR)
COLORS = {
    "tracker":   (0,  200,  50),    # Yeşil → tracker aktif
    "matcher":   (50, 150, 255),    # Turuncu → matcher sonucu
    "lost":      (80,  80, 200),    # Kırmızı → kayıp
    "text_bg":   (20,  20,  20),
    "text_fg":   (230, 230, 230),
    "accent":    (0,  200, 200),    # Sarı-yeşil
    "warning":   (0,  100, 255),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


class PipelineDisplay:
    """
    Pipeline çıktılarını ekranda gösteren görselleştirici.
    """

    def __init__(
        self,
        enabled: bool = True,
        window_name: str = "Task3 Pipeline",
        max_display_size: int = 1280,
    ):
        self.enabled = enabled
        self.window_name = window_name
        self.max_display_size = max_display_size
        self._initialized = False
        self._frame_times: list = []

    def _init_window(self):
        if not self._initialized:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1280, 720)
            self._initialized = True

    def render(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        metrics: Dict[str, Any],
        tracker_states: Dict[str, Dict],
        heatmaps: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Tüm anotasyonları çiz.

        Args:
            frame:          Orijinal BGR karesi
            detections:     [{object_id, top_left_x, top_left_y, ...}]
            metrics:        {latency_ms, fps, frame_id}
            tracker_states: {obj_id: {is_tracking, confidence, ...}}
            heatmaps:       {obj_id: heatmap_array} (opsiyonel)

        Returns:
            Anotasyonlu BGR görüntü
        """
        canvas = frame.copy()

        # Heatmap overlay (DINOv2 modu)
        if heatmaps:
            for obj_id, hmap in heatmaps.items():
                canvas = self._overlay_heatmap(canvas, hmap, alpha=0.35)

        # Tespitler
        for det in detections:
            self._draw_detection(canvas, det, tracker_states.get(det["object_id"], {}))

        # Bilgi paneli (sol üst)
        self._draw_info_panel(canvas, metrics, detections, tracker_states)

        # Tuş ipuçları (sağ alt)
        self._draw_keyhints(canvas)

        return canvas

    def _draw_detection(
        self,
        canvas: np.ndarray,
        det: Dict,
        tracker_state: Dict,
    ):
        """Tek bir tespit için bbox ve etiket çiz."""
        x1 = int(det["top_left_x"])
        y1 = int(det["top_left_y"])
        x2 = int(det["bottom_right_x"])
        y2 = int(det["bottom_right_y"])

        is_tracking = tracker_state.get("is_tracking", False)
        confidence = tracker_state.get("confidence", 0.0)
        method = det.get("method", "matcher")
        obj_id = det["object_id"]
        modality = det.get("modality", "?")

        # Renk seç
        if is_tracking:
            color = COLORS["tracker"]
            method_str = "TRACK"
        else:
            color = COLORS["matcher"]
            method_str = "MATCH"

        # Ana bbox — kalın köşeli çerçeve
        thickness = 2
        self._draw_corner_box(canvas, x1, y1, x2, y2, color, thickness)

        # Etiket
        label = f"{obj_id} [{method_str}] {confidence:.0%}"
        modal_label = f"Modal:{modality}"

        # Etiket arka planı
        lbl_y = max(y1 - 22, 12)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        cv2.rectangle(canvas,
                      (x1, lbl_y - th - 4), (x1 + tw + 6, lbl_y + 2),
                      color, -1)
        cv2.putText(canvas, label, (x1 + 3, lbl_y - 1),
                    FONT, 0.45, (10, 10, 10), 1, cv2.LINE_AA)

        # Modalite etiketi (bbox içi sol alt)
        cv2.putText(canvas, modal_label,
                    (x1 + 4, y2 - 6),
                    FONT, 0.38, color, 1, cv2.LINE_AA)

        # Güven çubuğu (bbox altında)
        bar_w = x2 - x1
        bar_h = 4
        cv2.rectangle(canvas,
                      (x1, y2 + 2), (x1 + bar_w, y2 + bar_h + 2),
                      (40, 40, 40), -1)
        fill_w = int(bar_w * confidence)
        cv2.rectangle(canvas,
                      (x1, y2 + 2), (x1 + fill_w, y2 + bar_h + 2),
                      color, -1)

    def _draw_corner_box(
        self,
        canvas: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        color: tuple,
        thickness: int = 2,
    ):
        """Tam bbox yerine köşe vurgulu çerçeve çizer (daha temiz görünüm)."""
        clen = min(20, (x2 - x1) // 4, (y2 - y1) // 4)

        # İnce tam çerçeve
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)

        # Köşe vurguları (kalın)
        corners = [
            # Sol üst
            [(x1, y1), (x1 + clen, y1)],
            [(x1, y1), (x1, y1 + clen)],
            # Sağ üst
            [(x2, y1), (x2 - clen, y1)],
            [(x2, y1), (x2, y1 + clen)],
            # Sol alt
            [(x1, y2), (x1 + clen, y2)],
            [(x1, y2), (x1, y2 - clen)],
            # Sağ alt
            [(x2, y2), (x2 - clen, y2)],
            [(x2, y2), (x2, y2 - clen)],
        ]
        for p1, p2 in corners:
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

    def _draw_info_panel(
        self,
        canvas: np.ndarray,
        metrics: Dict,
        detections: List,
        tracker_states: Dict,
    ):
        """Sol üst köşe bilgi paneli."""
        fh, fw = canvas.shape[:2]
        panel_w = 280
        panel_h = 30 + 20 * (3 + len(tracker_states))

        # Yarı saydam arka plan
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)

        latency = metrics.get("latency_ms", 0)
        fps = metrics.get("actual_fps", 0)
        frame_id = metrics.get("frame_id", 0)
        n_det = len(detections)

        lines = [
            ("Task3 Cross-Modal", COLORS["accent"], 0.50, True),
            (f"Frame: {frame_id:05d}", COLORS["text_fg"], 0.40, False),
            (f"Latency: {latency:.1f}ms  FPS: {fps:.1f}", COLORS["text_fg"], 0.40, False),
            (f"Detections: {n_det}", COLORS["accent"], 0.43, False),
        ]

        # Tracker durumları
        for obj_id, ts in tracker_states.items():
            mode = "TRACK" if ts.get("is_tracking") else "MATCH"
            conf = ts.get("confidence", 0)
            mode_color = COLORS["tracker"] if ts.get("is_tracking") else COLORS["matcher"]
            lines.append((
                f"  {obj_id[:12]}: {mode} {conf:.0%}",
                mode_color, 0.38, False
            ))

        y = 24
        for text, color, scale, bold in lines:
            font = FONT_BOLD if bold else FONT
            cv2.putText(canvas, text, (14, y), font, scale, color, 1, cv2.LINE_AA)
            y += 18

        # Kenarlık
        cv2.rectangle(canvas, (8, 8), (8 + panel_w, 8 + panel_h),
                      COLORS["accent"], 1)

    def _draw_keyhints(self, canvas: np.ndarray):
        """Sağ alt köşe tuş ipuçları."""
        fh, fw = canvas.shape[:2]
        hints = ["[Q/ESC] Çıkış", "[R] Tracker Sıfırla"]
        y = fh - 10
        for hint in reversed(hints):
            (tw, th), _ = cv2.getTextSize(hint, FONT, 0.38, 1)
            cv2.putText(canvas, hint,
                        (fw - tw - 12, y),
                        FONT, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
            y -= 16

    def _overlay_heatmap(
        self,
        frame: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """DINOv2 benzerlik ısı haritasını frame üzerine bindirdi."""
        fh, fw = frame.shape[:2]
        hmap_resized = cv2.resize(heatmap, (fw, fh), interpolation=cv2.INTER_LINEAR)

        # Normalize
        hmap_norm = cv2.normalize(hmap_resized, None, 0, 255, cv2.NORM_MINMAX)
        hmap_uint8 = hmap_norm.astype(np.uint8)

        # False-color
        hmap_color = cv2.applyColorMap(hmap_uint8, cv2.COLORMAP_JET)

        # Sadece yüksek aktivasyon bölgelerini göster (eşik > 128)
        mask = (hmap_uint8 > 128).astype(np.uint8)
        mask_3ch = cv2.merge([mask, mask, mask])

        result = frame.copy()
        blend_region = cv2.addWeighted(frame, 1 - alpha, hmap_color, alpha, 0)
        result = np.where(mask_3ch > 0, blend_region, result).astype(np.uint8)
        return result

    def show(self, frame: np.ndarray):
        """Frame'i ekranda göster."""
        if not self.enabled:
            return

        self._init_window()

        # Büyük frame'leri küçült
        fh, fw = frame.shape[:2]
        if fw > self.max_display_size:
            scale = self.max_display_size / fw
            frame = cv2.resize(frame, (self.max_display_size, int(fh * scale)))

        cv2.imshow(self.window_name, frame)

    def close(self):
        """Pencereleri kapat."""
        if self._initialized:
            cv2.destroyAllWindows()
