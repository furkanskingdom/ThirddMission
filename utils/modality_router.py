"""
ModalityRouter: Gelen referans görüntünün modalitesini belirler.
RGB, Termal veya Uydu (Satellite) ayrımı yapar.
"""

import cv2
import numpy as np


class ModalityRouter:
    """
    Görüntü analizi ile modalite tespiti.

    Strateji:
        1. Kanal sayısı kontrolü (Grayscale → Termal olasılığı yüksek)
        2. Renk dağılımı analizi (Uydu → yüksek entropy + düşük satürasyon)
        3. Termal örüntü analizi (Uniform sıcaklık gradyanı)
        4. RGB → Yüksek satürasyon + geniş renk gamı
    """

    # Eşik değerleri (ampirik, tunable)
    THERMAL_MAX_SATURATION = 40      # HSV-S kanalı max ortalaması
    THERMAL_VARIANCE_THRESHOLD = 25  # Grayscale varyans eşiği
    SATELLITE_ENTROPY_THRESHOLD = 6.5
    SATELLITE_MAX_SATURATION = 70
    GRAYSCALE_CHANNEL_DIFF = 5       # R≈G≈B ise grayscale kabul et

    def determine_modality(self, image: np.ndarray) -> str:
        """
        Görüntü modalitesini belirle.

        Returns:
            "RGB"         → Aynı-modal eşleştirme (ALIKED+LightGlue)
            "CROSS_MODAL" → Farklı-modal eşleştirme (DINOv2)
        """
        if image is None or image.size == 0:
            return "RGB"

        modality, confidence, reason = self._analyze(image)
        return modality

    def determine_modality_verbose(self, image: np.ndarray) -> dict:
        """Modalite + açıklama döndür (debug için)."""
        modality, confidence, reason = self._analyze(image)
        return {
            "modality": modality,
            "confidence": confidence,
            "reason": reason,
        }

    def _analyze(self, image: np.ndarray) -> tuple:
        """İç analiz — (modality, confidence, reason) döndürür."""
        h, w = image.shape[:2]

        # --- 1. Grayscale / Tek Kanal Kontrolü ---
        if len(image.shape) == 2 or image.shape[2] == 1:
            gray = image if len(image.shape) == 2 else image[:, :, 0]
            variance = float(np.var(gray))
            return (
                "CROSS_MODAL",
                0.90,
                f"Tek kanal görüntü (varyans={variance:.1f}) → Termal"
            )

        # --- 2. RGB kanalları al ---
        b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]

        # Kanal farklılığı: R≈G≈B ise pseudo-grayscale (termal colormap)
        rg_diff = float(np.mean(np.abs(r.astype(float) - g.astype(float))))
        rb_diff = float(np.mean(np.abs(r.astype(float) - b.astype(float))))
        channel_diff = (rg_diff + rb_diff) / 2.0

        # --- 3. HSV dönüşümü ---
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1].astype(float)
        mean_sat = float(np.mean(saturation))
        std_sat = float(np.std(saturation))

        # --- 4. Entropy hesabı (texture/detail göstergesi) ---
        gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).flatten()
        hist_norm = hist / (hist.sum() + 1e-9)
        entropy = float(-np.sum(hist_norm * np.log2(hist_norm + 1e-9)))

        # --- 5. Edge yoğunluğu (Uydu → sert kenarsız, uniform bölgeler) ---
        edges = cv2.Canny(gray_img, 50, 150)
        edge_density = float(np.mean(edges > 0))

        # ---- Karar Ağacı ----

        # TERMAL: Düşük satürasyon + pseudo-grayscale veya düşük kanal farkı
        if mean_sat < self.THERMAL_MAX_SATURATION or channel_diff < self.GRAYSCALE_CHANNEL_DIFF:
            confidence = 0.85 + 0.1 * (1 - mean_sat / 100)
            return (
                "CROSS_MODAL",
                min(confidence, 0.95),
                f"Termal: mean_sat={mean_sat:.1f}, channel_diff={channel_diff:.1f}"
            )

        # UYDU: Yüksek entropy, orta satürasyon, düşük-orta edge density
        if (entropy > self.SATELLITE_ENTROPY_THRESHOLD
                and mean_sat < self.SATELLITE_MAX_SATURATION
                and edge_density < 0.15):
            return (
                "CROSS_MODAL",
                0.80,
                f"Uydu: entropy={entropy:.2f}, sat={mean_sat:.1f}, edges={edge_density:.3f}"
            )

        # RGB: Yüksek satürasyon, normal renk dağılımı
        confidence = min(0.75 + (mean_sat - 70) / 200, 0.95)
        return (
            "RGB",
            max(confidence, 0.60),
            f"RGB: mean_sat={mean_sat:.1f}, entropy={entropy:.2f}, channel_diff={channel_diff:.1f}"
        )

    @staticmethod
    def preprocess_for_display(image: np.ndarray) -> np.ndarray:
        """Görüntüyü gösterim için hazırla (termal ise false-color uygula)."""
        if len(image.shape) == 2 or image.shape[2] == 1:
            gray = image if len(image.shape) == 2 else image[:, :, 0]
            return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        return image
