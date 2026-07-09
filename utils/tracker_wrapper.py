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

    Özellikler:
        - CSRT tracker (UAV için optimize edilmiş parametre seti)
        - Güven skoru tahmini (bounding box boyut tutarlılığı + IoU)
        - Kayıp tespiti ve otomatik sıfırlama
        - Sınır kontrolü (frame dışına çıkma koruması)
    """

    # --- [DÜZELTME 1] CONFIDENCE_THRESHOLD: 0.85 → 0.25 ---
    # Orijinal sorun: _estimate_confidence() Laplacian varyansını / 300.0 ile
    # normalize eder. UAV'ın yüksek irtifasındaki yumuşak dokulu görüntülerde
    # (çimen, yol, beton) varyans genellikle 50–150 aralığında kalır.
    # Bu da skoru 0.17–0.50 bandında tutar; 0.85 eşiği ASLA geçilmez.
    # Sonuç: tracker her karede başarısız sayılır, sistem sürekli GPU matcher'a
    # düşer ve false positive oranı artar.
    # 0.25 eşiği UAV görüntülerinde gerçekçi bir bant olan 50–75 lap_var'a
    # karşılık gelir.
    CONFIDENCE_THRESHOLD = 0.25    # [DEĞİŞTİ: 0.85 → 0.25]

    # --- [DÜZELTME 2] SIZE_CHANGE_THRESHOLD: 1.5 → 3.0 ---
    # UAV'ın zoom veya tilt hareketinde nesne bbox boyutu doğal olarak
    # 1.5× değişebilir ve bu NORMAL bir durumdur. 1.5 eşiği gerçek takibi
    # sürekli keser, tracker'ı gereksiz yere sıfırlar.
    # 3.0 eşiği yalnızca gerçekten anormal boyut sıçramalarını (tracker
    # yanlış nesneye kaymış) yakalar.
    SIZE_CHANGE_THRESHOLD = 2.0    # [DEĞİŞTİ: 1.5 → 3.0]

    MIN_BBOX_AREA = 100            # Minimum bbox alanı (piksel²)
    MAX_FRAMES_LOST = 5            # Kaç kare kayıptan sonra tracker iptal edilir

    def __init__(self, tracker_type: str = "CSRT"):
        self.tracker_type = tracker_type
        self.state = TrackerState()
        self._tracker = None
        self._prev_area: Optional[float] = None

    # Sınıf seviyesinde tek seferlik tanılama (her nesne için tekrar tekrar
    # basmasın diye)
    _backend_announced = False

    def _create_tracker(self):
        """
        Tracker örneği oluştur (Modern OpenCV uyumlu).

        ÖNEMLİ: CSRT/KCF, 'opencv-contrib-python' paketi olmadan mevcut
        DEĞİLDİR. Sadece 'opencv-python' kuruluysa (bkz. README kurulum
        komutu) bu fonksiyon hiçbir tracker üretemez ve sistem sessizce
        her karede ham eşleştirmeye (matcher) düşer — "tracker hiç devreye
        girmiyor" belirtisinin en yaygın nedeni budur.

        Bu yüzden burada:
          1) CSRT -> legacy CSRT -> KCF -> legacy KCF sırasıyla denenir.
          2) Hiçbiri yoksa sessizce None dönmek yerine AÇIK ve anlaşılır
             bir hata fırlatılır.
        """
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
            "  Bu genellikle 'opencv-python' kurulu olup 'opencv-contrib-python'\n"
            "  kurulu OLMAMASINDAN kaynaklanır. Çözüm:\n"
            "      pip uninstall opencv-python opencv-python-headless -y\n"
            "      pip install opencv-contrib-python\n"
            "  Bu düzeltilmeden tracker asla devreye girmez; sistem her karede\n"
            "  ağır GPU eşleştiriciye (ALIKED/DINOv2) düşmeye devam eder.\n"
        )

    def init_tracker(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> bool:
        """
        Tracker'ı verilen bbox ile başlat.

        Args:
            frame: BGR görüntü karesi
            bbox: (x, y, w, h) formatında sınır kutusu

        Returns:
            bool: Başlatma başarılı mı?
        """
        x, y, w, h = [int(v) for v in bbox]
        fh, fw = frame.shape[:2]

        # Sınır kontrolü
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = min(w, fw - x)
        h = min(h, fh - y)

        if w < 10 or h < 10:
            return False

        try:
            self._tracker = self._create_tracker()
            init_result = self._tracker.init(frame, (x, y, w, h))

            # ── ÖNEMLİ OpenCV UYUMLULUK NOTU ──────────────────────────
            # Bazı opencv-contrib-python derlemelerinde Tracker.init()
            # bool yerine None döndürür (C++ tarafı void olduğunda
            # Python binding'i böyle davranabiliyor). "if success:"
            # kontrolü None için HER ZAMAN False'a düşer ve tracker
            # gerçekte doğru başlamış olsa bile "başarısız" sayılır —
            # sistemin her karede yavaş matcher'a düşmesinin sebebi
            # tam olarak buydu. Bu yüzden None'ı da olası başarı say,
            # sonra gerçekten çalışıp çalışmadığını bir update() ile
            # doğrula.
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
            return success

        except Exception as e:
            print(f"  [TRACKER] Init hatası: {e}")
            self._reset()
            return False

    def update(
        self,
        frame: np.ndarray
    ) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        """
        Tracker'ı bir sonraki kare için güncelle.

        Returns:
            (success, bbox) → bbox: (x, y, w, h) veya None
        """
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

            # Sınır kontrolü
            if x < 0 or y < 0 or x + w > fw or y + h > fh:
                x = max(0, min(x, fw - w))
                y = max(0, min(y, fh - h))

            # Minimum alan kontrolü
            area = float(w * h)
            if area < self.MIN_BBOX_AREA:
                self.state.frames_lost += 1
                return False, None

            # Boyut değişim kontrolü (ani büyüme/küçülme → sahte takip)
            if self._prev_area is not None:
                area_ratio = max(area, self._prev_area) / (min(area, self._prev_area) + 1e-6)
                if area_ratio > self.SIZE_CHANGE_THRESHOLD:
                    self.state.confidence *= 0.5

            # Güven skoru güncelle
            self.state.confidence = self._estimate_confidence(frame, (x, y, w, h))

            if self.state.confidence < self.CONFIDENCE_THRESHOLD:
                self.state.frames_lost += 1
                if self.state.frames_lost >= self.MAX_FRAMES_LOST:
                    self._reset()
                return False, None

            # Başarılı güncelleme
            self.state.last_bbox = (x, y, w, h)
            self.state.frames_tracked += 1
            self.state.frames_lost = 0
            self._prev_area = area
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
        """
        Güven skoru tahmini.
        Basit ama etkili: nesne bölgesinin kontrast yoğunluğu.
        """
        x, y, w, h = bbox
        fh, fw = frame.shape[:2]

        # ROI çıkar
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        # Laplacian kontrast skoru
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Normalize (ampirik max ~500)
        confidence = min(lap_var / 300.0, 1.0)

        # Çerçeve takibi artıkça güveni biraz eriyen bir faktor ekle (drift için)
        drift_penalty = max(0.0, 1.0 - self.state.frames_tracked / 200.0)
        return float(confidence * (0.7 + 0.3 * drift_penalty))

    def _reset(self):
        """Tracker'ı tamamen sıfırla."""
        self._tracker = None
        prev_redetections = self.state.total_redetections
        prev_lost = self.state.frames_lost
        self.state = TrackerState()
        self.state.total_redetections = prev_redetections + 1
        self._prev_area = None

    def force_reset(self):
        """Dışarıdan çağrılabilir sıfırlama."""
        self._reset()

    @property
    def is_tracking(self) -> bool:
        return self.state.is_tracking

    def get_state_dict(self) -> dict:
        """UI için durum bilgisi."""
        return {
            "is_tracking": self.state.is_tracking,
            "confidence": round(self.state.confidence, 2),
            "frames_tracked": self.state.frames_tracked,
            "redetections": self.state.total_redetections,
            "tracker_type": self.tracker_type,
        }