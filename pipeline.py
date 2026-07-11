"""
Task3Pipeline: Ana asenkron pipeline orkestratörü.

Akış:
    session_initialization() → Referans görüntüleri işle
    process_frame_async()    → Her kare için: Tracker → Matcher → Sonuç
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

from utils.modality_router import ModalityRouter
from utils.tracker_wrapper import TrackerWrapper
from models.matchers import ALIKEDMatcher, DINOv2Matcher, TemplateMatcher


class Task3Pipeline:
    """
    Cross-Modal Object Matching Ana Pipeline.

    Nesne başına durum makinesi:
        IDLE → MATCHING → TRACKING → MATCHING (kayıp durumunda)

    VRAM Stratejisi:
        - Modeller FP16
        - Her kare sonrası torch.cuda.empty_cache()
        - Sadece aktif nesne için GPU belleği kullan
    """

    def __init__(
        self,
        device: str = "auto",
        resize_target: int = 640,
        matcher_backend: str = "lightglue",
        weights_dir: str = "./weights",
        modality_override: Optional[str] = None,
    ):
        # Cihaz seç
        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        self.resize_target = resize_target
        self.weights_dir = weights_dir
        # Modalite override — None ise otomatik tespit, "RGB" veya "CROSS_MODAL" ise zorla
        self._modality_override = modality_override

        print(f"\n[PIPELINE] Cihaz: {self.device.upper()}")
        self._print_vram_info()

        # Modeller
        print(f"\n[PIPELINE] Modeller yükleniyor...")
        t0 = time.perf_counter()

        self._aliked_matcher = ALIKEDMatcher(
            device=self.device,
            weights_dir=weights_dir,
        )
        self._dino_matcher = DINOv2Matcher(
            device=self.device,
            weights_dir=weights_dir,
        )
        self._template_matcher = TemplateMatcher(
            device=self.device,
        )

        load_time = time.perf_counter() - t0
        print(f"[PIPELINE] Modeller yüklendi ({load_time:.1f}s)")

        # Yönlendiriciler ve durum
        self._router = ModalityRouter()
        self._reference_dict: Dict[str, Dict] = {}
        self._trackers: Dict[str, TrackerWrapper] = {}
        self._heatmaps: Dict[str, Optional[np.ndarray]] = {}

        # Metrikler
        self._latency_history: deque = deque(maxlen=30)
        self._frame_count: int = 0
        self._start_time: float = time.perf_counter()
        self._match_counts: Dict[str, int] = {}
        self._track_counts: Dict[str, int] = {}

        # Asyncio kilidi (GPU'ya eş zamanlı erişimi önle)
        self._gpu_lock = asyncio.Lock()

        # ---- Ghost-box (Hayalet Kutu) Önleme ----
        # Teyit parametreleri — orijinal 2/0.25'ten biraz yukarı
        # 3 kare: ekstra 1 kare false positive için anlamlı bariyer
        # 0.30 IoU: 0.25'ten hafifçe yukarı, ama 0.40 gibi agresif değil
        self.CONFIRM_FRAMES = 3
        self.CONFIRM_IOU_THRESH = 0.30

        # ---- Periyodik Kimlik Doğrulama ----
        self.VERIFY_INTERVAL = 10
        self.VERIFY_IOU_MIN = 0.20
        self._frames_since_verify: Dict[str, int] = {}
        self._pending_candidates: Dict[str, Dict] = {}

        # ---- [DÜZELTME 8] Nesne Arama Penceresi (MAX_SEARCH_FRAMES) ----
        #
        # Sorun: Nesne kadrajdan çıktığında sistem sürekli eşleştirme yapıyor
        # ve eninde sonunda çimen/kaldırım gibi benzer dokulu bir yüzeye
        # "yapışıyordu". Bu false positive'in kökü: matcher'ın "nesne yok"
        # diyecek zamanı veya sınırı yoktu.
        #
        # Çözüm: Tracker kaybedildikten sonra en fazla MAX_SEARCH_FRAMES kare
        # boyunca GPU matcher çalışır. Bu süre dolduğunda matcher durdurulur
        # ve nesne "absent" (yok) olarak işaretlenir. Nesne yeniden görünürse
        # sayaç otomatik sıfırlanır.
        #
        # 7.5 FPS'de 45 kare ≈ 6 saniye → nesne 6 saniye içinde geri dönmezse
        # sistem aramayı bırakır, false positive riski ortadan kalkar.
        # MAX_SEARCH_FRAMES = 99999: pratikte sinırsız arama.
        # Nesne videonun herhangi bir anında kadraja girebilir;
        # aramayı durdurmak false negative uretir. False positive kontrolu
        # matcher eslikleri ve CONFIRM mekanizmasına birakiliyor.
        self.MAX_SEARCH_FRAMES = 99999       # [DUZELTİLDİ: 45 → sinırsız]
        self._frames_since_last_seen: Dict[str, int] = {}   # [YENİ]

    # -----------------------------------------------------------------------
    # Seans Başlatma
    # -----------------------------------------------------------------------

    def session_initialization(
        self,
        reference_images_info: List[Tuple[str, np.ndarray]],
    ):
        """
        Seans başında çalışır.
        Her referans görüntü için:
            1. Modalite tespiti
            2. Özellik çıkarımı
            3. Tracker başlatma
        """
        print(f"\n[SESSION] {len(reference_images_info)} referans görüntü işleniyor...")

        for obj_id, ref_img in reference_images_info:
            t0 = time.perf_counter()

            modal_info = self._router.determine_modality_verbose(ref_img)

            if self._modality_override is not None:
                modality = self._modality_override
                modal_reason = f"CLI override ({self._modality_override})"
                modal_conf = 1.0
                print(f"  [{obj_id}] Modalite: {modality} (OVERRIDE — otomatik tespit atlandı)")
                print(f"           Tespit sonucu: {modal_info['modality']} "
                      f"({modal_info['confidence']:.0%}, '{modal_info['reason']}')")
            else:
                modality = modal_info["modality"]
                modal_reason = modal_info["reason"]
                print(f"  [{obj_id}] Modalite: {modality} "
                      f"(güven: {modal_info['confidence']:.0%})")
                print(f"           Neden: {modal_reason}")

            if modality == "RGB":
                features = self._aliked_matcher.extract_features(ref_img)
                matcher_name = "ALIKED+LightGlue"
            elif modality == "TEMPLATE":
                features = self._template_matcher.extract_features(ref_img)
                matcher_name = "TemplateMatcher"
            else:
                features = self._dino_matcher.extract_features(ref_img)
                matcher_name = "DINOv2"

            if not features:
                print(f"  [{obj_id}] [!] Özellik çıkarımı başarısız! "
                      f"Bu nesne atlanıyor.")
                continue

            elapsed = (time.perf_counter() - t0) * 1000

            self._reference_dict[obj_id] = {
                "modality": modality,
                "features": features,
                "original_size": ref_img.shape[:2],   # (H, W) — geometri doğrulaması için
                "matcher": matcher_name,
            }
            self._trackers[obj_id] = TrackerWrapper(tracker_type="CSRT")
            self._heatmaps[obj_id] = None
            self._match_counts[obj_id] = 0
            self._track_counts[obj_id] = 0
            self._frames_since_last_seen[obj_id] = 0   # [YENİ]

            print(f"  [{obj_id}] ✓ Hazır — "
                  f"Matcher: {matcher_name}, "
                  f"Süre: {elapsed:.0f}ms")

        print(f"\n[SESSION] {len(self._reference_dict)} nesne aktif.\n")

    # -----------------------------------------------------------------------
    # Ana Frame İşleme
    # -----------------------------------------------------------------------

    async def process_frame_async(
        self,
        frame_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Her kareyi asenkron işle.

        Args:
            frame_data: {
                "frame_id": int,
                "image": np.ndarray (BGR),
                "timestamp": float,
            }

        Returns:
            {
                "detections": [...],
                "metrics": {...},
                "tracker_states": {...},
                "heatmaps": {...},
            }
        """
        t_start = time.perf_counter()
        frame = frame_data["image"]
        frame_id = frame_data.get("frame_id", self._frame_count)
        fh, fw = frame.shape[:2]

        detections: List[Dict] = []
        tracker_states: Dict[str, Dict] = {}
        heatmaps: Dict[str, np.ndarray] = {}

        for obj_id, ref_data in self._reference_dict.items():
            tracker = self._trackers[obj_id]
            bbox = None
            method = "matcher"

            # ── ADIM 1: Tracker güncelle ──────────────────────────────────
            if tracker.is_tracking:
                success, track_bbox = tracker.update(frame)
                if success:
                    bbox = track_bbox
                    method = "tracker"
                    self._track_counts[obj_id] += 1

                    # Nesne görüldü → arama sayacını sıfırla
                    self._frames_since_last_seen[obj_id] = 0   # [YENİ]

                    # ── Periyodik kimlik doğrulama ────────────────────────
                    self._frames_since_verify[obj_id] = (
                        self._frames_since_verify.get(obj_id, 0) + 1
                    )
                    if self._frames_since_verify[obj_id] >= self.VERIFY_INTERVAL:
                        self._frames_since_verify[obj_id] = 0

                        async with self._gpu_lock:
                            verify_bbox, verify_hmap = await asyncio.get_running_loop().run_in_executor(
                                None, self._run_matcher, ref_data, frame, obj_id,
                            )

                        if verify_hmap is not None:
                            heatmaps[obj_id] = verify_hmap
                            self._heatmaps[obj_id] = verify_hmap
                        iou_val = self._iou(bbox, verify_bbox) if verify_bbox is not None else -1.0
                        print(f"  [DEBUG][{obj_id}] frame={frame_id} "
                              f"tracker_bbox={bbox} "
                              f"verify_bbox={verify_bbox} "
                              f"IoU={iou_val:.3f} "
                              f"(min_required={self.VERIFY_IOU_MIN})")

                        still_valid = (
                            verify_bbox is not None
                            and self._iou(bbox, verify_bbox) >= self.VERIFY_IOU_MIN
                        )
                        if not still_valid:
                            print(f"  [{obj_id}] [!] Periyodik doğrulama başarısız — "
                                  f"tracker referansla örtüşmüyor. Yeniden eşleştirmeye "
                                  f"dönülüyor.")
                            tracker.force_reset()
                            bbox = None
                            method = "matcher"

            # ── ADIM 2: Eşleştirme (Tracker yoksa) ───────────────────────
            if not tracker.is_tracking:

                # --- [DÜZELTME 8 devamı] Arama penceresi kontrolü ---
                # Nesne kaybolduğundan bu yana kaç kare geçti?
                frames_searching = self._frames_since_last_seen.get(obj_id, 0)

                if frames_searching >= self.MAX_SEARCH_FRAMES:
                    # Nesne çok uzun süredir görünmüyor.
                    # GPU matcher çalıştırmayı durdur — false positive riski yüksek.
                    # Sayacı MAX'ta sabitle; nesne yeniden göründüğünde sıfırlanacak.
                    tracker_states[obj_id] = tracker.get_state_dict()
                    continue  # Bu kare için detection ekleme, matcher çalıştırma

                self._frames_since_last_seen[obj_id] = frames_searching + 1
                self._frames_since_verify[obj_id] = 0

                async with self._gpu_lock:
                    bbox, hmap = await asyncio.get_running_loop().run_in_executor(
                        None,
                        self._run_matcher,
                        ref_data, frame, obj_id,
                    )

                if hmap is not None:
                    heatmaps[obj_id] = hmap
                    self._heatmaps[obj_id] = hmap

                if bbox is not None:
                    confirmed = self._confirm_candidate(obj_id, bbox)
                    if not confirmed:
                        bbox = None  # Henüz teyit edilmedi
                    else:
                        method = "matcher"
                        self._match_counts[obj_id] += 1

                        # Teyitli eşleşme → arama sayacını sıfırla, tracker başlat
                        self._frames_since_last_seen[obj_id] = 0   # [YENİ]

                        try:
                            init_ok = tracker.init_tracker(frame, bbox)
                        except RuntimeError as e:
                            init_ok = False
                            print(str(e))
                        if not init_ok:
                            print(f"  [{obj_id}] [!] Tracker başlatılamadı "
                                  f"(bbox={bbox}). Bir sonraki karede tekrar "
                                  f"eşleştirme denenecek.")

            # ── ADIM 3: Sonuçları kaydet ──────────────────────────────────
            if bbox is not None:
                x, y, w, h = [int(v) for v in bbox]
                x1, y1 = max(0, x), max(0, y)
                x2 = min(fw, x + w)
                y2 = min(fh, y + h)

                if x2 > x1 and y2 > y1:
                    detections.append({
                        "object_id": obj_id,
                        "top_left_x": x1,
                        "top_left_y": y1,
                        "bottom_right_x": x2,
                        "bottom_right_y": y2,
                        "method": method,
                        "modality": ref_data["modality"],
                    })

            tracker_states[obj_id] = tracker.get_state_dict()

        # Metrikler
        latency_ms = (time.perf_counter() - t_start) * 1000
        self._latency_history.append(latency_ms)
        self._frame_count += 1

        elapsed_total = time.perf_counter() - self._start_time
        actual_fps = self._frame_count / max(elapsed_total, 1e-9)

        metrics = {
            "frame_id": frame_id,
            "latency_ms": latency_ms,
            "avg_latency_ms": sum(self._latency_history) / len(self._latency_history),
            "actual_fps": actual_fps,
            "total_frames": self._frame_count,
        }

        return {
            "detections": detections,
            "metrics": metrics,
            "tracker_states": tracker_states,
            "heatmaps": heatmaps,
        }

    def _run_matcher(
        self,
        ref_data: Dict,
        frame: np.ndarray,
        obj_id: str,
    ) -> Tuple[Optional[Tuple], Optional[np.ndarray]]:
        """
        Senkron eşleştirme işlevi (executor'da çalışır).

        ref_data["original_size"] matcher'lara iletilir — bu sayede
        geometri doğrulaması (aspect ratio, bbox boyutu) matcher içinde
        yapılabilir.
        """
        modality = ref_data["modality"]
        features = ref_data["features"]
        ref_original_size = ref_data.get("original_size")   # [YENİ: geometri doğrulaması için]

        try:
            if modality == "RGB":
                bbox = self._aliked_matcher.match(features, frame, ref_original_size)
                return bbox, None
            elif modality == "TEMPLATE":
                bbox = self._template_matcher.match(features, frame, ref_original_size)
                return bbox, None
            else:  # CROSS_MODAL
                bbox, heatmap = self._dino_matcher.match(features, frame, ref_original_size)
                return bbox, heatmap
        except Exception as e:
            print(f"  [{obj_id}] Matcher hatası: {e}")
            return None, None

    # -----------------------------------------------------------------------
    # Yardımcı Metodlar
    # -----------------------------------------------------------------------

    def _confirm_candidate(self, obj_id: str, bbox: Tuple[int, int, int, int]) -> bool:
        """
        Tek karelik gürültülü eşleşmeleri elemek için:
        Aynı obj_id için önceki adayla IoU >= eşik ise sayaç artar.
        Sayaç CONFIRM_FRAMES'e ulaşınca kutu "gerçek" kabul edilir.
        Farklı bir bölge gelirse sayaç sıfırlanır (yeni aday olarak başlar).

        [DÜZELTME 7 devamı]
        CONFIRM_FRAMES=3 ve CONFIRM_IOU_THRESH=0.30 kombinasyonu:
        Gerçek dama tahtası → bbox tutarlı, 3 kare boyunca 0.30 IoU geçer
        Yanlış yüzey → bbox gürültülü, IoU tutarsız → geçemez
        """
        prev = self._pending_candidates.get(obj_id)

        if prev is not None and self._iou(prev["bbox"], bbox) >= self.CONFIRM_IOU_THRESH:
            prev["bbox"] = bbox
            prev["count"] += 1
        else:
            self._pending_candidates[obj_id] = {"bbox": bbox, "count": 1}

        if self._pending_candidates[obj_id]["count"] >= self.CONFIRM_FRAMES:
            del self._pending_candidates[obj_id]
            return True
        return False

    @staticmethod
    def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        """İki (x, y, w, h) kutusu arasında Intersection-over-Union hesapla."""
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter_w, inter_h = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter_area = inter_w * inter_h

        union_area = aw * ah + bw * bh - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def reset_trackers(self):
        """Tüm tracker'ları zorla sıfırla (R tuşuna basıldığında)."""
        for tracker in self._trackers.values():
            tracker.force_reset()
        self._pending_candidates.clear()
        # Arama sayaçlarını da sıfırla — kullanıcı R'ye bastığında yeniden aramaya başla
        for obj_id in self._frames_since_last_seen:
            self._frames_since_last_seen[obj_id] = 0

    def _print_vram_info(self):
        """VRAM bilgisini konsola yaz."""
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                total_mb = props.total_memory / 1024**2
                print(f"         GPU: {props.name}")
                print(f"         VRAM: {total_mb:.0f} MB")
            else:
                print("         GPU: Yok (CPU modu)")
        except Exception:
            pass

    def print_final_stats(self):
        """Bitiş istatistiklerini yazdır."""
        print("\n" + "="*50)
        print("  Final İstatistikler")
        print("="*50)

        elapsed = time.perf_counter() - self._start_time
        fps = self._frame_count / max(elapsed, 1)
        avg_lat = (sum(self._latency_history) / len(self._latency_history)
                   if self._latency_history else 0)

        print(f"  Toplam kare:    {self._frame_count}")
        print(f"  Toplam süre:    {elapsed:.1f}s")
        print(f"  Ortalama FPS:   {fps:.1f}")
        print(f"  Ortalama gecikme: {avg_lat:.1f}ms")

        for obj_id in self._reference_dict:
            matches = self._match_counts.get(obj_id, 0)
            tracks = self._track_counts.get(obj_id, 0)
            total = matches + tracks
            track_ratio = tracks / max(total, 1) * 100
            print(f"\n  [{obj_id}]")
            print(f"    Matcher çağrısı: {matches}")
            print(f"    Tracker karesi:  {tracks} ({track_ratio:.0f}%)")

        print("="*50)