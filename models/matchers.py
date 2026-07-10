"""
Matcher modülleri:
    1. ALIKEDMatcher: RGB→RGB için yerel özellik eşleştirme (ALIKED + LightGlue)
    2. DINOv2Matcher: Cross-modal için yoğun özellik eşleştirme (DINOv2-ViTS14)

Offline mod: Tüm ağırlıklar yerel diskten yüklenir.
VRAM optimizasyonu: FP16 + torch.no_grad() + küçültülmüş giriş boyutu
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARN] PyTorch bulunamadı. Matcher'lar mock modda çalışacak.")


# ---------------------------------------------------------------------------
# Yardımcı: görüntü ön işleme
# ---------------------------------------------------------------------------

def bgr_to_tensor(
    img: np.ndarray,
    size: int,
    device: str = "cpu",
    half: bool = False,
) -> "torch.Tensor":
    """
    BGR numpy görüntüsünü normalize edilmiş CHW tensörüne çevirir.
    Returns:
        Tensor: (1, C, H, W), float32 veya float16
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR)

    tensor = torch.from_numpy(img_resized.astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    if half:
        tensor = tensor.half()
    return tensor.to(device)


def bgr_to_grayscale_tensor(
    img: np.ndarray,
    size: int,
    device: str = "cpu",
    half: bool = False,
) -> "torch.Tensor":
    """Gri tonlamalı tensor (ALIKED için)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    if half:
        tensor = tensor.half()
    return tensor.to(device)


# ---------------------------------------------------------------------------
# Mock Matcher (PyTorch olmadığında)
# ---------------------------------------------------------------------------

class MockMatcher:
    """PyTorch yokken çalışan placeholder."""
    def __init__(self, name: str):
        self.name = name
        print(f"  [MOCK] {name} — PyTorch olmadan simüle ediliyor.")

    def extract_features(self, img: np.ndarray) -> Dict:
        return {"mock": True, "shape": img.shape}

    def match(self, ref_features: Dict, frame: np.ndarray) -> Optional[Tuple[int,int,int,int]]:
        return None

    def to_half(self): return self
    def eval_mode(self): return self


# ---------------------------------------------------------------------------
# ALIKED + LightGlue Matcher (RGB → RGB)
# ---------------------------------------------------------------------------

class ALIKEDMatcher:
    """
    RGB görüntüler için ALIKED keypoint + LightGlue eşleştirici.

    VRAM stratejisi:
        - FP16 çıkarım
        - 640×640 giriş (yerine tam çözünürlük değil)
        - torch.no_grad() + torch.cuda.amp.autocast()
    """

    INPUT_SIZE = 640
    MAX_KEYPOINTS = 512

    # ALIKED eşikleri — false positive ile recall dengesi
    # MIN_MATCHES=10: orijinal 8'den biraz yukarı, ama 15 çok katıydı
    # MIN_INLIER_RATIO=0.55: orijinal 0.5'ten biraz yukarı, 0.65 çok katıydı
    # RANSAC_THRESH=3.5: 4.0 ile 3.0 arası denge noktası
    RANSAC_THRESH = 3.5
    MIN_MATCHES = 10
    MIN_INLIER_RATIO = 0.55

    def __init__(self, device: str = "cpu", weights_dir: Optional[str] = None):
        self.device = device
        self.use_half = (device == "cuda")
        self._model_aliked = None
        self._model_lg = None
        self._loaded = False
        self._weights_dir = Path(weights_dir) if weights_dir else Path("./weights")

        self._load_models()

    def _load_models(self):
        """Modelleri yükle (offline)."""
        if not TORCH_AVAILABLE:
            print("  [ALIKED] PyTorch yok → Mock mod")
            return

        try:
            from lightglue import LightGlue
            from lightglue.utils import load_image
            try:
                from lightglue.features import ALIKED
                aliked_extractor = ALIKED
            except ImportError:
                from lightglue import ALIKED as aliked_extractor

            print(f"  [ALIKED] Extractor yükleniyor (device={self.device})...")
            self._model_aliked = aliked_extractor(
                max_num_keypoints=self.MAX_KEYPOINTS,
            ).eval().to(self.device)

            print(f"  [ALIKED] LightGlue matcher yükleniyor...")
            self._model_lg = LightGlue(features="aliked").eval().to(self.device)

            # ALIKED ve LightGlue her zaman FP32 tutulur.
            # Sorun: ALIKED.extract() icinde scatter/indexing ops int64 ve bool
            # tensorler uretir. Model .half() yapilinca bu tensorler FP16
            # matmul'larla catisir → "Input type FloatTensor, weight HalfTensor"
            # hatasi. Cozum: modeli FP32'de birak, sadece giris tensoru FP32 ver.
            # RTX 4060'ta ek VRAM maliyeti ~200MB, butce dahilinde.
            # Not: use_half bayragi DINOv2 icin hala kullaniliyor.

            self._loaded = True
            print(f"  [ALIKED] Yuklendi ({self.device}, FP32 — ALIKED FP16 desteklemiyor)")

        except ImportError as e:
            print(f"  [ALIKED] LightGlue kütüphanesi bulunamadı: {e}")
            print("  [ALIKED] → Basit ORB+BF matcher ile devam edilecek.")
            self._load_orb_fallback()
        except Exception as e:
            print(f"  [ALIKED] Yükleme hatası: {e}")
            self._load_orb_fallback()

    def _load_orb_fallback(self):
        """LightGlue yoksa ORB+BFMatcher ile fallback."""
        self._orb = cv2.ORB_create(nfeatures=self.MAX_KEYPOINTS)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._loaded = True
        self._use_orb = True
        print("  [ALIKED] → ORB+BFMatcher fallback aktif.")

    def extract_features(self, img: np.ndarray) -> Dict:
        """Referans görüntüden özellik çıkar (seans başında bir kez)."""
        if not self._loaded:
            return {}

        if getattr(self, '_use_orb', False):
            return self._extract_orb(img)

        if not TORCH_AVAILABLE:
            return {}

        try:
            img_t = bgr_to_tensor(img, self.INPUT_SIZE, self.device, half=False)

            with torch.no_grad():
                feats = self._model_aliked.extract(img_t)

            feats_cpu = {}
            for k, v in feats.items():
                if torch.is_tensor(v):
                    feats_cpu[k] = v.float().cpu() if v.is_floating_point() else v.cpu()
                else:
                    feats_cpu[k] = v
            feats_cpu["_original_size"] = img.shape[:2]
            feats_cpu["_input_size"] = self.INPUT_SIZE
            return feats_cpu

        except Exception as e:
            print(f"  [ALIKED] extract_features hatası: {e}")
            return {}

    def match(
        self,
        ref_features: Dict,
        frame: np.ndarray,
        ref_original_size: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Referans özelliklerini hedef kareyle eşleştir.

        Args:
            ref_features: extract_features() çıktısı
            frame: Hedef kare (BGR)
            ref_original_size: (H, W) — bbox geometri doğrulaması için

        Returns:
            (x, y, w, h) bbox veya None
        """
        if not self._loaded or not ref_features:
            return None

        if getattr(self, '_use_orb', False):
            return self._match_orb(ref_features, frame, ref_original_size)

        if not TORCH_AVAILABLE:
            return None

        fh, fw = frame.shape[:2]

        try:
            img_t = bgr_to_tensor(frame, self.INPUT_SIZE, self.device, half=False)

            ref_feats_gpu = {}
            for k, v in ref_features.items():
                if k.startswith("_"):
                    continue
                if torch.is_tensor(v):
                    ref_feats_gpu[k] = v.to(self.device)
                    if ref_feats_gpu[k].is_floating_point():
                        ref_feats_gpu[k] = ref_feats_gpu[k].float()
                else:
                    ref_feats_gpu[k] = v

            with torch.no_grad():
                tgt_feats = self._model_aliked.extract(img_t)

                matches_out = None
                _api_error = None
                for call_fn in [
                    lambda: self._model_lg(ref_feats_gpu, tgt_feats),
                    lambda: self._model_lg({"image0": ref_feats_gpu, "image1": tgt_feats}),
                ]:
                    try:
                        matches_out = call_fn()
                        break
                    except Exception as e:
                        _api_error = e

                if matches_out is None:
                    raise RuntimeError(
                        f"LightGlue çağrısı başarısız (her iki API de denendi): {_api_error}"
                    )

            kp0 = ref_feats_gpu["keypoints"][0].float().cpu().numpy()  # (M, 2)
            kp1 = tgt_feats["keypoints"][0].float().cpu().numpy()       # (K, 2)

            if "matches0" in matches_out:
                m0 = matches_out["matches0"][0].cpu().numpy()
                valid_mask = m0 >= 0
                if valid_mask.sum() < self.MIN_MATCHES:
                    return None
                pts0 = kp0[valid_mask]
                pts1 = kp1[m0[valid_mask]]
            elif "matches" in matches_out:
                raw = matches_out["matches"][0].cpu().numpy()
                if raw.ndim == 1:
                    valid_mask = raw >= 0
                    if valid_mask.sum() < self.MIN_MATCHES:
                        return None
                    pts0 = kp0[valid_mask]
                    pts1 = kp1[raw[valid_mask]]
                else:
                    valid_mask = raw[:, 0] >= 0
                    if valid_mask.sum() < self.MIN_MATCHES:
                        return None
                    pts0 = kp0[raw[valid_mask, 0]]
                    pts1 = kp1[raw[valid_mask, 1]]
            else:
                raise RuntimeError(
                    f"LightGlue çıktısında tanınan anahtar yok. "
                    f"Mevcut anahtarlar: {list(matches_out.keys())}"
                )

            n_valid = len(pts0)

            scale_x = fw / self.INPUT_SIZE
            scale_y = fh / self.INPUT_SIZE
            pts1_scaled = pts1 * np.array([scale_x, scale_y])

            _, inlier_mask = cv2.findHomography(
                pts0.reshape(-1, 1, 2),
                pts1_scaled.reshape(-1, 1, 2),
                cv2.RANSAC, self.RANSAC_THRESH
            )

            if inlier_mask is None:
                return None

            inliers = pts1_scaled[inlier_mask.ravel() == 1]

            inlier_ratio = len(inliers) / max(n_valid, 1)
            if len(inliers) < self.MIN_MATCHES // 2 or inlier_ratio < self.MIN_INLIER_RATIO:
                return None

            bbox = self._points_to_bbox(inliers, fw, fh)

            # --- [DÜZELTME 4] Bbox Geometri Doğrulaması ---
            # Referans nesnenin aspect ratio'su bilindiğinde, matcher'ın döndürdüğü
            # bbox bu oranla uyuşmuyorsa büyük ihtimalle yanlış bir bölgedir.
            if bbox is not None and ref_original_size is not None:
                if not self._validate_bbox_geometry(bbox, ref_original_size, fw, fh):
                    return None

            return bbox

        except Exception as e:
            print(f"  [ALIKED] match hatası: {e}")
            return None
        finally:
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _validate_bbox_geometry(
        bbox: Tuple[int, int, int, int],
        ref_original_size: Tuple[int, int],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        """
        Bbox'ın referans nesneyle geometrik uyumunu kontrol et.

        Kontroller:
          1. Aspect ratio: referansın ±%100 toleransı (UAV zoom değişimine göre)
          2. Boyut: frame'in %0.5'inden küçük veya %60'ından büyük olamaz

        Returns:
            True → bbox mantıklı, kullan
            False → bbox geometrik açıdan uyumsuz, reddet
        """
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            return False

        ref_h, ref_w = ref_original_size
        if ref_h <= 0 or ref_w <= 0:
            return True  # Referans boyutu bilinmiyorsa doğrulamayı atla

        ref_aspect = ref_w / ref_h
        bbox_aspect = w / h

        # Aspect ratio toleransı: referansın 0.33× ile 3.0× arasında
        # (geniş tolerans — UAV'ın perspektif açısı bbox'ı deforme edebilir)
        if not (ref_aspect * 0.33 < bbox_aspect < ref_aspect * 3.0):
            return False

        # Boyut makullük kontrolü
        area = w * h
        frame_area = frame_w * frame_h
        if area < frame_area * 0.005:   # Frame'in %0.5'inden küçük → şüpheli
            return False
        if area > frame_area * 0.60:    # Frame'in %60'ından büyük → şüpheli
            return False

        return True

    # --- ORB Fallback ---

    def _extract_orb(self, img: np.ndarray) -> Dict:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (self.INPUT_SIZE, self.INPUT_SIZE))
        kp, desc = self._orb.detectAndCompute(resized, None)
        return {
            "keypoints": [k.pt for k in kp],
            "descriptors": desc,
            "_original_size": img.shape[:2],
            "_input_size": self.INPUT_SIZE,
            "_use_orb": True,
        }

    def _match_orb(
        self,
        ref_features: Dict,
        frame: np.ndarray,
        ref_original_size: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        fh, fw = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_resized = cv2.resize(gray, (self.INPUT_SIZE, self.INPUT_SIZE))

        kp2, desc2 = self._orb.detectAndCompute(gray_resized, None)
        desc1 = ref_features.get("descriptors")

        if desc1 is None or desc2 is None or len(kp2) < 4:
            return None

        try:
            matches = self._bf.knnMatch(desc1, desc2, k=2)
        except Exception:
            return None

        good = []
        for m_pair in matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) < self.MIN_MATCHES:
            return None

        kp1_list = ref_features["keypoints"]
        pts1 = np.float32([kp1_list[m.queryIdx] for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

        scale_x = fw / self.INPUT_SIZE
        scale_y = fh / self.INPUT_SIZE
        pts2_scaled = pts2 * np.array([scale_x, scale_y])

        _, mask = cv2.findHomography(pts1, pts2_scaled, cv2.RANSAC, self.RANSAC_THRESH)
        if mask is None:
            return None

        inliers = pts2_scaled[mask.ravel() == 1]
        inlier_ratio = len(inliers) / max(len(good), 1)
        if len(inliers) < 4 or inlier_ratio < self.MIN_INLIER_RATIO:
            return None

        bbox = self._points_to_bbox(inliers, fw, fh)

        if bbox is not None and ref_original_size is not None:
            if not self._validate_bbox_geometry(bbox, ref_original_size, fw, fh):
                return None

        return bbox

    @staticmethod
    def _points_to_bbox(
        pts: np.ndarray,
        frame_w: int,
        frame_h: int,
        margin: float = 0.05,
    ) -> Tuple[int, int, int, int]:
        """Nokta kümesinden (x, y, w, h) bbox hesapla."""
        x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
        x_max, y_max = pts[:, 0].max(), pts[:, 1].max()

        dx = (x_max - x_min) * margin
        dy = (y_max - y_min) * margin

        x = max(0, int(x_min - dx))
        y = max(0, int(y_min - dy))
        w = min(frame_w - x, int(x_max - x_min + 2 * dx))
        h = min(frame_h - y, int(y_max - y_min + 2 * dy))

        return (x, y, w, h)


# ---------------------------------------------------------------------------
# DINOv2 Matcher (Cross-Modal: Termal/Uydu → RGB)
# ---------------------------------------------------------------------------

class DINOv2Matcher:
    """
    Farklı-modal eşleştirme için DINOv2-ViTS14 yoğun özellik eşleştiricisi.

    Strateji:
        1. Referans görüntüyü patch embedding'e çevir
        2. Hedef kareyi patch embedding'e çevir
        3. Cosine Similarity ısı haritası oluştur
        4. Yüksek-aktivasyon bölgesinden bbox çıkar

    VRAM: ~1.2GB (FP16 ViT-S)
    Hız: ~80-120ms @ 448×448 (RTX 4060)
    """

    INPUT_SIZE = 448
    PATCH_SIZE = 14
    SIMILARITY_THRESHOLD = 0.65
    MIN_REGION_AREA = 0.01
    MIN_INLIER_RATIO = 0.5

    def __init__(self, device: str = "cpu", weights_dir: Optional[str] = None):
        self.device = device
        self.use_half = (device == "cuda")
        self._model = None
        self._loaded = False
        self._weights_dir = Path(weights_dir) if weights_dir else Path("./weights")
        self._n_patches = self.INPUT_SIZE // self.PATCH_SIZE  # 32

        self._load_model()

    def _load_model(self):
        """DINOv2 ViT-S/14 yükle."""
        if not TORCH_AVAILABLE:
            print("  [DINOv2] PyTorch yok → Mock mod")
            return

        try:
            print(f"  [DINOv2] ViT-S/14 yükleniyor (device={self.device})...")

            local_path = self._weights_dir / "dinov2_vits14.pt"

            if local_path.exists():
                self._model = torch.hub.load(
                    'facebookresearch/dinov2',
                    'dinov2_vits14',
                    source='github',
                    pretrained=False
                )
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning,
                                            message=".*weights_only.*")
                    state = torch.load(str(local_path), map_location="cpu",
                                       weights_only=False)
                self._model.load_state_dict(state)
                print(f"  [DINOv2] Lokal ağırlıktan yüklendi: {local_path}")
            else:
                self._model = torch.hub.load(
                    "facebookresearch/dinov2",
                    "dinov2_vits14",
                    pretrained=True,
                )
                print(f"  [DINOv2] Hub'dan yüklendi.")

            self._model = self._model.eval().to(self.device)

            if self.use_half:
                self._model = self._model.half()

            self._loaded = True
            print(f"  [DINOv2] ✓ Yüklendi ({self.device}, "
                  f"{'FP16' if self.use_half else 'FP32'})")

        except Exception as e:
            print(f"  [DINOv2] Yükleme hatası: {e}")
            print("  [DINOv2] → Dense SIFT fallback aktif.")
            self._load_sift_fallback()

    def _load_sift_fallback(self):
        """DINOv2 yoksa SIFT tabanlı fallback."""
        self._sift = cv2.SIFT_create(nfeatures=1000)
        self._bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self._loaded = True
        self._use_sift = True
        print("  [DINOv2] → SIFT fallback aktif.")

    def extract_features(self, img: np.ndarray) -> Dict:
        """Referans görüntüden DINOv2 patch embedding çıkar."""
        if not self._loaded:
            return {}

        if getattr(self, '_use_sift', False):
            return self._extract_sift(img)

        if not TORCH_AVAILABLE:
            return {}

        try:
            img_t = bgr_to_tensor(img, self.INPUT_SIZE, self.device, half=False)

            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32)
            std  = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32)
            img_t = (img_t - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

            with torch.no_grad():
                if self.use_half and torch.cuda.is_available():
                    with torch.amp.autocast(device_type="cuda"):
                        out = self._model.forward_features(img_t)
                else:
                    out = self._model.forward_features(img_t)

            patch_tokens = out["x_norm_patchtokens"]  # (1, 1024, 384)
            feats_np = patch_tokens[0].float().cpu().numpy()  # (1024, 384)

            return {
                "patch_embeddings": feats_np,
                "n_patches": self._n_patches,
                "_original_size": img.shape[:2],
                "_input_size": self.INPUT_SIZE,
            }

        except Exception as e:
            print(f"  [DINOv2] extract_features hatası: {e}")
            return {}
        finally:
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def match(
        self,
        ref_features: Dict,
        frame: np.ndarray,
        ref_original_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[Tuple[int,int,int,int]], Optional[np.ndarray]]:
        """
        Cross-modal eşleştirme.
        Returns:
            (bbox, heatmap) → bbox: (x, y, w, h) veya None
                              heatmap: [0,1] float array veya None
        """
        if not self._loaded or not ref_features:
            return None, None

        if getattr(self, '_use_sift', False):
            bbox = self._match_sift(ref_features, frame)
            return bbox, None

        if not TORCH_AVAILABLE:
            return None, None

        fh, fw = frame.shape[:2]

        try:
            tgt_features = self.extract_features(frame)
            if not tgt_features or "patch_embeddings" not in tgt_features:
                return None, None

            ref_emb = ref_features["patch_embeddings"]  # (N, D)
            tgt_emb = tgt_features["patch_embeddings"]  # (N, D)

            ref_vec = ref_emb.mean(axis=0, keepdims=True)  # (1, D)

            ref_norm = ref_vec / (np.linalg.norm(ref_vec, axis=1, keepdims=True) + 1e-8)
            tgt_norm = tgt_emb / (np.linalg.norm(tgt_emb, axis=1, keepdims=True) + 1e-8)
            similarity = (tgt_norm @ ref_norm.T).squeeze()  # (N,)

            # DINOv2 ghost-box filtresi
            # mean + 2.0*std: orijinal değer — çalışıyordu, koruyoruz
            # ABSOLUTE_THRESH 0.20 → 0.25: minimal artış, agresif değil
            dynamic_thresh = float(similarity.mean() + 2.0 * similarity.std())
            ABSOLUTE_THRESH = max(0.25, dynamic_thresh)
            if float(similarity.max()) < ABSOLUTE_THRESH:
                return None, None

            n = self._n_patches  # 32
            heatmap = similarity.reshape(n, n)  # (32, 32)

            bbox = self._heatmap_to_bbox(heatmap, fw, fh)

            # --- [DÜZELTME 6] DINOv2 Bbox Geometri Doğrulaması ---
            if bbox is not None and ref_original_size is not None:
                if not self._validate_bbox_geometry(bbox, ref_original_size, fw, fh):
                    bbox = None

            hmap_display = cv2.resize(
                heatmap.astype(np.float32), (fw, fh),
                interpolation=cv2.INTER_LINEAR
            )

            return bbox, hmap_display

        except Exception as e:
            print(f"  [DINOv2] match hatası: {e}")
            return None, None
        finally:
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _validate_bbox_geometry(
        bbox: Tuple[int, int, int, int],
        ref_original_size: Tuple[int, int],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        """
        DINOv2 heatmap'ten gelen bbox'ın referansla geometrik uyumunu kontrol et.
        DINOv2'nin 32×32 grid kısıtı nedeniyle ALIKED'e göre daha geniş
        tolerans kullanılır.
        """
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            return False

        ref_h, ref_w = ref_original_size
        if ref_h <= 0 or ref_w <= 0:
            return True

        ref_aspect = ref_w / ref_h
        bbox_aspect = w / h

        # DINOv2 için daha geniş tolerans (patch kaba çözünürlüklü)
        if not (ref_aspect * 0.25 < bbox_aspect < ref_aspect * 4.0):
            return False

        area = w * h
        frame_area = frame_w * frame_h
        if area < frame_area * 0.005:
            return False
        if area > frame_area * 0.70:
            return False

        return True

    def _heatmap_to_bbox(
        self,
        heatmap: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Similarity heatmap'inden bounding box çıkar.
        Yöntem: Eşikleme → Bağlı bileşen analizi → En büyük alan
        """
        hmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        threshold = max(self.SIMILARITY_THRESHOLD,
                        float(np.percentile(hmap_norm, 85)))
        binary = (hmap_norm >= threshold).astype(np.uint8) * 255

        binary_large = cv2.resize(binary, (frame_w, frame_h),
                                  interpolation=cv2.INTER_NEAREST)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary_large = cv2.morphologyEx(binary_large, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_large, connectivity=8
        )

        if n_labels < 2:
            return None

        min_area = int(frame_w * frame_h * self.MIN_REGION_AREA)
        best_area = 0
        best_bbox = None

        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            if area > best_area:
                best_area = area
                x = stats[i, cv2.CC_STAT_LEFT]
                y = stats[i, cv2.CC_STAT_TOP]
                w = stats[i, cv2.CC_STAT_WIDTH]
                h = stats[i, cv2.CC_STAT_HEIGHT]
                best_bbox = (x, y, w, h)

        return best_bbox

    # --- SIFT Fallback ---

    def _extract_sift(self, img: np.ndarray) -> Dict:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (self.INPUT_SIZE, self.INPUT_SIZE))
        kp, desc = self._sift.detectAndCompute(resized, None)
        return {
            "keypoints": [k.pt for k in kp],
            "descriptors": desc,
            "_original_size": img.shape[:2],
            "_input_size": self.INPUT_SIZE,
            "_use_sift": True,
        }

    def _match_sift(
        self,
        ref_features: Dict,
        frame: np.ndarray,
    ) -> Optional[Tuple[int, int, int, int]]:
        fh, fw = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.resize(gray, (self.INPUT_SIZE, self.INPUT_SIZE))

        kp2, desc2 = self._sift.detectAndCompute(gray_r, None)
        desc1 = ref_features.get("descriptors")

        if desc1 is None or desc2 is None or len(kp2) < 4:
            return None

        matches = self._bf.knnMatch(desc1, desc2, k=2)
        good = [m for m, n in matches if m.distance < 0.75 * n.distance]

        if len(good) < 8:
            return None

        kp1_list = ref_features["keypoints"]
        pts1 = np.float32([kp1_list[m.queryIdx] for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

        scale_x = fw / self.INPUT_SIZE
        scale_y = fh / self.INPUT_SIZE
        pts2_scaled = pts2 * np.array([scale_x, scale_y])

        _, mask = cv2.findHomography(pts1, pts2_scaled, cv2.RANSAC, 4.0)
        if mask is None:
            return None

        inliers = pts2_scaled[mask.ravel() == 1]
        inlier_ratio = len(inliers) / max(len(good), 1)
        if len(inliers) < 4 or inlier_ratio < self.MIN_INLIER_RATIO:
            return None

        x_min, y_min = inliers[:, 0].min(), inliers[:, 1].min()
        x_max, y_max = inliers[:, 0].max(), inliers[:, 1].max()

        x, y = int(x_min), int(y_min)
        w = min(fw - x, int(x_max - x_min))
        h = min(fh - y, int(y_max - y_min))

        if w < 10 or h < 10:
            return None

        return (x, y, w, h)


# ---------------------------------------------------------------------------
# Template Matcher (Düşük keypoint nesneler için — logo, ikon, yapay şekil)
# ---------------------------------------------------------------------------

class TemplateMatcher:
    """
    Çok ölçekli template matching + renk doğrulama.

    Ne zaman kullanılır:
        - Referans nesne az keypoint üretiyorsa (logo, daire, ikon)
        - Nesne yapay ve belirgin renk/şekle sahipse
        - ALIKED < 10 keypoint döndürdüğünde

    Strateji:
        1. Referans görüntüyü birden fazla ölçekte hazırla
        2. cv2.matchTemplate (TM_CCOEFF_NORMED) ile tara
        3. En iyi eşleşme konumunu bul
        4. Renk histogramı ile false positive filtrele
        5. NMS (Non-Maximum Suppression) ile çakışan kutları temizle

    CPU tabanlı — GPU gerektirmez, hızlı (~5-15ms).
    """

    # Eşleşme kalite eşiği (0-1 arası, yüksek = daha sıkı)
    MATCH_THRESHOLD = 0.55        # Düşük tutuyoruz — UAV yüksekten bakınca nesne küçülür

    # Kaç farklı ölçekte ara
    SCALE_LEVELS = 8              # [0.3× ... 1.5×] arası 8 ölçek

    # Renk doğrulama — histogram benzerliği eşiği
    COLOR_VERIFY_THRESH = 0.25    # Bhattacharyya mesafesi (düşük = benzer)

    # Bbox genişletme marjı
    MARGIN = 0.05

    def __init__(self, device: str = "cpu", weights_dir=None):
        self.device = device        # CPU'da çalışır, device bilgi amaçlı
        self._loaded = False
        self._ref_templates = []    # [(scale, template_bgr), ...]
        self._ref_hist = None       # Renk doğrulama için referans histogram

    def extract_features(self, img: np.ndarray) -> dict:
        """
        Referans görüntüden çok ölçekli template seti hazırla.
        """
        if img is None or img.size == 0:
            return {}

        h, w = img.shape[:2]

        # Çok ölçekli template hazırla
        scales = np.linspace(0.3, 1.5, self.SCALE_LEVELS)
        templates = []
        for scale in scales:
            new_w = max(8, int(w * scale))
            new_h = max(8, int(h * scale))
            tmpl = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            templates.append((scale, tmpl))

        # Renk histogramı (HSV üzerinde — aydınlatma değişimine dayanıklı)
        ref_hist = self._compute_color_hist(img)

        self._loaded = True

        return {
            "templates": templates,          # [(scale, ndarray), ...]
            "ref_hist": ref_hist,            # Renk doğrulama için
            "_original_size": img.shape[:2],
            "_method": "template",
        }

    def match(
        self,
        ref_features: dict,
        frame: np.ndarray,
        ref_original_size=None,
    ):
        """
        Çerçevede referansı ara.

        Returns:
            (x, y, w, h) veya None
        """
        if not ref_features or "templates" not in ref_features:
            return None

        templates = ref_features["templates"]
        ref_hist  = ref_features.get("ref_hist")
        fh, fw    = frame.shape[:2]

        best_score = -1.0
        best_bbox  = None

        # Gri frame — eşleşme için (renk doğrulama ayrıca yapılacak)
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for scale, tmpl in templates:
            th, tw = tmpl.shape[:2]

            # Template frame'den büyükse atla
            if tw > fw or th > fh:
                continue

            # Gri template
            tmpl_gray = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)

            try:
                result = cv2.matchTemplate(frame_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue

            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            if max_val < self.MATCH_THRESHOLD:
                continue

            x, y = max_loc
            bbox = (x, y, tw, th)

            # Renk doğrulama — false positive filtresi
            if ref_hist is not None:
                roi = frame[y:y+th, x:x+tw]
                if roi.size > 0:
                    roi_hist = self._compute_color_hist(roi)
                    dist = cv2.compareHist(ref_hist, roi_hist, cv2.HISTCMP_BHATTACHARYYA)
                    # Bhattacharyya: 0=aynı, 1=tamamen farklı
                    # Yüksek mesafe → renk uyuşmuyor → false positive
                    if dist > self.COLOR_VERIFY_THRESH:
                        continue

            if max_val > best_score:
                best_score = max_val
                best_bbox = bbox

        if best_bbox is None:
            return None

        # Margin ekle
        x, y, w, h = best_bbox
        dx = int(w * self.MARGIN)
        dy = int(h * self.MARGIN)
        x = max(0, x - dx)
        y = max(0, y - dy)
        w = min(fw - x, w + 2 * dx)
        h = min(fh - y, h + 2 * dy)

        return (x, y, w, h)

    @staticmethod
    def _compute_color_hist(img: np.ndarray) -> np.ndarray:
        """
        HSV renk histogramı — aydınlatma değişimine dayanıklı.
        H: 18 bin, S: 8 bin → 144 boyutlu vektör
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]
        )
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist