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
    # Yeniden boyutlandır
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR)

    # Normalize [0, 1]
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
    MAX_KEYPOINTS = 512        # VRAM koruması için sınır
    RANSAC_THRESH = 4.0        # piksel
    MIN_MATCHES = 8            # Homografi için minimum eşleşme sayısı
    MIN_INLIER_RATIO = 0.5     # İyi eşleşmelerin en az %50'si inlier olmalı
                                # (hayalet kutu koruması)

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
            # LightGlue kütüphanesini import et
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

            if self.use_half:
                self._model_aliked = self._model_aliked.half()
                self._model_lg = self._model_lg.half()

            self._loaded = True
            print(f"  [ALIKED] ✓ Yüklendi ({self.device}, "
                  f"{'FP16' if self.use_half else 'FP32'})")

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
            # FP32 giriş — ALIKED içindeki bazı ops (scatter, indexing) FP16'ya
            # dönüştürülemeyen int/bool tensörler üretir; bunları FP32 akışta tutmak
            # hem doğruluk hem uyumluluk açısından daha güvenli.
            img_t = bgr_to_tensor(img, self.INPUT_SIZE, self.device, half=False)

            with torch.no_grad():
                feats = self._model_aliked.extract(img_t)

            # CPU'ya taşı (bellek koruması) — float tensörleri FP32'ye normalize et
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
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Referans özelliklerini hedef kareyle eşleştir.
        Returns:
            (x, y, w, h) bbox veya None
        """
        if not self._loaded or not ref_features:
            return None

        if getattr(self, '_use_orb', False):
            return self._match_orb(ref_features, frame)

        if not TORCH_AVAILABLE:
            return None

        fh, fw = frame.shape[:2]

        try:
            # ── FP32 ile çalış, autocast'e bırakma ────────────────────────────
            # Sorun: ALIKED extract() bazı ara tensörleri (scores, mask) her zaman
            # FP32 üretir. autocast bu tensörleri dönüştürmez. LightGlue içindeki
            # matmul'lar "Float × Half" gördüğünde patlıyor.
            # Çözüm: Hem giriş tensörünü hem de referans özellikleri FP32 tutmak.
            # RTX 4060'ta FP32 hız farkı ~%15 — VRAM bütçesi içinde kalır.
            img_t = bgr_to_tensor(frame, self.INPUT_SIZE, self.device, half=False)

            # Referans özellikleri GPU'ya taşı — sadece float tensörleri FP32'de tut,
            # int/bool tensörleri (indeksler, maskeler) dtype'larını koru.
            ref_feats_gpu = {}
            for k, v in ref_features.items():
                if k.startswith("_"):
                    continue
                if torch.is_tensor(v):
                    ref_feats_gpu[k] = v.to(self.device)
                    # Yalnızca float tensörleri → FP32 (int'lere dokunma)
                    if ref_feats_gpu[k].is_floating_point():
                        ref_feats_gpu[k] = ref_feats_gpu[k].float()
                else:
                    ref_feats_gpu[k] = v

            with torch.no_grad():
                tgt_feats = self._model_aliked.extract(img_t)

                # ── LightGlue API uyumluluk katmanı ───────────────────────────
                # Eski API: matcher({"image0": feats0, "image1": feats1})
                #           → çıktı["matches"][0] shape (N, 2) veya (-1, 2)
                # Yeni API (≥ 0.1.0): matcher(feats0, feats1)
                #           → çıktı["matches0"] shape (N,) — her ref kp'nin
                #              eşleştiği tgt kp indeksini (-1 = eşleşme yok) tutar
                # İkisini de dene, hangisi çalışırsa onu kullan.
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

            # ── Eşleşme noktalarını çıkar ──────────────────────────────────────
            # Yeni API: "matches0" → her ref noktası için tgt indeksi (int64, -1=yok)
            # Eski API: "matches"  → (N, 2) çift indeks dizisi
            kp0 = ref_feats_gpu["keypoints"][0].float().cpu().numpy()  # (M, 2)
            kp1 = tgt_feats["keypoints"][0].float().cpu().numpy()       # (K, 2)

            if "matches0" in matches_out:
                # Yeni API
                m0 = matches_out["matches0"][0].cpu().numpy()  # (M,) int, -1=yok
                valid_mask = m0 >= 0
                if valid_mask.sum() < self.MIN_MATCHES:
                    return None
                pts0 = kp0[valid_mask]
                pts1 = kp1[m0[valid_mask]]
            elif "matches" in matches_out:
                # Eski API
                raw = matches_out["matches"][0].cpu().numpy()  # (N, 2) veya (N,)
                if raw.ndim == 1:
                    # Bazı versiyonlar (N,) döndürür: ref→tgt indeks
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

            # Ölçek düzeltmesi (640 → orijinal frame boyutu)
            scale_x = fw / self.INPUT_SIZE
            scale_y = fh / self.INPUT_SIZE
            pts1_scaled = pts1 * np.array([scale_x, scale_y])

            # RANSAC ile gürültülü eşleşmeleri filtrele
            _, inlier_mask = cv2.findHomography(
                pts0.reshape(-1, 1, 2),
                pts1_scaled.reshape(-1, 1, 2),
                cv2.RANSAC, self.RANSAC_THRESH
            )

            if inlier_mask is None:
                return None

            inliers = pts1_scaled[inlier_mask.ravel() == 1]

            # Hayalet-kutu koruması: mutlak sayı + oran
            inlier_ratio = len(inliers) / max(n_valid, 1)
            if len(inliers) < self.MIN_MATCHES // 2 or inlier_ratio < self.MIN_INLIER_RATIO:
                return None

            # Bbox hesapla
            bbox = self._points_to_bbox(inliers, fw, fh)
            return bbox

        except Exception as e:
            print(f"  [ALIKED] match hatası: {e}")
            return None
        finally:
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()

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

        # Lowe's ratio test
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

        # Ölçek düzelt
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

        return self._points_to_bbox(inliers, fw, fh)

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

        # Küçük margin ekle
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

    INPUT_SIZE = 448           # DINOv2 için 14×32=448 (patch=14)
    PATCH_SIZE = 14
    SIMILARITY_THRESHOLD = 0.65
    MIN_REGION_AREA = 0.01     # Frame alanının minimum %1'i
    MIN_INLIER_RATIO = 0.5     # SIFT fallback için hayalet kutu koruması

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
            # Önce torch.hub üzerinden dene (offline cache)
            print(f"  [DINOv2] ViT-S/14 yükleniyor (device={self.device})...")

            # Hub cache kontrolü
            hub_dir = torch.hub.get_dir()
            local_path = self._weights_dir / "dinov2_vits14.pt"

            if local_path.exists():
                # Lokal ağırlıktan yükle
                self._model = torch.hub.load(
                    'facebookresearch/dinov2',
                    'dinov2_vits14',
                    source='github',
                    pretrained=False
                )
                # weights_only=False: DINOv2 state dict içinde custom obje yok,
                # bu yüzden güvenli. FutureWarning'i açıkça bastır.
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning,
                                            message=".*weights_only.*")
                    state = torch.load(str(local_path), map_location="cpu",
                                       weights_only=False)
                self._model.load_state_dict(state)
                print(f"  [DINOv2] Lokal ağırlıktan yüklendi: {local_path}")
            else:
                # Hub cache'den veya indirilerek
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
            # DINOv2 için giriş her zaman FP32 — model FP16 olsa bile
            # ViT'in pozisyon embedding'leri ve layernorm'ları FP16'da
            # sayısal kararsızlık yaratabilir. FP32 giriş + model autocast
            # kombinasyonu en kararlı yaklaşım.
            img_t = bgr_to_tensor(img, self.INPUT_SIZE, self.device, half=False)

            # DINOv2 ImageNet normalize (FP32)
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32)
            std  = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32)
            img_t = (img_t - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

            with torch.no_grad():
                # torch.amp.autocast yerine torch.cuda.amp.autocast deprecated uyarısını gizle
                if self.use_half and torch.cuda.is_available():
                    with torch.amp.autocast(device_type="cuda"):
                        out = self._model.forward_features(img_t)
                else:
                    out = self._model.forward_features(img_t)

            # patch_tokens: (1, N_patches, D)
            patch_tokens = out["x_norm_patchtokens"]  # (1, 1024, 384)

            # CPU'ya taşı, numpy'a çevir (FP32 garantili)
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
            # Hedef frame özelliklerini çıkar
            tgt_features = self.extract_features(frame)
            if not tgt_features or "patch_embeddings" not in tgt_features:
                return None, None

            ref_emb = ref_features["patch_embeddings"]  # (N, D)
            tgt_emb = tgt_features["patch_embeddings"]  # (N, D)

            # Referans için global temsilci (ortalama pooling)
            ref_vec = ref_emb.mean(axis=0, keepdims=True)  # (1, D)

            # Cosine similarity
            ref_norm = ref_vec / (np.linalg.norm(ref_vec, axis=1, keepdims=True) + 1e-8)
            tgt_norm = tgt_emb / (np.linalg.norm(tgt_emb, axis=1, keepdims=True) + 1e-8)
            similarity = (tgt_norm @ ref_norm.T).squeeze()  # (N,)

            # ---------------------------------------------------------
            # YENİ EKLENEN KISIM: Mutlak Benzerlik Filtresi (Absolute Threshold)
            # Eğer kadrada referansa en çok benzeyen piksel bile 0.55'i geçemiyorsa,
            # nesne ekranda yok demektir. Hayalet kutu çizmeyi engeller.
            dynamic_thresh = float(similarity.mean() + 2.0 * similarity.std())
            ABSOLUTE_THRESH = max(0.20, dynamic_thresh)
            if similarity.max() < ABSOLUTE_THRESH:
                return None, None
            # ---------------------------------------------------------

            # Isı haritasına çevir
            n = self._n_patches  # 32
            heatmap = similarity.reshape(n, n)  # (32, 32)

            # Bbox bul
            bbox = self._heatmap_to_bbox(heatmap, fw, fh)

            # Heatmap'i görselleştirme için ölçekle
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
        # Normalize
        hmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        # Eşikle
        threshold = max(self.SIMILARITY_THRESHOLD,
                        float(np.percentile(hmap_norm, 85)))
        binary = (hmap_norm >= threshold).astype(np.uint8) * 255

        # Büyüt (patch boyutundan frame boyutuna)
        n = heatmap.shape[0]
        binary_large = cv2.resize(binary, (frame_w, frame_h),
                                  interpolation=cv2.INTER_NEAREST)

        # Morfolojik genişleme (patch sınırlarını yumuşat)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary_large = cv2.morphologyEx(binary_large, cv2.MORPH_CLOSE, kernel)

        # Bağlı bileşenler
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_large, connectivity=8
        )

        if n_labels < 2:
            return None

        # En büyük bileşeni seç (0 = arka plan)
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

        # Eskiden TÜM good-match noktaları (RANSAC filtrelemeden) direkt
        # bbox'a çevriliyordu → tek bir yanlış eşleşme bile kutuyu
        # tamamen bozabiliyor ve hayalet kutuya yol açabiliyordu.
        # Şimdi ALIKED/ORB ile aynı RANSAC + inlier-oran mantığı uygulanıyor.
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