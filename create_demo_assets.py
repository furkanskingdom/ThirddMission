"""
Demo varlık oluşturucu.

Gerçek video/template yokken test için sentetik görüntüler üretir.
Kullanım: python create_demo_assets.py
"""

import cv2
import numpy as np
from pathlib import Path


def create_rgb_template(path: str, size: int = 200):
    """Belirgin köşeleri olan renkli bir RGB template oluştur."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 60

    # Arka plan dokusu
    for i in range(0, size, 10):
        cv2.line(img, (i, 0), (i, size), (70, 65, 60), 1)
        cv2.line(img, (0, i), (size, i), (70, 65, 60), 1)

    # Çok köşeli şekil (takip edilebilmesi için karakteristik)
    pts = np.array([
        [40, 20], [160, 20], [180, 60], [160, 80],
        [180, 130], [140, 160], [60, 160], [20, 130],
        [40, 80], [20, 60]
    ], np.int32)
    cv2.fillPoly(img, [pts], (100, 180, 220))
    cv2.polylines(img, [pts], True, (255, 255, 255), 2)

    # İç detaylar (LightGlue için keypoint kaynakları)
    cv2.circle(img, (100, 90), 25, (50, 100, 200), -1)
    cv2.circle(img, (100, 90), 20, (200, 220, 255), 2)
    cv2.rectangle(img, (70, 110), (130, 140), (200, 150, 50), -1)
    cv2.rectangle(img, (70, 110), (130, 140), (255, 200, 100), 2)

    # Metin (ilave doku)
    cv2.putText(img, "TARGET", (52, 105), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(path, img)
    print(f"  RGB template oluşturuldu: {path} ({size}x{size})")
    return img


def create_thermal_template(path: str, size: int = 200):
    """Termal görüntü benzeri (grayscale + sıcaklık gradyanı) template."""
    img = np.zeros((size, size), dtype=np.uint8)

    # Arka plan (soğuk)
    img[:] = 40

    # Sıcak nesne (Gaussian blob)
    cx, cy = size // 2, size // 2
    for y in range(size):
        for x in range(size):
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            val = int(220 * np.exp(-dist**2 / (2 * 40**2)))
            img[y, x] = max(img[y, x], val)

    # İkincil sıcak nokta
    cx2, cy2 = size // 3, size // 3
    for y in range(size):
        for x in range(size):
            dist = np.sqrt((x - cx2)**2 + (y - cy2)**2)
            val = int(160 * np.exp(-dist**2 / (2 * 20**2)))
            img[y, x] = max(img[y, x], val)

    # Hafif gürültü
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # False-color ile kaydet
    thermal_color = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
    cv2.imwrite(path, thermal_color)
    print(f"  Termal template oluşturuldu: {path} ({size}x{size})")
    return thermal_color


def create_test_video(
    path: str,
    template_img: np.ndarray,
    width: int = 640,
    height: int = 480,
    n_frames: int = 150,
    fps: float = 7.5,
):
    """
    Template nesneyi içeren test videosu oluştur.
    Nesne ekran içinde yavaşça hareket eder.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

    th, tw = template_img.shape[:2]
    # Nesne boyutunu küçült
    obj_w, obj_h = int(tw * 0.8), int(th * 0.8)
    obj = cv2.resize(template_img, (obj_w, obj_h))

    for i in range(n_frames):
        # Hareketli arka plan
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Doku arka planı (sahne benzeri)
        t = i / n_frames
        bg_val = int(30 + 20 * np.sin(t * np.pi * 2))
        frame[:] = bg_val

        # Rastgele arka plan detayları
        rng = np.random.RandomState(42 + i // 5)
        for _ in range(8):
            rx = rng.randint(0, width)
            ry = rng.randint(0, height)
            rr = rng.randint(10, 40)
            rc = (int(rng.uniform(20, 80)),) * 3
            cv2.circle(frame, (rx, ry), rr, rc, -1)

        # Nesne konumu: sinüsoidal hareket
        cx = int(width * 0.3 + width * 0.3 * np.sin(t * 2 * np.pi))
        cy = int(height * 0.4 + height * 0.2 * np.cos(t * 1.5 * np.pi))

        # Nesneyi yerleştir
        x1 = max(0, cx - obj_w // 2)
        y1 = max(0, cy - obj_h // 2)
        x2 = min(width, x1 + obj_w)
        y2 = min(height, y1 + obj_h)
        ox2 = x1 + (x2 - x1)
        oy2 = y1 + (y2 - y1)

        obj_crop = obj[:oy2-y1, :ox2-x1]
        frame[y1:oy2, x1:ox2] = obj_crop

        # Hafif bulanıklık (gerçekçilik)
        if i % 7 < 3:
            frame = cv2.GaussianBlur(frame, (3, 3), 0)

        writer.write(frame)

    writer.release()
    print(f"  Test videosu oluşturuldu: {path} "
          f"({width}x{height}, {n_frames} kare, {fps}fps)")


def main():
    assets_dir = Path("./assets")
    assets_dir.mkdir(exist_ok=True)

    print("Demo varlıkları oluşturuluyor...\n")

    # RGB template
    rgb_path = str(assets_dir / "template_rgb.jpg")
    rgb_img = create_rgb_template(rgb_path, size=200)

    # Termal template
    thermal_path = str(assets_dir / "template_thermal.jpg")
    thermal_img = create_thermal_template(thermal_path, size=200)

    # Test videosu (RGB template kullanarak)
    video_path = str(assets_dir / "test_video.mp4")
    create_test_video(
        video_path,
        template_img=rgb_img,
        width=640, height=480,
        n_frames=150, fps=7.5
    )

    print("\nTüm demo varlıkları hazır!")
    print("\nÇalıştırma komutları:")
    print(f"  python main.py --template {rgb_path} --video {video_path}")
    print(f"  python main.py --template {thermal_path} --video {video_path}")
    print(f"  python main.py --template {rgb_path} {thermal_path} --video {video_path}")
    print(f"  python main.py --template {rgb_path} --video 0  (webcam)")


if __name__ == "__main__":
    main()
