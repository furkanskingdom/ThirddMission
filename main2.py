"""
Task 3: Cross-Modal Object Matching Pipeline
UAV Canlı Video Akışında veya Sıralı Görüntü Klasöründe Sıfır-Shot Nesne Tespiti ve Takibi

Kullanım (Video/Webcam):
    python main.py --template ref1.jpg --video video.mp4
Kullanım (Klasörden Kare Okuma):
    python main.py --template ref1.jpg --image-dir frames_folder/
"""

import argparse
import asyncio
import sys
from pathlib import Path
import time

import cv2

from pipeline import Task3Pipeline
from utils.display import PipelineDisplay


def parse_args():
    parser = argparse.ArgumentParser(
        description="Task3: Cross-Modal Object Matching",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--template", nargs="+", required=True,
        help="Referans/template görüntü dosyaları (RGB, Termal veya Uydu)\n"
             "Örnek: --template ref1.jpg ref2.png"
    )
    parser.add_argument(
        "--video", default="0",
        help="Video dosyası yolu veya webcam index'i (varsayılan: 0)\n"
             "Örnek: --video video.mp4  veya  --video 0"
    )
    parser.add_argument(
        "--image-dir", type=str, default=None,
        help="İşlenecek karelerin bulunduğu klasör yolu. Belirtilirse --video yoksayılır.\n"
             "Örnek: --image-dir dataset/sequence_01/"
    )
    parser.add_argument(
        "--resize-target", type=int, default=640,
        help="İşleme için hedef frame küçültme boyutu (px, varsayılan: 640)"
    )
    parser.add_argument(
        "--target-fps", type=float, default=7.5,
        help="Hedef FPS (varsayılan: 7.5)"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Ekran gösterimi olmadan çalıştır"
    )
    parser.add_argument(
        "--device", default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Hesaplama cihazı (varsayılan: auto)"
    )
    parser.add_argument(
        "--matcher-backend", default="lightglue",
        choices=["lightglue", "dino_only"],
        help="Eşleştirme backend'i (varsayılan: lightglue)"
    )
    return parser.parse_args()


async def run_pipeline(args):
    """Ana asenkron pipeline döngüsü."""
    print("\n" + "=" * 60)
    print("  Task 3: Cross-Modal Object Matching Pipeline")
    print("=" * 60)

    pipeline = Task3Pipeline(
        device=args.device,
        resize_target=args.resize_target,
        matcher_backend=args.matcher_backend,
    )

    # --- Template görüntüleri yükle ve seans başlat ---
    print(f"\n[INIT] {len(args.template)} adet referans görüntü yükleniyor...")
    reference_images_info = []
    for i, template_path in enumerate(args.template):
        path = Path(template_path)
        if not path.exists():
            print(f"  [!] HATA: Dosya bulunamadı: {template_path}")
            sys.exit(1)
        img = cv2.imread(str(path))
        if img is None:
            print(f"  [!] HATA: Görüntü okunamadı: {template_path}")
            sys.exit(1)
        obj_id = f"obj_{i:02d}_{path.stem}"
        reference_images_info.append((obj_id, img))
        print(f"  [+] {path.name} → ID: {obj_id} ({img.shape[1]}x{img.shape[0]})")

    pipeline.session_initialization(reference_images_info)

    # --- Kaynak Hazırlığı (Video veya Klasör) ---
    image_paths = []
    cap = None

    if args.image_dir:
        dir_path = Path(args.image_dir)
        if not dir_path.is_dir():
            print(f"\n[!] HATA: Klasör bulunamadı: {args.image_dir}")
            sys.exit(1)

        # Desteklenen formatları bul ve alfabetik sırala
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
            image_paths.extend(dir_path.rglob(ext))
        image_paths.sort()  # İsimlerine göre sıralanması frame sırası için kritik

        if not image_paths:
            print(f"\n[!] HATA: Klasörde görüntü bulunamadı: {args.image_dir}")
            sys.exit(1)

        # İlk kareden çözünürlük bilgisini al
        first_frame = cv2.imread(str(image_paths[0]))
        frame_w, frame_h = first_frame.shape[1], first_frame.shape[0]
        total_frames = len(image_paths)

        print(f"\n[SOURCE] Klasör: {args.image_dir}")
        print(f"         Çözünürlük: {frame_w}x{frame_h} @ Hedef: {args.target_fps:.1f} FPS")
        print(f"         Toplam kare: {total_frames}")

    else:
        video_source = int(args.video) if args.video.isdigit() else args.video
        cap = cv2.VideoCapture(video_source)

        if not cap.isOpened():
            print(f"\n[!] HATA: Video kaynağı açılamadı: {args.video}")
            sys.exit(1)

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"\n[SOURCE] Video: {args.video}")
        print(f"         Çözünürlük: {frame_w}x{frame_h} @ Video FPS: {video_fps:.1f}")
        print(f"         Toplam kare: {total_frames if total_frames > 0 else 'Bilinmiyor (canlı)'}")

    print(f"\n[READY] İşleme başlıyor... Çıkmak için 'q' tuşuna basın.\n")

    # --- Display modülü ---
    display = PipelineDisplay(
        enabled=not args.no_display,
        window_name="Task3: Cross-Modal Object Matching"
    )

    # --- Ana işleme döngüsü ---
    frame_idx = 0
    frame_interval_ms = 1000.0 / args.target_fps  # ~133ms @ 7.5 FPS
    loop_start = time.perf_counter()

    while True:
        # 1. Frame Okuma
        if args.image_dir:
            if frame_idx >= len(image_paths):
                print("\n[INFO] Klasördeki tüm görüntüler işlendi.")
                break
            frame = cv2.imread(str(image_paths[frame_idx]))
            if frame is None:
                print(f"  [!] UYARI: Görüntü okunamadı, atlanıyor: {image_paths[frame_idx]}")
                frame_idx += 1
                continue
        else:
            ret, frame = cap.read()
            if not ret:
                if isinstance(video_source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        break
                else:
                    break

        frame_start = time.perf_counter()

        # Frame verisini pipeline'a gönder
        frame_data = {
            "frame_id": frame_idx,
            "image": frame.copy(),
            "timestamp": time.time(),
        }

        # Asenkron frame işleme
        result = await pipeline.process_frame_async(frame_data)

        # Ekrana çiz
        if display.enabled:
            annotated = display.render(
                frame=frame,
                detections=result["detections"],
                metrics=result["metrics"],
                tracker_states=result["tracker_states"],
            )
            display.show(annotated)

            # Tuş kontrolü
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # q veya ESC
                print("\n[EXIT] Kullanıcı tarafından durduruldu.")
                break
            elif key == ord('r'):
                pipeline.reset_trackers()
                print("[RESET] Tüm tracker'lar sıfırlandı.")

        # FPS kontrolü — hedef hızda çalış
        elapsed_ms = (time.perf_counter() - frame_start) * 1000
        wait_ms = max(0, frame_interval_ms - elapsed_ms)
        if wait_ms > 0:
            await asyncio.sleep(wait_ms / 1000.0)

        frame_idx += 1

        # Her 30 karede bir konsol özeti
        if frame_idx % 30 == 0:
            total_elapsed = time.perf_counter() - loop_start
            actual_fps = frame_idx / total_elapsed
            print(f"  [FRAME {frame_idx:05d}] "
                  f"Süre: {elapsed_ms:.1f}ms | "
                  f"Gerçek FPS: {actual_fps:.1f} | "
                  f"Tespit: {len(result['detections'])} nesne")

    # --- Temizlik ---
    if cap is not None:
        cap.release()
    display.close()
    print("\n[DONE] Pipeline sonlandırıldı.")
    pipeline.print_final_stats()


def main():
    args = parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()

    """
    Task 3: Cross-Modal Object Matching Pipeline
    UAV Canlı Video Akışında Sıfır-Shot Nesne Tespiti ve Takibi

    Kullanım:
        python main.py --template foto1.jpg foto2.jpg --video video.mp4
        python main.py --template foto1.jpg --video 0  (webcam için)
    """

    import argparse
    import asyncio
    import sys
    from pathlib import Path

    import cv2

    from pipeline import Task3Pipeline
    from utils.display import PipelineDisplay


    def parse_args():
        parser = argparse.ArgumentParser(
            description="Task3: Cross-Modal Object Matching",
            formatter_class=argparse.RawTextHelpFormatter
        )
        parser.add_argument(
            "--template", nargs="+", required=True,
            help="Referans/template görüntü dosyaları (RGB, Termal veya Uydu)\n"
                 "Örnek: --template ref1.jpg ref2.png"
        )
        parser.add_argument(
            "--video", default="0",
            help="Video dosyası yolu veya webcam index'i (varsayılan: 0)\n"
                 "Örnek: --video video.mp4  veya  --video 0"
        )
        parser.add_argument(
            "--resize-target", type=int, default=640,
            help="İşleme için hedef frame küçültme boyutu (px, varsayılan: 640)"
        )
        parser.add_argument(
            "--target-fps", type=float, default=7.5,
            help="Hedef FPS (varsayılan: 7.5)"
        )
        parser.add_argument(
            "--no-display", action="store_true",
            help="Ekran gösterimi olmadan çalıştır"
        )
        parser.add_argument(
            "--device", default="auto",
            choices=["auto", "cuda", "cpu"],
            help="Hesaplama cihazı (varsayılan: auto)"
        )
        parser.add_argument(
            "--matcher-backend", default="lightglue",
            choices=["lightglue", "dino_only"],
            help="Eşleştirme backend'i (varsayılan: lightglue)"
        )
        return parser.parse_args()


    async def run_pipeline(args):
        """Ana asenkron pipeline döngüsü."""
        # --- Pipeline başlat ---
        print("\n" + "=" * 60)
        print("  Task 3: Cross-Modal Object Matching Pipeline")
        print("=" * 60)

        pipeline = Task3Pipeline(
            device=args.device,
            resize_target=args.resize_target,
            matcher_backend=args.matcher_backend,
        )

        # --- Template görüntüleri yükle ve seans başlat ---
        print(f"\n[INIT] {len(args.template)} adet referans görüntü yükleniyor...")
        reference_images_info = []
        for i, template_path in enumerate(args.template):
            path = Path(template_path)
            if not path.exists():
                print(f"  [!] HATA: Dosya bulunamadı: {template_path}")
                sys.exit(1)
            img = cv2.imread(str(path))
            if img is None:
                print(f"  [!] HATA: Görüntü okunamadı: {template_path}")
                sys.exit(1)
            obj_id = f"obj_{i:02d}_{path.stem}"
            reference_images_info.append((obj_id, img))
            print(f"  [+] {path.name} → ID: {obj_id} ({img.shape[1]}x{img.shape[0]})")

        pipeline.session_initialization(reference_images_info)

        # --- Video kaynağını aç ---
        video_source = int(args.video) if args.video.isdigit() else args.video
        cap = cv2.VideoCapture(video_source)

        if not cap.isOpened():
            print(f"\n[!] HATA: Video kaynağı açılamadı: {args.video}")
            sys.exit(1)

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"\n[VIDEO] Kaynak: {args.video}")
        print(f"        Çözünürlük: {frame_w}x{frame_h} @ {video_fps:.1f} FPS")
        print(f"        Toplam kare: {total_frames if total_frames > 0 else 'Bilinmiyor (canlı)'}")
        print(f"\n[READY] İşleme başlıyor... Çıkmak için 'q' tuşuna basın.\n")

        # --- Display modülü ---
        display = PipelineDisplay(
            enabled=not args.no_display,
            window_name="Task3: Cross-Modal Object Matching"
        )

        # --- Ana işleme döngüsü ---
        frame_idx = 0
        frame_interval_ms = 1000.0 / args.target_fps  # ~133ms @ 7.5 FPS

        import time
        loop_start = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(video_source, str):
                    # Video bitti, başa dön
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        break
                else:
                    break

            frame_start = time.perf_counter()

            # Frame verisini pipeline'a gönder
            frame_data = {
                "frame_id": frame_idx,
                "image": frame.copy(),
                "timestamp": time.time(),
            }

            # Asenkron frame işleme
            result = await pipeline.process_frame_async(frame_data)

            # Ekrana çiz
            if display.enabled:
                annotated = display.render(
                    frame=frame,
                    detections=result["detections"],
                    metrics=result["metrics"],
                    tracker_states=result["tracker_states"],
                )
                display.show(annotated)

                # Tuş kontrolü
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q veya ESC
                    print("\n[EXIT] Kullanıcı tarafından durduruldu.")
                    break
                elif key == ord('r'):
                    # Tracker'ları sıfırla
                    pipeline.reset_trackers()
                    print("[RESET] Tüm tracker'lar sıfırlandı.")

            # FPS kontrolü — hedef hızda çalış
            elapsed_ms = (time.perf_counter() - frame_start) * 1000
            wait_ms = max(0, frame_interval_ms - elapsed_ms)
            if wait_ms > 0:
                await asyncio.sleep(wait_ms / 1000.0)

            frame_idx += 1

            # Her 30 karede bir konsol özeti
            if frame_idx % 30 == 0:
                total_elapsed = time.perf_counter() - loop_start
                actual_fps = frame_idx / total_elapsed
                print(f"  [FRAME {frame_idx:05d}] "
                      f"Süre: {elapsed_ms:.1f}ms | "
                      f"Gerçek FPS: {actual_fps:.1f} | "
                      f"Tespit: {len(result['detections'])} nesne")

        # --- Temizlik ---
        cap.release()
        display.close()
        print("\n[DONE] Pipeline sonlandırıldı.")
        pipeline.print_final_stats()


    def main():
        args = parse_args()
        asyncio.run(run_pipeline(args))


    if __name__ == "__main__":
        main()
