"""Aplikasi real-time berbasis jendela OpenCV.

    python app_opencv.py
    python app_opencv.py --camera 1 --debug --record sesi.mp4

Tombol: q = keluar, r = reset sesi, d = tampil/sembunyikan sudut (debug).
"""
from __future__ import annotations

import argparse

import cv2

import config as cfg
from pushup.overlay import draw_overlay
from pushup.pipeline import PushUpPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=cfg.MODEL_PATH)
    ap.add_argument("--weights", default=cfg.POSE_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=cfg.POSE_IMGSZ)
    ap.add_argument("--device", default=None, help="mis. cpu, cuda:0, mps")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--record", default=None, help="simpan sesi (overlay ikut terekam) ke file mp4")
    args = ap.parse_args()

    pipe = PushUpPipeline(model_path=args.model, weights=args.weights, imgsz=args.imgsz, device=args.device)
    if not pipe.model_ready:
        print("PERINGATAN: model belum ada di", args.model,
              "- hanya menghitung percobaan. Latih dulu dengan: python -m scripts.train")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} tidak bisa dibuka.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    writer, debug = None, args.debug
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipe.process_frame(frame)
            out = draw_overlay(frame, res, debug=debug)

            if args.record:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
                writer.write(out)

            cv2.imshow("Push Up Form Detector", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                pipe.reset()
            if key == ord("d"):
                debug = not debug
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    s = pipe.stats()
    print("\n=== Ringkasan sesi ===")
    print(f"Valid: {s['valid_reps']} / Percobaan: {s['attempts']} (ditolak: {s['rejected']})")
    print(f"Form benar: {s['pct_valid']:.0f}% dari repetisi yang dinilai")
    if s["most_common_error"]:
        print("Kesalahan tersering:", cfg.LABEL_SHORT[s["most_common_error"]])


if __name__ == "__main__":
    main()
