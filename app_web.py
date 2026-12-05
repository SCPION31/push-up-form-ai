"""Aplikasi web (Streamlit + streamlit-webrtc). Berjalan LOKAL di laptop Anda.

    streamlit run app_web.py

Buka alamat yang ditampilkan (biasanya http://localhost:8501), klik START, izinkan kamera.
Video diproses oleh proses Python di komputer ini, tidak dikirim ke cloud.
Catatan: FPS versi web umumnya lebih rendah daripada app_opencv.py karena ada lapisan WebRTC.
"""
from __future__ import annotations

import functools
import threading
import time

import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import config as cfg
from pushup.overlay import draw_overlay
from pushup.pipeline import PushUpPipeline

st.set_page_config(page_title="Push Up Form Detector", layout="wide")


class PushUpProcessor(VideoProcessorBase):
    def __init__(self, model_path: str, weights: str, imgsz: int):
        self.pipeline = PushUpPipeline(model_path=model_path, weights=weights, imgsz=imgsz)
        self.debug = False
        self.lock = threading.Lock()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        with self.lock:
            res = self.pipeline.process_frame(img)
            out = draw_overlay(img, res, debug=self.debug)
        return av.VideoFrame.from_ndarray(out, format="bgr24")

    def stats(self) -> dict:
        with self.lock:
            return self.pipeline.stats()

    def reset(self) -> None:
        with self.lock:
            self.pipeline.reset()

    @property
    def model_ready(self) -> bool:
        return self.pipeline.model_ready


st.title("Push Up Form Detector")
st.caption("Pasang kamera dari SAMPING sehingga seluruh badan (kepala sampai kaki) terlihat.")

with st.sidebar:
    st.header("Pengaturan")
    model_path = st.text_input("Path model", cfg.MODEL_PATH)
    weights = st.text_input("Bobot YOLOv8-Pose", cfg.POSE_WEIGHTS)
    imgsz = st.select_slider("Ukuran input (imgsz)", options=[320, 416, 480, 640], value=cfg.POSE_IMGSZ)
    st.caption("Ubah pengaturan di atas, lalu STOP dan START ulang kamera.")
    debug = st.checkbox("Mode debug (tampilkan sudut)", value=False)
    reset = st.button("Reset sesi")

ctx = webrtc_streamer(
    key="pushup",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}}, "audio": False},
    video_processor_factory=functools.partial(PushUpProcessor, model_path, weights, imgsz),
    async_processing=True,
)

stats_box = st.empty()


def render(s: dict) -> None:
    with stats_box.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Valid", s["valid_reps"])
        c2.metric("Percobaan", s["attempts"])
        c3.metric("Ditolak (badan tidak jelas)", s["rejected"])
        c4.metric("Form benar", f"{s['pct_valid']:.0f}%")
        if s["most_common_error"]:
            st.write("Kesalahan tersering:", cfg.LABEL_SHORT[s["most_common_error"]])
        if s["label_counts"]:
            st.bar_chart({cfg.LABEL_SHORT[k]: v for k, v in s["label_counts"].items()})


if ctx.state.playing:
    if ctx.video_processor and not ctx.video_processor.model_ready:
        st.warning("Model belum ada: hanya menghitung percobaan. Latih dulu dengan `python -m scripts.train`.")
    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is not None:
            proc.debug = debug
            if reset:
                proc.reset()
                reset = False
            st.session_state["last_stats"] = proc.stats()
            render(st.session_state["last_stats"])
        time.sleep(0.5)
elif "last_stats" in st.session_state:
    st.subheader("Ringkasan sesi terakhir")
    render(st.session_state["last_stats"])
