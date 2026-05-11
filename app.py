from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from run import load_config
from src.cat_pose_pipeline import CatPoseVideoPipeline

st.set_page_config(page_title="猫咪骨骼实时分析", layout="wide")
st.title("猫咪骨骼实时录像分析")

with st.sidebar:
    st.header("参数")
    config_path = st.text_input("配置文件", value="src/config/default.yaml")
    infer_mode = st.selectbox(
        "推理模式",
        ["pretrained_demo", "cat27_finetune"],
        format_func=lambda x: "预训练演示(17点)" if x == "pretrained_demo" else "猫27点微调模型",
    )
    source_mode = st.selectbox("输入源", ["摄像头", "视频文件"])
    camera_index = st.number_input("摄像头索引", min_value=0, value=0, step=1)
    max_frames = st.slider("最大处理帧数(0为不限)", min_value=0, max_value=5000, value=0, step=50)

uploaded_video = None
if source_mode == "视频文件":
    uploaded_video = st.file_uploader("上传视频", type=["mp4", "mov", "avi", "mkv", "webm"])

start = st.button("开始分析", type="primary")
stop = st.button("停止")

if "running" not in st.session_state:
    st.session_state.running = False

if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

frame_col, info_col = st.columns([3, 1])
frame_placeholder = frame_col.empty()

fps_placeholder = info_col.metric("FPS", "-")
inst_placeholder = info_col.metric("当前猫咪数", "-")
frame_idx_placeholder = info_col.metric("帧序号", "-")

if st.session_state.running:
    try:
        cfg = load_config(config_path, mode=infer_mode)
        pipeline = CatPoseVideoPipeline(cfg)
        pipeline.reset_tracks()

        if source_mode == "摄像头":
            cap = cv2.VideoCapture(int(camera_index))
        else:
            if uploaded_video is None:
                st.warning("请先上传视频文件")
                st.session_state.running = False
                st.stop()

            suffix = Path(uploaded_video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_video.read())
                tmp_path = tmp.name
            cap = cv2.VideoCapture(tmp_path)

        if not cap.isOpened():
            st.error("无法打开视频源")
            st.session_state.running = False
            st.stop()

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0

        frame_idx = 0
        while st.session_state.running:
            ok, frame = cap.read()
            if not ok:
                break

            vis_frame, frame_kps = pipeline.process_frame(frame, frame_idx=frame_idx, fps=fps)
            rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

            fps_placeholder.metric("FPS", f"{fps:.1f}")
            inst_placeholder.metric("当前猫咪数", str(len(frame_kps)))
            frame_idx_placeholder.metric("帧序号", str(frame_idx))

            frame_idx += 1
            if max_frames > 0 and frame_idx >= max_frames:
                break

        cap.release()
        st.session_state.running = False
        st.success("分析结束")
    except Exception as e:
        st.session_state.running = False
        st.error(f"运行失败: {e}")
else:
    st.info("点击“开始分析”以运行实时骨骼可视化")
