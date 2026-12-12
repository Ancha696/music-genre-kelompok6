"""
Music Genre Classifier - Kelompok 6 (JOS JIS BOLO)
IS794 Deep Learning - klasifikasi 5 genre (EDM, Indie, Jazz, Pop, Rock) dengan AST.

Deploy di Streamlit Community Cloud (share.streamlit.io).
Model dimuat dari Hugging Face model repo saat aplikasi berjalan,
jadi file model tidak perlu diunggah ke GitHub.
"""
import base64
import os
import tempfile

import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import streamlit as st
from transformers import ASTForAudioClassification, AutoFeatureExtractor

MODEL_ID = os.environ.get("MODEL_ID", "Exkyou/music-genre-kelompok6")
SR = 16000
CLIP_SEC = 10.0
MAX_WINDOWS = 6
GENRE_EMOJI = {"EDM": "🎧", "Indie": "🎸", "Jazz": "🎷", "Pop": "🎤", "Rock": "🤘"}
GENRE_DESC = {
    "EDM": "Ketukan elektronik & synthesizer",
    "Indie": "Nuansa alternatif & gitar independen",
    "Jazz": "Improvisasi, harmoni kompleks & brass/swing",
    "Pop": "Melodi vokal & aransemen komersial",
    "Rock": "Ritme kuat, gitar elektrik & drum dinamis",
}

LOCAL_IMAGES = {
    "DEFAULT": os.path.join("assets", "default.jpg"),
    "EDM": os.path.join("assets", "edm.jpg"),
    "Indie": os.path.join("assets", "indie.jpg"),
    "Jazz": os.path.join("assets", "jazz.jpg"),
    "Pop": os.path.join("assets", "pop.jpg"),
    "Rock": os.path.join("assets", "rock.jpg"),
}

FALLBACK_IMAGES = {
    "DEFAULT": "https://images.unsplash.com/photo-1511379938547-c1f69419868d?auto=format&fit=crop&w=1400&q=80",
    "EDM": "https://images.unsplash.com/photo-1571266028243-d220c6a23d2d?auto=format&fit=crop&w=900&q=80",
    "Indie": "https://images.unsplash.com/photo-1510915310981-49b26646691a?auto=format&fit=crop&w=900&q=80",
    "Jazz": "https://images.unsplash.com/photo-1511192336575-5a79af67a629?auto=format&fit=crop&w=900&q=80",
    "Pop": "https://images.unsplash.com/photo-1493225457124-a3eb161ffa5f?auto=format&fit=crop&w=900&q=80",
    "Rock": "https://images.unsplash.com/photo-1508700115892-45ecd05ae2ad?auto=format&fit=crop&w=900&q=80",
}


def get_image_source(key="DEFAULT"):
    local_path = LOCAL_IMAGES.get(key, LOCAL_IMAGES["DEFAULT"])
    if os.path.exists(local_path):
        ext = os.path.splitext(local_path)[1].lower().lstrip(".")
        mime = "image/png" if ext == "png" else "image/jpeg"
        with open(local_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{encoded}"
    return FALLBACK_IMAGES.get(key, FALLBACK_IMAGES["DEFAULT"])


def inject_styles():
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 980px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }

        /* Banner atas tetap memakai Gambar 1 (DEFAULT) */
        .hero-static-box {
            position: relative;
            border-radius: 18px;
            overflow: hidden;
            padding: 2rem 1.8rem;
            margin-bottom: 1.4rem;
            border: 1px solid rgba(255, 255, 255, 0.16);
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
        }
        .hero-static-bg {
            position: absolute;
            inset: 0;
            background-size: cover;
            background-position: center;
            filter: brightness(0.42) saturate(1.2);
            z-index: 0;
        }
        .hero-static-overlay {
            position: relative;
            z-index: 1;
            color: #FFFFFF;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 750;
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
        }
        .hero-sub {
            margin: 0 0 1rem 0;
            color: #E2E8F0;
            font-size: 0.98rem;
        }
        .genre-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .genre-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 600;
            color: #FFFFFF;
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.24);
        }

        /* Tab Upload & Rekam Langsung */
        div[data-testid="stTabs"] [role="tablist"] {
            gap: 0.7rem;
            margin-bottom: 0.95rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            border-radius: 14px !important;
            padding: 0.52rem 1.2rem !important;
            font-weight: 650 !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            background: #18181B !important;
            color: #E4E4E7 !important;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(120deg, rgba(168, 85, 247, 0.32), rgba(20, 184, 166, 0.32)) !important;
            color: #FFFFFF !important;
            border-color: rgba(192, 132, 252, 0.85) !important;
        }

        /* Styling langsung ke border container Streamlit agar tidak kembali abu-abu */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(135deg, #2e1065 0%, #1e1b4b 55%, #0f172a 100%) !important;
            border: 1.5px solid rgba(192, 132, 252, 0.75) !important;
            border-radius: 20px !important;
            padding: 1.15rem 1.3rem !important;
            box-shadow: 0 12px 26px rgba(46, 16, 101, 0.45) !important;
        }

        .input-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .input-card-title {
            font-size: 1.1rem;
            font-weight: 750;
            margin: 0;
            color: #FFFFFF;
        }
        .input-helper-text {
            font-size: 0.92rem;
            color: #F1F5F9;
            margin: 0.15rem 0 0.65rem 0;
            line-height: 1.45;
        }
        .input-tag-upload {
            font-size: 0.75rem;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            background: rgba(192, 132, 252, 0.22);
            border: 1px solid rgba(216, 180, 254, 0.55);
            color: #F3E8FF;
            font-weight: 650;
            white-space: nowrap;
        }
