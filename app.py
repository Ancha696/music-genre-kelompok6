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
        mime = "image/png" if ext
