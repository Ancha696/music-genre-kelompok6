"""
Music Genre Classifier - Kelompok 6 (JOS JIS BOLO)
IS794 Deep Learning - klasifikasi 5 genre (EDM, Indie, Jazz, Pop, Rock) dengan AST.

Deploy di Streamlit Community Cloud (share.streamlit.io).
Model dimuat dari Hugging Face model repo saat aplikasi berjalan,
jadi file model tidak perlu diunggah ke GitHub.
"""
import os
import tempfile

import numpy as np
import librosa
import torch
import streamlit as st
from transformers import ASTForAudioClassification, AutoFeatureExtractor

# ID model di Hugging Face Hub (model repo, BUKAN Space). Boleh di-override lewat
# environment variable MODEL_ID saat testing lokal.
MODEL_ID = os.environ.get("MODEL_ID", "Exkyou/music-genre-kelompok6")
SR = 16000
CLIP_SEC = 10.0
MAX_WINDOWS = 6


@st.cache_resource(show_spinner="Memuat model AST (sekali saja)...")
def load_model():
    torch.set_num_threads(1)  # hemat memori di server gratis
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = ASTForAudioClassification.from_pretrained(MODEL_ID).eval()
    genres = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return feature_extractor, model, genres


def predict(audio_path, feature_extractor, model, genres):
    """Klasifikasi satu file audio. Lagu panjang dipotong beberapa jendela 10 detik,
    probabilitasnya dirata-ratakan."""
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    win = int(SR * CLIP_SEC)
    if len(y) <= win:
        chunks = [np.pad(y, (0, win - len(y)))]
    else:
        n = min(MAX_WINDOWS, int(np.ceil(len(y) / win)))
        starts = np.linspace(0, len(y) - win, n).astype(int)
        chunks = [y[s:s + win] for s in starts]
    inputs = feature_extractor(chunks, sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1).mean(dim=0).numpy()
    return {g: float(p) for g, p in zip(genres, probs)}


def main():
    st.set_page_config(page_title="Music Genre Classifier - Kelompok 6", page_icon="🎵")
    st.title("🎵 Music Genre Classifier")
    st.caption(
        "Kelompok 6 (JOS JIS BOLO) · IS794 Deep Learning — klasifikasi 5 genre "
        "(EDM, Indie, Jazz, Pop, Rock) dengan Audio Spectrogram Transformer."
    )

    feature_extractor, model, genres = load_model()

    uploaded = st.file_uploader(
        "Upload file audio (WAV, MP3, OGG, FLAC, M4A)",
        type=["wav", "mp3", "ogg", "flac", "m4a"],
    )

    if uploaded is not None:
        st.audio(uploaded)
        suffix = os.path.splitext(uploaded.name)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name
        try:
            with st.spinner("Menganalisis audio..."):
                probs = predict(tmp_path, feature_extractor, model, genres)
        finally:
            os.unlink(tmp_path)

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        st.subheader(f"Prediksi genre: {ranked[0][0]}")
        for genre, p in ranked:
            st.progress(float(p), text=f"{genre} — {p:.1%}")
    else:
        st.info("Unggah sebuah file audio untuk melihat prediksi genre.")


if __name__ == "__main__":
    main()
