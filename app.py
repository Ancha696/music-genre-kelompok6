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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import streamlit as st
from transformers import ASTForAudioClassification, AutoFeatureExtractor

# ID model di Hugging Face Hub (model repo, BUKAN Space). Boleh di-override lewat
# environment variable MODEL_ID saat testing lokal.
MODEL_ID = os.environ.get("MODEL_ID", "Exkyou/music-genre-kelompok6")
SR = 16000
CLIP_SEC = 10.0
MAX_WINDOWS = 6
GENRE_EMOJI = {"EDM": "🎧", "Indie": "🎸", "Jazz": "🎷", "Pop": "🎤", "Rock": "🤘"}


@st.cache_resource(show_spinner="Memuat model AST (sekali saja)...")
def load_model():
    torch.set_num_threads(1)  # hemat memori di server gratis
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = ASTForAudioClassification.from_pretrained(MODEL_ID).eval()
    genres = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return feature_extractor, model, genres


def predict(audio_path, feature_extractor, model, genres):
    """Klasifikasi satu file audio. Lagu panjang dipotong beberapa jendela 10 detik,
    probabilitasnya dirata-ratakan. Mengembalikan (probabilitas, sinyal audio)."""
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
    return {g: float(p) for g, p in zip(genres, probs)}, y


def mel_figure(y):
    """Mel-spectrogram dari audio (maks. 30 detik pertama) untuk ditampilkan."""
    clip = y[:SR * 30]
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=clip, sr=SR, n_mels=128), ref=np.max)
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Mel-spectrogram (yang dibaca model)", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def render_result(audio_path, feature_extractor, model, genres):
    with st.spinner("Menganalisis audio..."):
        probs, y = predict(audio_path, feature_extractor, model, genres)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_genre, top_p = ranked[0]
    st.markdown(f"## {GENRE_EMOJI.get(top_genre, '')} Prediksi genre: **{top_genre}** ({top_p:.0%})")
    for genre, p in ranked:
        st.progress(float(p), text=f"{GENRE_EMOJI.get(genre, '')} {genre} — {p:.1%}")
    if top_p < 0.40 or (top_p - ranked[1][1]) < 0.10:
        st.warning("Model kurang yakin: nilainya tersebar. Mungkin lagunya di luar 5 genre yang dipelajari.")
    st.pyplot(mel_figure(y))


def handle_audio(audio_file, feature_extractor, model, genres):
    suffix = os.path.splitext(getattr(audio_file, "name", "rekaman.wav"))[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_file.getbuffer())
        tmp_path = tmp.name
    try:
        render_result(tmp_path, feature_extractor, model, genres)
    finally:
        os.unlink(tmp_path)


def main():
    st.set_page_config(page_title="Music Genre Classifier - Kelompok 6", page_icon="🎵")
    st.title("🎵 Music Genre Classifier")
    st.caption(
        "Kelompok 6 (JOS JIS BOLO) · IS794 Deep Learning — klasifikasi 5 genre "
        "(EDM, Indie, Jazz, Pop, Rock) dengan Audio Spectrogram Transformer."
    )

    feature_extractor, model, genres = load_model()

    tab_upload, tab_mic = st.tabs(["📁 Upload file", "🎤 Rekam langsung"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload file audio (WAV, MP3, OGG, FLAC, M4A)",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
        )
        if uploaded is not None:
            st.audio(uploaded)
            handle_audio(uploaded, feature_extractor, model, genres)

    with tab_mic:
        st.write(
            "Tekan tombol di bawah, mainkan musik ke mikrofon selama ±10 detik, "
            "lalu tekan lagi untuk berhenti. Model akan menebak genrenya — seperti Shazam."
        )
        recording = st.audio_input("Rekam dari mikrofon")
        if recording is not None:
            handle_audio(recording, feature_extractor, model, genres)


if __name__ == "__main__":
    main()
