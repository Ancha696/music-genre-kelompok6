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
    "Rock": "Ritmenya kuat, gitar elektrik & drum dinamis",
}


def inject_styles():
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 960px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero-card {
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
            background: rgba(148, 163, 184, 0.06);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-sub {
            margin: 0 0 0.9rem 0;
            opacity: 0.85;
            font-size: 0.98rem;
        }
        .genre-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .genre-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: rgba(148, 163, 184, 0.10);
        }
        .result-banner {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 14px;
            padding: 1.1rem 1.3rem;
            margin: 0.8rem 0 1rem 0;
            background: rgba(148, 163, 184, 0.08);
        }
        .result-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.75;
            margin-bottom: 0.2rem;
        }
        .result-genre {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
        }
        .result-conf {
            font-size: 0.95rem;
            opacity: 0.85;
            margin-top: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model AST (sekali saja)...")
def load_model():
    torch.set_num_threads(1)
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
        librosa.feature.melspectrogram(y=clip, sr=SR, n_mels=128), ref=np.max
    )
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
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
    emoji = GENRE_EMOJI.get(top_genre, "🎵")
    desc = GENRE_DESC.get(top_genre, "")

    st.markdown(
        f"""
        <div class="result-banner">
            <div class="result-label">Hasil Klasifikasi Utama</div>
            <div class="result-genre">{emoji} {top_genre}</div>
            <div class="result-conf">Tingkat keyakinan: <strong>{top_p:.1%}</strong>{f" · {desc}" if desc else ""}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if top_p < 0.40 or (top_p - ranked[1][1]) < 0.10:
        st.warning(
            "Model kurang yakin: nilainya tersebar. Mungkin lagunya di luar 5 genre yang dipelajari."
        )

    col_probs, col_mel = st.columns([1.05, 1.15], gap="large")

    with col_probs:
        st.markdown("#### Skor Probabilitas per Genre")
        for genre, p in ranked:
            g_emoji = GENRE_EMOJI.get(genre, "")
            st.progress(float(p), text=f"{g_emoji} {genre} — {p:.1%}")

    with col_mel:
        st.markdown("#### Representasi Spektrogram")
        st.pyplot(mel_figure(y), use_container_width=True)


def handle_audio(audio_file, feature_extractor, model, genres):
    suffix = os.path.splitext(getattr(audio_file, "name", "rekaman.wav"))[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_file.getbuffer())
        tmp_path = tmp.name
    try:
        render_result(tmp_path, feature_extractor, model, genres)
    finally:
        os.unlink(tmp_path)


def render_hero():
    pills_html = "".join(
        f'<span class="genre-pill">{GENRE_EMOJI.get(g, "🎶")} {g}</span>'
        for g in ["EDM", "Indie", "Jazz", "Pop", "Rock"]
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🎵 Music Genre Classifier</div>
            <p class="hero-sub">
                Kelompok 6 (JOS JIS BOLO) · IS794 Deep Learning — klasifikasi 5 genre musik
                menggunakan <strong>Audio Spectrogram Transformer (AST)</strong>.
            </p>
            <div class="genre-pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Music Genre Classifier - Kelompok 6",
        page_icon="🎵",
        layout="centered",
    )
    inject_styles()
    render_hero()

    feature_extractor, model, genres = load_model()

    tab_upload, tab_mic = st.tabs(["📁 Upload file", "🎤 Rekam langsung"])

    with tab_upload:
        with st.container(border=True):
            st.markdown("**Unggah berkas audio**")
            uploaded = st.file_uploader(
                "Pilih file audio (WAV, MP3, OGG, FLAC, M4A)",
                type=["wav", "mp3", "ogg", "flac", "m4a"],
            )
        if uploaded is not None:
            st.audio(uploaded)
            handle_audio(uploaded, feature_extractor, model, genres)

    with tab_mic:
        with st.container(border=True):
            st.markdown("**Rekam dari mikrofon**")
            st.caption(
                "Tekan tombol di bawah, mainkan musik ke mikrofon selama ±10 detik, "
                "lalu tekan lagi untuk berhenti. Model akan menebak genrenya — seperti Shazam."
            )
            recording = st.audio_input("Rekam dari mikrofon")
        if recording is not None:
            st.audio(recording)
            handle_audio(recording, feature_extractor, model, genres)


if __name__ == "__main__":
    main()
