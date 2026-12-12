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

# ID model di Hugging Face Hub (model repo, BUKAN Space). Boleh di-override lewat
# environment variable MODEL_ID saat testing lokal.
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

# Gambar lokal di folder assets/ (opsional, dipakai jika file tersedia)
LOCAL_IMAGES = {
    "DEFAULT": os.path.join("assets", "default.jpg"),
    "EDM": os.path.join("assets", "edm.jpg"),
    "Indie": os.path.join("assets", "indie.jpg"),
    "Jazz": os.path.join("assets", "jazz.jpg"),
    "Pop": os.path.join("assets", "pop.jpg"),
    "Rock": os.path.join("assets", "rock.jpg"),
}

# Gambar fallback bertema musik (dipakai selama belum ada file lokal di assets/)
FALLBACK_IMAGES = {
    "DEFAULT": "https://images.unsplash.com/photo-1511379938547-c1f69419868d?auto=format&fit=crop&w=1400&q=80",
    "EDM": "https://images.unsplash.com/photo-1571266028243-d220c6a23d2d?auto=format&fit=crop&w=1400&q=80",
    "Indie": "https://images.unsplash.com/photo-1510915310981-49b26646691a?auto=format&fit=crop&w=1400&q=80",
    "Jazz": "https://images.unsplash.com/photo-1511192336575-5a79af67a629?auto=format&fit=crop&w=1400&q=80",
    "Pop": "https://images.unsplash.com/photo-1493225457124-a3eb161ffa5f?auto=format&fit=crop&w=1400&q=80",
    "Rock": "https://images.unsplash.com/photo-1508700115892-45ecd05ae2ad?auto=format&fit=crop&w=1400&q=80",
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
        .hero-photo-box {
            position: relative;
            border-radius: 18px;
            overflow: hidden;
            padding: 2rem 1.8rem;
            margin-bottom: 1.3rem;
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.30);
        }
        .hero-photo-bg {
            position: absolute;
            inset: 0;
            background-size: cover;
            background-position: center;
            filter: brightness(0.45) saturate(1.25);
            transition: background-image 0.35s ease;
            z-index: 0;
        }
        .hero-photo-overlay {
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
            padding: 0.3rem 0.78rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            color: #FFFFFF;
            background: rgba(124, 58, 237, 0.58);
            border: 1px solid rgba(255, 255, 255, 0.28);
            backdrop-filter: blur(4px);
        }
        .result-color-box {
            border-radius: 16px;
            padding: 1.2rem 1.4rem;
            margin: 0.85rem 0 1.1rem 0;
            color: #FFFFFF;
            background: linear-gradient(135deg, #4F46E5 0%, #9333EA 55%, #DB2777 100%);
            box-shadow: 0 10px 24px rgba(79, 70, 229, 0.25);
        }
        .result-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            opacity: 0.92;
            margin-bottom: 0.2rem;
        }
        .result-genre {
            font-size: 1.7rem;
            font-weight: 750;
            margin: 0;
        }
        .result-conf {
            font-size: 0.96rem;
            color: #F8FAFC;
            margin-top: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def render_hero(active_key="DEFAULT", is_result=False):
    img_src = get_image_source(active_key)
    status_badge = (
        f'<span class="genre-pill">{GENRE_EMOJI.get(active_key, "🎵")} Genre Terdeteksi: {active_key}</span>'
        if is_result
        else '<span class="genre-pill">✨ Mode Awal · Siap Dianalisis</span>'
    )
    pills_html = status_badge + "".join(
        f'<span class="genre-pill">{GENRE_EMOJI.get(g, "🎶")} {g}</span>'
        for g in ["EDM", "Indie", "Jazz", "Pop", "Rock"]
    )
    st.markdown(
        f"""
        <div class="hero-photo-box">
            <div class="hero-photo-bg" style="background-image: url('{img_src}');"></div>
            <div class="hero-photo-overlay">
                <div class="hero-title">🎵 Music Genre Classifier</div>
                <p class="hero-sub">
                    Kelompok 6 (JOS JIS BOLO) · IS794 Deep Learning — klasifikasi 5 genre musik
                    menggunakan <strong>Audio Spectrogram Transformer (AST)</strong>.
                </p>
                <div class="genre-pill-row">{pills_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(audio_path, feature_extractor, model, genres, hero_slot):
    with st.spinner("Menganalisis audio..."):
        probs, y = predict(audio_path, feature_extractor, model, genres)

    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_genre, top_p = ranked[0]
    emoji = GENRE_EMOJI.get(top_genre, "🎵")
    desc = GENRE_DESC.get(top_genre, "")

    with hero_slot:
        render_hero(top_genre, is_result=True)

    st.markdown(
        f"""
        <div class="result-color-box">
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


def handle_audio(audio_file, feature_extractor, model, genres, hero_slot):
    suffix = os.path.splitext(getattr(audio_file, "name", "rekaman.wav"))[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_file.getbuffer())
        tmp_path = tmp.name
    try:
        render_result(tmp_path, feature_extractor, model, genres, hero_slot)
    finally:
        os.unlink(tmp_path)


def main():
    st.set_page_config(
        page_title="Music Genre Classifier - Kelompok 6",
        page_icon="🎵",
        layout="centered",
    )
    inject_styles()

    hero_slot = st.empty()
    with hero_slot:
        render_hero("DEFAULT", is_result=False)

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
            handle_audio(uploaded, feature_extractor, model, genres, hero_slot)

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
            handle_audio(recording, feature_extractor, model, genres, hero_slot)


if __name__ == "__main__":
    main()
