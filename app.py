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

        /* Pastikan blok pembungkus besar tidak terkena warna kotak input */
        div[data-testid="stVerticalBlock"]:has([data-testid="stTabs"]),
        div[data-testid="stVerticalBlock"]:has(.hero-static-box) {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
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

        /* Kotak terluar Upload (ungu-indigo + sudut asimetris) */
        div[data-testid="stVerticalBlock"]:has(> div [data-testid="stFileUploader"]) {
            background: linear-gradient(135deg, #3b0764 0%, #1e1b4b 60%, #0f172a 100%) !important;
            border: 2px solid #c084fc !important;
            border-radius: 24px 6px 24px 6px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 14px 30px rgba(88, 28, 135, 0.45) !important;
        }

        /* Kotak terluar Rekam Langsung (teal-emerald + sudut asimetris) */
        div[data-testid="stVerticalBlock"]:has(> div [data-testid="stAudioInput"]) {
            background: linear-gradient(135deg, #064e3b 0%, #115e59 55%, #0f172a 100%) !important;
            border: 2px solid #2dd4bf !important;
            border-radius: 6px 24px 6px 24px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 14px 30px rgba(13, 148, 136, 0.38) !important;
        }

        .input-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .input-card-title {
            font-size: 1.12rem;
            font-weight: 750;
            margin: 0;
            color: #FFFFFF;
        }
        .input-helper-text {
            font-size: 0.93rem;
            color: #F8FAFC;
            margin: 0.15rem 0 0.7rem 0;
            line-height: 1.45;
        }
        .input-tag-upload {
            font-size: 0.75rem;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            background: rgba(216, 180, 254, 0.22);
            border: 1px solid #e9d5ff;
            color: #FAF5FF;
            font-weight: 700;
            white-space: nowrap;
        }
        .input-tag-mic {
            font-size: 0.75rem;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            background: rgba(45, 212, 191, 0.22);
            border: 1px solid #99f6e4;
            color: #F0FDFA;
            font-weight: 700;
            white-space: nowrap;
        }
        div[data-testid="stFileUploader"] section {
            border-radius: 14px !important;
            border: 1.5px dashed #e9d5ff !important;
            background: rgba(15, 23, 42, 0.55) !important;
            padding: 1rem 1.2rem !important;
        }

        /* Box Hasil Prediksi: lebih besar & proporsional dengan gambar */
        .result-photo-only-box {
            position: relative;
            border-radius: 18px;
            overflow: hidden;
            margin: 1rem 0 1.2rem 0;
            min-height: 300px;
            aspect-ratio: 16 / 8;
            display: flex;
            align-items: flex-end;
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
        }
        .result-photo-only-bg {
            position: absolute;
            inset: 0;
            background-size: cover;
            background-position: center 25%;
            z-index: 0;
        }
        .result-photo-scrim {
            position: absolute;
            inset: 0;
            background: linear-gradient(
                180deg,
                rgba(0, 0, 0, 0.04) 0%,
                rgba(0, 0, 0, 0.28) 55%,
                rgba(0, 0, 0, 0.84) 100%
            );
            z-index: 1;
        }
        .result-photo-content {
            position: relative;
            z-index: 2;
            padding: 1.5rem 1.75rem;
            color: #FFFFFF;
            width: 100%;
        }
        .result-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
            color: #E4E4E7;
            margin-bottom: 0.2rem;
        }
        .result-genre {
            font-size: 1.8rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.15;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.65);
        }
        .result-conf {
            font-size: 0.95rem;
            color: #F4F4F5;
            margin-top: 0.3rem;
            text-shadow: 0 1px 8px rgba(0, 0, 0, 0.7);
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


def render_static_hero():
    img_src = get_image_source("DEFAULT")
    pills_html = "".join(
        f'<span class="genre-pill">{GENRE_EMOJI.get(g, "🎶")} {g}</span>'
        for g in ["EDM", "Indie", "Jazz", "Pop", "Rock"]
    )
    st.markdown(
        f"""
        <div class="hero-static-box">
            <div class="hero-static-bg" style="background-image: url('{img_src}');"></div>
            <div class="hero-static-overlay">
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


def render_result(audio_path, feature_extractor, model, genres):
    with st.spinner("Menganalisis audio..."):
        probs, y = predict(audio_path, feature_extractor, model, genres)

    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_genre, top_p = ranked[0]
    emoji = GENRE_EMOJI.get(top_genre, "🎵")
    desc = GENRE_DESC.get(top_genre, "")
    genre_img = get_image_source(top_genre)

    st.markdown(
        f"""
        <div class="result-photo-only-box">
            <div class="result-photo-only-bg" style="background-image: url('{genre_img}');"></div>
            <div class="result-photo-scrim"></div>
            <div class="result-photo-content">
                <div class="result-label">Hasil Klasifikasi Utama</div>
                <div class="result-genre">{emoji} {top_genre}</div>
                <div class="result-conf">Tingkat keyakinan: <strong>{top_p:.1%}</strong>{f" · {desc}" if desc else ""}</div>
            </div>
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


def main():
    st.set_page_config(
        page_title="Music Genre Classifier - Kelompok 6",
        page_icon="🎵",
        layout="centered",
    )
    inject_styles()
    render_static_hero()

    feature_extractor, model, genres = load_model()

    tab_upload, tab_mic = st.tabs(["📁 Upload file", "🎤 Rekam langsung"])

    with tab_upload:
        with st.container():
            st.markdown(
                """
                <div class="input-card-header">
                    <span class="input-card-title">📁 Unggah Berkas Audio</span>
                    <span class="input-tag-upload">WAV · MP3 · OGG · FLAC · M4A</span>
                </div>
                <div class="input-helper-text">Pilih file audio untuk dianalisis</div>
                """,
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "Pilih file audio untuk dianalisis",
                type=["wav", "mp3", "ogg", "flac", "m4a"],
                label_visibility="collapsed",
            )
        if uploaded is not None:
            st.audio(uploaded)
            handle_audio(uploaded, feature_extractor, model, genres)

    with tab_mic:
        with st.container():
            st.markdown(
                """
                <div class="input-card-header">
                    <span class="input-card-title">🎤 Rekam Audio Langsung</span>
                    <span class="input-tag-mic">±10 Detik</span>
                </div>
                <div class="input-helper-text">
                    Tekan tombol di bawah, mainkan musik ke mikrofon selama ±10 detik,
                    lalu tekan lagi untuk berhenti. Model akan menebak genrenya — seperti Shazam.
                </div>
                """,
                unsafe_allow_html=True,
            )
            recording = st.audio_input(
                "Rekam dari mikrofon",
                label_visibility="collapsed",
            )
        if recording is not None:
            st.audio(recording)
            handle_audio(recording, feature_extractor, model, genres)


if __name__ == "__main__":
    main()
