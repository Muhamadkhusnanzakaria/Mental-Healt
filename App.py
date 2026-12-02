import streamlit as st
import os
from dotenv import load_dotenv
import json
import google.generativeai as genai
import base64
from PIL import Image
from io import BytesIO
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import numpy as np
import mediapipe as mp
from sklearn.cluster import KMeans

# Load environment
load_dotenv()

# Konfigurasi halaman
st.set_page_config(page_title="Mental Support Chatbot", page_icon="🧠", layout="wide")

# Styling CSS
st.markdown("""
    <style>
    .main {
        background-color: #f4f6f8;
        padding: 20px;
        border-radius: 10px;
    }
    .footer {
        text-align: center;
        font-size: 14px;
        color: gray;
        margin-top: 50px;
    }
    .classification-box {
        background-color: #e8f4fd;
        border-left: 6px solid #007acc;
        padding: 15px;
        margin-top: 10px;
        border-radius: 10px;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("<h1 style='text-align: center; color: #4B8BBE;'>🤖 Chatbot Dukungan Mental</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #4B8BBE;'>Bicara saja apa yang sedang kamu rasakan, kami di sini untuk membantu.</p>", unsafe_allow_html=True)
st.markdown("---")

# Load model klasifikasi teks
df = pd.read_csv("hasil_terjemahan_cepat (1).csv")
label_map = {0: "sedih", 1: "senang", 2: "tenang", 3: "marah", 4: "takut", 5: "cemas"}
emoji_map = {
    "sedih": "😢", "senang": "😊", "tenang": "😌",
    "marah": "😠", "takut": "😨", "cemas": "😰"
}
texts = df["text_indonesia"].tolist()
labels = [label_map[x] for x in df["label"]]

vectorizer = TfidfVectorizer()
X_text = vectorizer.fit_transform(texts)
clf = MultinomialNB()
clf.fit(X_text, labels)

# Konfigurasi Gemini
api_key = os.getenv("GENAI_API_KEY")
if not api_key:
    api_key = st.secrets["GENAI_API_KEY"]
    if not api_key:
        st.error("Please set the GENAI_API_KEY environment variable.")
        st.stop()

genai.configure(api_key=api_key)

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config={"temperature": 0.9, "top_p": 1, "top_k": 32, "max_output_tokens": 8192},
    safety_settings=[
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    ],
)

with open("conversation_history.json", "r") as file:
    conversation_history = json.load(file)

convo = model.start_chat(history=conversation_history)

# Form input teks
with st.form(key="chat_form", clear_on_submit=False):
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("Ketik pesan Anda:", placeholder="Hallo! Apakah kamu sedang ada masalah?", label_visibility="collapsed")
    with col2:
        submit_button = st.form_submit_button(label="📨 Kirim")

    if submit_button and user_input.strip():
        with st.spinner("Menunggu respons..."):
            X_user = vectorizer.transform([user_input])
            predicted_emotion = clf.predict(X_user)[0]
            emoji = emoji_map.get(predicted_emotion, "🧠")

            prompt = (
                f"Pengguna sedang menghadapi masalah berikut:\n\"{user_input}\"\n\n"
                f"Dari analisis awal, pengguna tampak merasa {predicted_emotion}.\n"
                f"Tolong berikan tanggapan empatik dan saran yang relevan dalam Bahasa Indonesia."
            )
            convo.send_message(prompt)
            st.markdown(f"{convo.last.text}")
            st.markdown(f"""
                <div class='classification-box'>
                    <h4> 🧠 Prediksi Perasaan Kamu:</h4>
                    <p><strong>{emoji} {predicted_emotion.upper()}</strong></p>
                </div>
            """, unsafe_allow_html=True)

# === Kamera & Analisis Gambar + Klastering Wajah ===
st.markdown("---")
st.subheader("📸 Analisis Ekspresi Wajah + Klastering")

img_file_buffer = st.camera_input("Ambil gambar untuk analisis suasana hati kamu")

if img_file_buffer is not None:
    img_pil = Image.open(img_file_buffer).convert("RGB")
    img_np = np.array(img_pil)

    # Analisis naratif wajah (Gemini)
    generation_config = {
    "temperature": 0.9,
    "top_p": 1,
    "top_k": 32,
    "max_output_tokens": 8192,
}

    safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

    model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
    safety_settings=safety_settings,
)

# lalu saat bikin vision_model gunakan variabel yang sama:
    vision_model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
    safety_settings=safety_settings,
)

    vision_model.start_chat(history=conversation_history)

    img_io = BytesIO()
    img_pil.save(img_io, format="JPEG")
    img_bytes = img_io.getvalue()
    encoded_img = base64.b64encode(img_bytes).decode("utf-8")
    image_parts = [{"mime_type": "image/jpeg", "data": encoded_img}]

    prompt_parts = [
        """Lihat gambar wajah yang saya berikan, lalu tuliskan satu paragraf dalam Bahasa Indonesia yang menggambarkan kondisi emosional orang dalam gambar ini. Gunakan gaya bahasa sederhana dan hangat. Setelah itu, beri 1–2 kalimat motivasi ringan.""",
        image_parts[0],
    ]
    response = vision_model.generate_content(prompt_parts)

    st.image(img_pil, caption="📷 Gambar yang diambil", use_column_width=True)
    st.markdown("### 🧠 Hasil Analisis Gambar")
    st.markdown(response.text)

    # === Klastering wajah dengan MediaPipe + Model KMeans ===
    st.markdown("### 🔍 Klaster Ekspresi Wajah (Model KMeans Terlatih)")

    # Load model KMeans hasil pelatihan
    import joblib
    try:
        kmeans = joblib.load("kmeans_model.pkl")
    except FileNotFoundError:
        st.error("Model klastering (kmeans_model.pkl) tidak ditemukan. Jalankan evaluasi.py terlebih dahulu.")
        st.stop()

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)
    results = face_mesh.process(img_np)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Ambil semua koordinat landmark wajah (x, y, z) dan ubah ke bentuk 1D
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark]).flatten().reshape(1, -1)

            # Prediksi klaster dari model yang sudah dilatih
            cluster = kmeans.predict(landmarks)

            st.success(f"🎯 Ekspresi wajahmu terklaster dalam **Cluster #{cluster[0]}** berdasarkan model ekspresi wajah.")
    else:
        st.warning("⚠️ Wajah tidak terdeteksi. Coba ambil ulang gambar yang lebih jelas.")

# Footer
st.markdown("<div class='footer'>Jika Anda membutuhkan bantuan lebih lanjut, jangan ragu untuk menghubungi profesional kesehatan mental. 💬</div>", unsafe_allow_html=True)
