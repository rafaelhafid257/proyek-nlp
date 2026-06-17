import streamlit as st
import joblib
import re
import numpy as np

st.set_page_config(page_title="ABSA Restoran", page_icon="🍽️", layout="centered")

# Load model and binarizer
@st.cache_resource
def load_model():
    pipeline = joblib.load('absa_model.pkl')
    mlb = joblib.load('mlb.pkl')
    return pipeline, mlb

pipeline, mlb = load_model()

st.title("🍽️ Aspect-Based Sentiment Analysis (ABSA)")
st.subheader("Analisis Sentimen Review Restoran (Bahasa Indonesia)")
st.write("Aplikasi ini mendeteksi aspek apa saja yang dibicarakan dalam ulasan restoran dan sentimennya (Positif/Negatif).")
st.write("**Aspek yang didukung:** Makanan, Pelayanan, Suasana, Harga")

review_input = st.text_area("Masukkan ulasan pelanggan di sini:", height=100, 
                            placeholder="Contoh: Makanannya enak banget tapi pelayannya judes, harganya juga kemahalan.")

def split_clauses(text):
    """Pecah kalimat menjadi klausa berdasarkan konjungsi dan tanda baca."""
    delimiters = r'\btapi\b|\bnamun\b|\bwalaupun\b|\bmeskipun\b|\bsedangkan\b|\bsementara\b|[,;.]'
    clauses = re.split(delimiters, text, flags=re.IGNORECASE)
    clauses = [c.strip() for c in clauses if c.strip() and len(c.strip()) > 2]
    return clauses if clauses else [text]

def predict_top_label(clause):
    """Prediksi satu label terbaik untuk satu klausa menggunakan decision_function."""
    # Dapatkan skor kepercayaan dari model
    scores = pipeline.decision_function([clause])[0]
    classes = mlb.classes_
    
    # Ambil label dengan skor tertinggi
    top_idx = np.argmax(scores)
    top_score = scores[top_idx]
    top_label = classes[top_idx]
    
    # Hanya kembalikan jika skor cukup tinggi (> 0)
    if top_score > 0:
        return top_label, top_score
    return None, 0

if st.button("Analisis Ulasan", type="primary"):
    if review_input.strip() == "":
        st.warning("Silakan masukkan teks ulasan terlebih dahulu!")
    else:
        with st.spinner("Menganalisis..."):
            clauses = split_clauses(review_input)
            
            all_aspects = {}
            clause_details = []
            
            for clause in clauses:
                label, score = predict_top_label(clause)
                clause_details.append((clause, label, score))
                
                if label and "_" in label:
                    aspect, sentiment = label.split("_")
                    all_aspects[aspect] = sentiment
            
            st.markdown("### Hasil Analisis:")
            
            if len(all_aspects) == 0:
                st.info("Tidak ada aspek spesifik yang terdeteksi secara dominan.")
            else:
                cols = st.columns(len(all_aspects))
                for idx, (aspect, sentiment) in enumerate(all_aspects.items()):
                    with cols[idx]:
                        if sentiment.lower() == "positif":
                            st.success(f"**{aspect}**\n\n🟢 Positif")
                        elif sentiment.lower() == "negatif":
                            st.error(f"**{aspect}**\n\n🔴 Negatif")
                        else:
                            st.warning(f"**{aspect}**\n\n⚪ {sentiment}")
            
            with st.expander("📋 Detail Analisis per Klausa"):
                for i, (clause, label, score) in enumerate(clause_details):
                    label_str = label if label else "—"
                    st.write(f"**Klausa {i+1}:** \"{clause}\" → `{label_str}` (skor: {score:.2f})")
                            
st.markdown("---")
st.markdown("*Aplikasi prototype untuk tugas NLP. Dibangun menggunakan scikit-learn (LinearSVC) dan Streamlit.*")
