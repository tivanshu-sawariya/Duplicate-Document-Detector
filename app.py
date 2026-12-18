import streamlit as st
import joblib
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Document Similarity Detector",
    page_icon="📄",
    layout="wide"
)

@st.cache_resource
def load_files():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    documents = joblib.load("documents.pkl")
    return vectorizer, documents

st.title("📄 Smart Document Similarity Detector")
st.write("Compare two text documents using TF-IDF and cosine similarity.")
st.caption("This tool identifies text similarity; it does not prove plagiarism.")

try:
    vectorizer, df = load_files()
except FileNotFoundError:
    st.error("Model files not found. Run all cells in train.ipynb first.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Document 1")
    text1 = st.text_area(
        "Enter first document",
        placeholder="Paste the first document here...",
        height=220
    )

with col2:
    st.subheader("Document 2")
    text2 = st.text_area(
        "Enter second document",
        placeholder="Paste the second document here...",
        height=220
    )

threshold = st.slider(
    "Similarity threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.30,
    step=0.05
)

if st.button("Check similarity", type="primary"):
    if not text1.strip() or not text2.strip():
        st.warning("Please enter both documents.")
    else:
        vectors = vectorizer.transform([text1, text2])
        score = float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0])

        st.divider()
        st.subheader("Result")
        st.metric("Similarity", f"{score * 100:.2f}%")
        st.progress(score)

        if score >= threshold:
            st.success("These documents are potentially similar.")
        else:
            st.info("Similarity is below the selected threshold.")

        st.write(f"Cosine similarity score: {score:.3f}")
        st.write(f"Selected threshold: {threshold:.2f}")

with st.expander("View sample training documents"):
    st.dataframe(df, use_container_width=True, hide_index=True)

st.caption("Built with Python, Streamlit and scikit-learn.")
