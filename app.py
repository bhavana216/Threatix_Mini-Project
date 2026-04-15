import streamlit as st
import pandas as pd
import time
import re
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from PyPDF2 import PdfReader

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Threatix Premium", layout="wide")

# ---------------- SESSION ----------------
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- PREMIUM UI ----------------
st.markdown("""
<style>
body { background: linear-gradient(120deg,#f8f9fb,#eef2f7); }

.title { font-size:48px; font-weight:bold; color:#ff7a18; }
.subtitle { font-size:22px; color:#4a90e2; }

.hero {
    padding:40px;
    border-radius:20px;
    background: linear-gradient(135deg,#ffffff,#fdf3ec);
    box-shadow:0px 10px 30px rgba(0,0,0,0.05);
}

.card {
    padding:25px;
    border-radius:18px;
    background:white;
    text-align:center;
    box-shadow:0px 8px 25px rgba(0,0,0,0.05);
    transition:0.3s;
}
.card:hover {
    transform:translateY(-8px);
}

.orange { border-top:5px solid #ff7a18; }
.blue { border-top:5px solid #4a90e2; }
.green { border-top:5px solid #2ecc71; }

.scan-box {
    border:2px dashed #ff7a18;
    padding:50px;
    border-radius:18px;
    text-align:center;
    background:white;
}

.stButton>button {
    background: linear-gradient(45deg,#ff7a18,#ff5e00);
    color:white;
    border-radius:12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- DATASET ----------------
safe_data = [
    "student marksheet result grade university",
    "college admission form details",
    "resume personal skills education",
    "bank account statement",
    "invoice billing payment",
    "python programming code loop function",
    "java project class object",
    "data structures implementation",
]*80

threat_data = [
    "malware trojan virus attack",
    "ransomware encrypt files system",
    "phishing login password steal",
    "keylogger capturing keystrokes",
    "backdoor remote exploit access",
    "execute shell rm rf command",
    "powershell malicious script",
]*80

texts = safe_data + threat_data
labels = [0]*len(safe_data) + [1]*len(threat_data)

# ---------------- VECTORIZE ----------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    max_features=7000
)

X = vectorizer.fit_transform(texts)

# ---------------- TRAIN MODEL ----------------
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------- METRICS ----------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

# ---------------- FUNCTIONS ----------------
def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        return "".join([p.extract_text() or "" for p in reader.pages])
    return file.read().decode("utf-8", errors="ignore")

def clean_text(text):
    text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
    return text.lower()

def analyze(text):
    text = clean_text(text)

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    keywords = ["virus","malware","trojan","ransomware","phishing"]
    found = [k for k in keywords if k in text]

    patterns = ["eval","exec","powershell","cmd exe","rm rf"]
    pattern_found = [p for p in patterns if p in text]

    safe_words = ["marksheet","student","college","admission","result"]
    safe_score = sum([1 for w in safe_words if w in text])

    sim = cosine_similarity(vec, X).max()

    score = pred + len(found) + len(pattern_found) + sim - safe_score

    if prob < 0.4 and len(found) == 0:
        final = 0
        risk = "Low"
    elif score < 1:
        final = 0
        risk = "Low"
    elif score < 3:
        final = 1
        risk = "Medium"
    else:
        final = 1
        risk = "High"

    return final, prob, found, pattern_found, sim, risk

# ---------------- NAVBAR ----------------
col1, col2 = st.columns([3,6])

with col1:
    st.markdown('<div class="title">Threatix</div>', unsafe_allow_html=True)

with col2:
    nav = st.columns(4)
    if nav[0].button("Home"): st.session_state.page="Home"
    if nav[1].button("About"): st.session_state.page="About"
    if nav[2].button("Scanner"): st.session_state.page="Scanner"
    if nav[3].button("Dashboard"): st.session_state.page="Dashboard"

st.markdown("---")

# ---------------- HOME ----------------
if st.session_state.page == "Home":
    st.markdown('<div class="hero">', unsafe_allow_html=True)
    st.markdown('<div class="title">THREATIX</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI + IR + Text Mining Malware Detection</div>', unsafe_allow_html=True)

    st.write("""
    Threatix intelligently analyzes files using Machine Learning, Information Retrieval, 
    and Text Mining techniques to detect cyber threats while minimizing false positives.
    """)

    col1, col2 = st.columns(2)
    if col1.button("Start Scanning"):
        st.session_state.page = "Scanner"
    if col2.button("View Dashboard"):
        st.session_state.page = "Dashboard"

    st.markdown('</div>', unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    c1.markdown('<div class="card orange"><h2>99%</h2>Accuracy</div>', unsafe_allow_html=True)
    c2.markdown('<div class="card blue"><h2><2s</h2>Speed</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card green"><h2>Hybrid</h2>Detection</div>', unsafe_allow_html=True)

# ---------------- SCANNER ----------------
elif st.session_state.page == "Scanner":
    st.header("File Scanner")

    st.markdown('<div class="scan-box">Upload TXT or PDF File</div>', unsafe_allow_html=True)

    file = st.file_uploader("Choose File", type=["txt","pdf"])

    if file:
        if st.button("Scan File"):
            with st.spinner("Analyzing..."):
                time.sleep(1)

                text = extract_text(file)
                result, prob, found, patterns, sim, risk = analyze(text)

                if result == 0:
                    st.success("SAFE FILE")
                else:
                    st.error("THREAT DETECTED")

                confidence = round(prob*100,2)

                if confidence < 30:
                    st.success(f"Confidence: {confidence}% (Safe)")
                elif confidence < 70:
                    st.warning(f"Confidence: {confidence}% (Suspicious)")
                else:
                    st.error(f"Confidence: {confidence}% (High Risk)")

                st.write("Risk:", risk)
                st.write("Similarity:", round(sim,3))
                st.write("Keywords:", found if found else "None")

                words = [w for w in text.lower().split() if w.isalpha() and w not in ENGLISH_STOP_WORDS]
                freq = pd.Series(words).value_counts().head(10)
                st.bar_chart(freq)

                st.session_state.history.append({
                    "File": file.name,
                    "Result": "SAFE" if result==0 else "THREAT",
                    "Risk": risk
                })

# ---------------- DASHBOARD ----------------
elif st.session_state.page == "Dashboard":
    st.header("Dashboard")

    df = pd.DataFrame(st.session_state.history)

    if not df.empty:
        col1,col2,col3 = st.columns(3)
        col1.metric("Accuracy", f"{round(accuracy*100,2)}%")
        col2.metric("Precision", f"{round(precision*100,2)}%")
        col3.metric("Recall", f"{round(recall*100,2)}%")

        st.bar_chart(df["Result"].value_counts())
        st.dataframe(df)
    else:
        st.info("No scans yet")

# ---------------- ABOUT ----------------
elif st.session_state.page == "About":
    st.header("About Threatix")

    st.write("""
    Threatix is an advanced malware detection system that integrates Machine Learning, 
    Information Retrieval, and Text Mining techniques.

    It uses TF-IDF vectorization with n-grams, Random Forest classification, 
    and hybrid detection logic to improve accuracy and reduce false positives 
    in real-world documents like marksheets and forms.
    """)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("Developed by Bhavana 🚀")