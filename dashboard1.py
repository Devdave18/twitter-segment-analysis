# ================================
# IMPORT LIBRARIES
# ================================
import pandas as pd
import re
import nltk
import streamlit as st
import plotly.express as px

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

nltk.download("stopwords")
# ===== STORE PREDICTION HISTORY =====
if "history" not in st.session_state:
    st.session_state.history = []
# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="Twitter Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================
# SIMPLE, CLEAN SIDEBAR STYLE
# ================================
st.markdown("""
<style>
body, p, div, span {
    color: #f1f5f9 !important;
}
h1, h2, h3, h4, h5, h6 {
    color: #f8fafc !important;
}
section[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}
header[data-testid="stHeader"] {
    background: #020617 !important;
}
[data-testid="stToolbar"] {
    background: #020617 !important;
}
.block-container {
    padding-top: 1.5rem !important;
}
[data-testid="stAppViewContainer"] {
    background-color: #020617 !important;
}
.stApp { background-color: #020617; }
section[data-testid="stSidebar"] { background-color: #020617; }
.sidebar-title {
    font-size: 24px;
    font-weight: bold;
    color: #38bdf8;
    margin-bottom: 25px;
}
div[role="radiogroup"] label {
    padding: 10px 12px;
    margin: 6px 0;
    font-size: 16px;
    color: #e5e7eb;
    border-radius: 6px;
    transition: all 0.2s ease;
}
div[role="radiogroup"] label:hover {
    border: 1px solid #475569;
}
div[role="radiogroup"] input:checked + div {
    color: #ffffff;
    font-weight: 600;
}
[data-testid="stMetricValue"] { font-size: 28px; color: white; }
[data-testid="stMetricLabel"] { color: #9ca3af; }
[data-testid="stMetricValue"] { font-size: 28px; color: white; }
[data-testid="stMetricLabel"] { color: #9ca3af; }

/* ===== ADD THIS PART HERE ===== */
[data-testid="stToast"] {
    background-color: #ffffff !important;
    color: #000000 !important;
}

[data-testid="stToast"] * {
    color: #000000 !important;
}
            /* ===== MAKE BUTTON BLACK ===== */
.stButton > button {
    background-color: #000000 !important;   /* black */
    color: #ffffff !important;              /* white text */
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #111111 !important;   /* slight hover effect */
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# ================================
# SIDEBAR NAVIGATION
# ================================
import os

with st.sidebar:
    # Get correct path of current script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    logo_path = os.path.join(BASE_DIR, "C:/Users/Dev/OneDrive/Desktop/Twitter/1.jpeg")

    # Check if file exists (prevents crash)
    if os.path.exists(logo_path):
        st.image(logo_path, width=180)
    else:
        st.warning("Logo not found. Please check file path.")

    st.markdown(
        "<div class='sidebar-title'>Twitter Analytics</div>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "",
        ["🏠 Home", "📊 Analytics", "🔮 Predict Tweet", "✅ Validation", "ℹ️ About"],
        label_visibility="collapsed"
    )

# ================================
# LOAD DATA
# ================================
@st.cache_data
def load_training():
    df = pd.read_csv(
        r"C:\Users\Dev\OneDrive\Desktop\Twitter\twitter_training.csv",
        header=None
    )
    df.columns = ["tweet_id", "entity", "sentiment", "tweet"]
    df["tweet"] = df["tweet"].fillna("")
    return df

@st.cache_data
def load_validation():
    df = pd.read_csv(
        r"C:\Users\Dev\OneDrive\Desktop\Twitter\twitter_validation.csv",
        header=None
    )
    df.columns = ["tweet_id", "entity", "sentiment", "tweet"]
    df["tweet"] = df["tweet"].fillna("")
    return df

df = load_training()
val_df = load_validation()

# ================================
# TEXT CLEANING
# ================================
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|@\w+|#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in text.split() if w not in stop_words)

df["clean_tweet"] = df["tweet"].apply(clean_text)

# ================================
# MODEL
# ================================
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(df["clean_tweet"])

sentiment_model = LogisticRegression(max_iter=1000)
sentiment_model.fit(X, df["sentiment"])

def predict_sentiment(tweet_text):
    cleaned = clean_text(tweet_text)
    vec = vectorizer.transform([cleaned])
    return sentiment_model.predict(vec)[0]

# ================================
# HOME PAGE
# ================================
if page == "🏠 Home":
    st.title("Twitter Sentiment Analytics Dashboard")

    st.markdown("""
    ### 📌 Project Overview
    This project analyzes Twitter data to understand public sentiment and opinions
    related to different entities. NLP and machine learning techniques are used to
    convert unstructured tweets into meaningful insights and visualizations.
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tweets", f"{len(df):,}")
    c2.metric("Entities", df["entity"].nunique())
    c3.metric("Sentiments", df["sentiment"].nunique())
    c4.metric("Clusters", 5)

    # ✅ Dataset Section
    st.markdown("### 📂 Dataset Overview")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        This dataset consists of a large collection of tweets gathered from various entities such as brands, products, and organizations.  
        Each tweet is labeled with a sentiment category, including positive, negative, or neutral, to analyze public opinion effectively.  
        The data reflects real-world user interactions and opinions expressed on social media platforms.  
        It is preprocessed and suitable for Natural Language Processing tasks such as sentiment analysis and text classification.  
        The dataset helps in understanding trends, user behavior, and entity-wise perception over time.  
        Overall, it serves as a valuable resource for building and evaluating machine learning models.
        - 📌 Real Twitter data  
        - 🏷️ Sentiment labeled  
        - 🧠 Used for NLP models  
        - 📊 Helps analyze public opinion  
        """)

# ================================
# REST (UNCHANGED)
# ================================
elif page == "📊 Analytics":
    st.title("Analytics")

    st.subheader("Sentiment Distribution")
    st.plotly_chart(px.histogram(df, x="sentiment", color="sentiment"),
                    use_container_width=True)

    st.subheader("Top 10 Discussed Entities")
    top_entities = df["entity"].value_counts().head(10).reset_index()
    top_entities.columns = ["entity", "count"]
    st.plotly_chart(px.bar(top_entities, x="entity", y="count"),
                    use_container_width=True)

    st.subheader("Entity-wise Sentiment Analysis")
    entity_sent = df.groupby(["entity", "sentiment"]).size().reset_index(name="count")
    st.plotly_chart(
        px.bar(entity_sent, x="entity", y="count",
               color="sentiment", barmode="stack"),
        use_container_width=True
    )

    kmeans = KMeans(n_clusters=5, random_state=42)
    df["cluster"] = kmeans.fit_predict(X)

    st.subheader("Cluster-wise Sentiment Distribution")
    st.plotly_chart(px.histogram(df, x="cluster", color="sentiment"),
                    use_container_width=True)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.toarray())
    df["pca_x"], df["pca_y"] = X_pca[:, 0], X_pca[:, 1]

    st.subheader("PCA Cluster Visualization")
    st.plotly_chart(
        px.scatter(df.sample(3000, random_state=42),
                   x="pca_x", y="pca_y",
                   color="cluster",
                   hover_data=["entity", "sentiment"]),
        use_container_width=True
    )

elif page == "🔮 Predict Tweet":
    st.title("🔮 Predict Sentiment for New Tweet")

    new_tweet = st.text_area("Enter Tweet Text")

    if st.button("🔍 Predict Sentiment"):
        if new_tweet.strip() != "":
            result = predict_sentiment(new_tweet)

            # ✅ FIXED POSITION
            st.session_state.history.append({
                "Tweet": new_tweet,
                "Sentiment": result
            })

            if result.lower() == "positive":
                st.toast("😊 Positive Tweet Detected!", icon="✅")
                st.success("Predicted Sentiment: Positive")

            elif result.lower() == "negative":
                st.toast("😡 Negative Tweet Detected!", icon="❌")
                st.error("Predicted Sentiment: Negative")

            else:
                st.toast("😐 Neutral Tweet Detected", icon="ℹ️")
                st.info("Predicted Sentiment: Neutral")

    # ✅ ADD HISTORY DISPLAY HERE (INSIDE SAME PAGE)
    st.markdown("### 📝 Prediction History")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(history_df, use_container_width=True)

        if st.button("🗑 Clear History"):
            st.session_state.history = []
    else:
        st.info("No predictions yet")

elif page == "✅ Validation":
    st.title("Validation Dataset Analysis")
    st.plotly_chart(px.histogram(val_df, x="sentiment", color="sentiment"),
                    use_container_width=True)

else:
    st.title("About This Project")

    st.markdown("""
    This project performs sentiment analysis and data visualization on Twitter data
    using NLP and Machine Learning.
                
    This project focuses on analyzing Twitter data to understand public opinions and sentiments.  
    We collected a dataset of tweets and processed the text to make it clean and usable for analysis.  
    Using machine learning techniques, we built a model that can automatically predict whether a tweet is positive, negative, or neutral.  
    We also created an interactive dashboard to visualize the data, showing trends, entity-wise analysis, and sentiment distribution.  
    This project helps in understanding how people react to different topics and can be useful for businesses, research, and decision-making.  
    Overall, it combines data processing, machine learning, and visualization into one complete system.

    **Key Features**
    - Sentiment analytics  
    - Entity analysis  
    - Clustering & PCA  
    - Real-time prediction  
    """)