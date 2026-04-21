# ================================
# 1. IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import re
import nltk
import seaborn as sns
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

nltk.download("stopwords")

# ================================
# 2. LOAD DATASETS
# ================================
train_path = r"C:\Users\Dev\OneDrive\Desktop\Twitter\twitter_training.csv"
val_path   = r"C:\Users\Dev\OneDrive\Desktop\Twitter\twitter_validation.csv"

train_df = pd.read_csv(train_path, header=None)
val_df   = pd.read_csv(val_path, header=None)

columns = ["tweet_id", "entity", "sentiment", "tweet"]
train_df.columns = columns
val_df.columns   = columns

print("Training Shape:", train_df.shape)
print("Validation Shape:", val_df.shape)

# ================================
# 3. HANDLE MISSING VALUES
# ================================
train_df["tweet"] = train_df["tweet"].fillna("")
val_df["tweet"]   = val_df["tweet"].fillna("")

# ================================
# 4. BASIC EDA
# ================================
plt.figure(figsize=(6,4))
sns.countplot(data=train_df, x="sentiment")
plt.title("Sentiment Distribution")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
train_df["entity"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Most Discussed Entities")
plt.tight_layout()
plt.show()

# ================================
# 5. TEXT CLEANING (FIXED)
# ================================
stop_words = set(stopwords.words("english"))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|@\w+|#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in text.split() if w not in stop_words)

train_df["clean_tweet"] = train_df["tweet"].apply(clean_text)

# ================================
# 6. ENTITY vs SENTIMENT ANALYTICS
# ================================
entity_sentiment = (
    train_df
    .groupby(["entity", "sentiment"])
    .size()
    .unstack(fill_value=0)
)

entity_sentiment.head(10).plot(
    kind="bar",
    stacked=True,
    figsize=(10,5)
)
plt.title("Entity-wise Sentiment Distribution")
plt.tight_layout()
plt.show()

# ================================
# 7. TF-IDF VECTORIZATION
# ================================
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(train_df["clean_tweet"])

# ================================
# 8. CLUSTERING (K-MEANS)
# ================================
kmeans = KMeans(n_clusters=5, random_state=42)
train_df["cluster"] = kmeans.fit_predict(X)

# ================================
# 9. CLUSTER vs SENTIMENT VISUALIZATION
# ================================
plt.figure(figsize=(7,4))
sns.countplot(data=train_df, x="cluster", hue="sentiment")
plt.title("Cluster-wise Sentiment Distribution")
plt.tight_layout()
plt.show()

# ================================
# 10. PCA FOR 2D VISUALIZATION
# ================================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X.toarray())

train_df["pca_x"] = X_pca[:,0]
train_df["pca_y"] = X_pca[:,1]

sample_df = train_df.sample(3000, random_state=42)

plt.figure(figsize=(7,5))
sns.scatterplot(
    data=sample_df,
    x="pca_x",
    y="pca_y",
    hue="cluster",
    palette="tab10"
)
plt.title("Tweet Clusters (PCA Visualization)")
plt.tight_layout()
plt.show()

# ================================
# 11. TOP WORDS PER CLUSTER
# ================================
terms = vectorizer.get_feature_names_out()
order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]

for i in range(5):
    print(f"\nCluster {i} top words:")
    print(", ".join([terms[ind] for ind in order_centroids[i, :10]]))

# ================================
# 12. VALIDATION DATA CHECK
# ================================
plt.figure(figsize=(6,4))
sns.countplot(data=val_df, x="sentiment")
plt.title("Validation Sentiment Distribution")
plt.tight_layout()
plt.show()

print("\nPROJECT PIPELINE COMPLETED SUCCESSFULLY ✅")
