import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import warnings
import sys
if not sys.warnoptions:
    warnings.simplefilter("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
import numpy as np

# === DATA KLASIFIKASI ===
texts = [
    "Saya merasa sedih hari ini", "Aku sangat bahagia dengan kabar itu",
    "Aku cemas memikirkan ujian", "Hari ini sangat menyenangkan",
    "Aku kecewa dan marah", "Tenang saja, aku baik-baik saja"
]
labels = ["sedih", "bahagia", "cemas", "bahagia", "marah", "tenang"]

# TF-IDF + Naive Bayes
vectorizer = TfidfVectorizer()
X_text = vectorizer.fit_transform(texts)
clf = MultinomialNB()
clf.fit(X_text, labels)
preds = clf.predict(X_text)

# Evaluasi klasifikasi
acc = accuracy_score(labels, preds)
f1 = f1_score(labels, preds, average='weighted')

print("=== Evaluasi Klasifikasi (Naive Bayes) ===")
print(f"Accuracy : {acc:.2f}")
print(f"F1-Score : {f1:.2f}")

# === DATA KLASTERING (simulasi fitur wajah) ===
X_faces = np.array([
    [0.2, 0.4], [0.3, 0.5], [0.8, 0.6],
    [0.9, 0.7], [0.15, 0.35], [0.85, 0.65]
])

kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X_faces)
sil_score = silhouette_score(X_faces, clusters)

print("\n=== Evaluasi Klastering (KMeans) ===")
print(f"Silhouette Score : {sil_score:.2f}")
