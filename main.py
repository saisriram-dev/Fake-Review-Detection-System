import pandas as pd
import numpy as np
import nltk
import re
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity

# Setup
nltk.download('stopwords')
nltk.download('vader_lexicon')

sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))


# 1. Load GloVe
def load_glove(path):
    embeddings = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings[word] = vector
    return embeddings

print("Loading GloVe...")
glove = load_glove("glove.6B.100d.txt")
embedding_dim = 100
print("GloVe loaded.")


# 2. Preprocess
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return words


# 3. Convert text to vector
def text_to_vector(text):
    words = preprocess(text)
    vectors = [glove[w] for w in words if w in glove]

    if len(vectors) == 0:
        return np.zeros(embedding_dim)

    return np.mean(vectors, axis=0)


# 4. Sentence Split
def split_sentences(text):
    sentences = re.split(r'[.!?]', text)
    return [s.strip() for s in sentences if len(s.strip()) > 3]


# 5. Load Dataset
df = pd.read_csv("reviews.csv")

label_mapping = {
    "CG": 0,
    "OR": 1
}

df["label"] = df["label"].map(label_mapping)
df = df.dropna(subset=["label", "text_"])
df["label"] = df["label"].astype(int)

X_vectors = np.array([text_to_vector(text) for text in df["text_"]])
y = df["label"]

# 6. Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_vectors, y, test_size=0.2, random_state=42
)


# 7. Model
USE_RF = False

if USE_RF:
    model = RandomForestClassifier(n_estimators=200, random_state=42)
else:
    model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nClassification Report:")
print(classification_report(y_test, model.predict(X_test)))


# 8. GloVe-based Exaggeration Detection
exaggeration_seeds = ["amazing","incredible","perfect","best","worst","fantastic","awesome"]
seed_vectors = [glove[w] for w in exaggeration_seeds if w in glove]

def exaggeration_score(text):

    words = preprocess(text)
    score = 0

    for w in words:
        if w in glove:
            vec = glove[w]

            for seed in seed_vectors:
                sim = cosine_similarity([vec],[seed])[0][0]

                if sim > 0.7:
                    score += 1
                    break

    return min(score / max(len(words),1),1)


# 9. Specificity Score
def specificity_score(text):

    words = preprocess(text)

    if len(words) == 0:
        return 0

    unique_words = len(set(words))

    return unique_words / len(words)


# 10. Sentence Coherence
def coherence_score(text):

    sentences = split_sentences(text)

    if len(sentences) < 2:
        return 1

    sims = []

    for i in range(len(sentences)-1):

        v1 = text_to_vector(sentences[i])
        v2 = text_to_vector(sentences[i+1])

        sim = cosine_similarity([v1],[v2])[0][0]

        sims.append(sim)

    return np.mean(sims)


# 11. Contradiction Detection
def contradiction_score(text):

    sentences = split_sentences(text)

    if len(sentences) < 2:
        return 0

    contradiction_count = 0
    total_pairs = 0

    for i in range(len(sentences)):
        for j in range(i+1,len(sentences)):

            s1 = sentences[i]
            s2 = sentences[j]

            vec1 = text_to_vector(s1)
            vec2 = text_to_vector(s2)

            sim = cosine_similarity([vec1],[vec2])[0][0]

            sent1 = sia.polarity_scores(s1)["compound"]
            sent2 = sia.polarity_scores(s2)["compound"]

            if sim > 0.35 and abs(sent1 - sent2) > 0.45:
                contradiction_count += 1

            total_pairs += 1

    if total_pairs == 0:
        return 0

    return contradiction_count / total_pairs


# 12. Final Credibility Score
def credibility_score(review_text):

    vector = text_to_vector(review_text)

    fake_prob = model.predict_proba([vector])[0][1]

    spec = specificity_score(review_text)
    exaggeration = exaggeration_score(review_text)
    contradiction = contradiction_score(review_text)
    coherence = coherence_score(review_text)

    score = (
        0.425*(1-fake_prob) +
        0.175*spec +
        0.15*(1-exaggeration) +
        0.15*(1-contradiction) +
        0.10*coherence
    )

    return {
        "Fake Probability": round(fake_prob,3),
        "Specificity": round(spec,3),
        "Exaggeration": round(exaggeration,3),
        "Contradiction": round(contradiction,3),
        "Coherence": round(coherence,3),
        "Final Credibility Score": round(score*100,2)
    }


# 13. Example Test
sample_review = """
Battery life is great.
But sometimes it drains very fast.
I absolutely love the design.
"""

result = credibility_score(sample_review)

print("\nCredibility Analysis:")

for k,v in result.items():
    print(f"{k}: {v}")
