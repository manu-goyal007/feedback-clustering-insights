import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def assign_theme(feedback_emb, theme_embs, theme_names):
    similarities = cosine_similarity(
        feedback_emb.reshape(1, -1),
        theme_embs
    )[0]

    best_idx = np.argmax(similarities)
    return theme_names[best_idx], similarities[best_idx]


def assign_sentiment(feedback_emb, sentiment_embs, sentiment_names):
    similarities = cosine_similarity(
        feedback_emb.reshape(1, -1),
        sentiment_embs
    )[0]

    best_idx = np.argmax(similarities)
    return sentiment_names[best_idx], similarities[best_idx]
