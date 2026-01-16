import pandas as pd

from data import (
    load_feedback,
    load_theme_anchors,
    load_sentiment_anchors
)
from embedding import get_embeddings
from analysis import assign_theme, assign_sentiment


def run_poc():
    # Load data
    feedbacks = load_feedback()
    theme_anchors = load_theme_anchors()
    sentiment_anchors = load_sentiment_anchors()

    # Create embeddings
    feedback_embs = get_embeddings(feedbacks)
    theme_embs = get_embeddings(list(theme_anchors.values()))
    sentiment_embs = get_embeddings(list(sentiment_anchors.values()))

    theme_names = list(theme_anchors.keys())
    sentiment_names = list(sentiment_anchors.keys())

    results = []

    for idx, fb in enumerate(feedbacks):
        theme, theme_score = assign_theme(
            feedback_embs[idx],
            theme_embs,
            theme_names
        )

        sentiment, sentiment_score = assign_sentiment(
            feedback_embs[idx],
            sentiment_embs,
            sentiment_names
        )

        results.append({
            "Feedback": fb,
            "Theme": theme,
            "Theme Score": round(theme_score, 3),
            "Sentiment": sentiment,
            "Sentiment Score": round(sentiment_score, 3)
        })

    df = pd.DataFrame(results)
    return df


if __name__ == "__main__":
    output = run_poc()
    print("\n=== CUSTOMER FEEDBACK INSIGHTS ===\n")
    print(output.to_string(index=False))
