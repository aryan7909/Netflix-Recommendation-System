"""Top-N recommendation, explanations, and cold-start fallback (Surprise-free)."""
import numpy as np
import pandas as pd


def generate_top_n(user_id, pred_matrix, user_index, inv_movie_index,
                   movie_index, user_seen, title_lookup=None, n=10):
    """Top-n unseen movies for a known user, ranked by predicted rating."""
    if user_id not in user_index:
        return None  # caller should use cold_start for unknown users
    scores = pred_matrix[user_index[user_id]].copy()
    for mid in user_seen.get(user_id, set()):
        if mid in movie_index:
            scores[movie_index[mid]] = -np.inf
    top_idx = np.argsort(-scores)[:n]
    rows = []
    for j in top_idx:
        mid = inv_movie_index[j]
        rows.append({
            "Movie_ID": mid,
            "Predicted_Rating": round(float(scores[j]), 3),
            "Title": (title_lookup.get(mid, f"Movie {mid}") if title_lookup else mid),
        })
    return pd.DataFrame(rows)


def explain(user_id, movie_id, item_sim, movie_index, user_seen,
            title_lookup=None, top_reasons=3):
    """Explain a recommendation using item-item similarity to the user's liked movies."""
    if movie_id not in movie_index:
        return "No explanation available (movie unseen in training)."
    j = movie_index[movie_id]
    sims = []
    for liked in user_seen.get(user_id, set()):
        if liked in movie_index:
            s = item_sim[j, movie_index[liked]]
            if s > 0:
                sims.append((liked, s))
    if not sims:
        return "Recommended based on overall rating patterns."
    sims.sort(key=lambda x: x[1], reverse=True)
    names = [(title_lookup.get(m, f"Movie {m}") if title_lookup else f"Movie {m}")
             for m, _ in sims[:top_reasons]]
    joined = ", ".join(names[:-1]) + (f" and {names[-1]}" if len(names) > 1 else names[0])
    return f"Recommended because you rated {joined} highly."


def cold_start(movie_stats, title_lookup=None, n=10):
    """Popularity x quality fallback for new users.

    `movie_stats` must have a 'weighted_score' column indexed by movie id.
    """
    top = movie_stats.sort_values("weighted_score", ascending=False).head(n)
    return [
        {"Movie_ID": mid,
         "Title": (title_lookup.get(mid, f"Movie {mid}") if title_lookup else mid),
         "score": round(row["weighted_score"], 3)}
        for mid, row in top.iterrows()
    ]
