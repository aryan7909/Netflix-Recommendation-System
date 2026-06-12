"""Rating + ranking metrics. RMSE/MAE via scikit-learn; MAP/precision/recall/NDCG
implemented from scratch. Predictions are (uid, iid, true, est) tuples."""
import numpy as np
from collections import defaultdict
from sklearn.metrics import mean_squared_error, mean_absolute_error

THRESHOLD = 3.5


def compute_rmse_mae(predictions):
    y_true = [p[2] for p in predictions]
    y_pred = [p[3] for p in predictions]
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return rmse, mae


def build_user_ranked_lists(predictions):
    by_user = defaultdict(list)
    for uid, iid, true_r, est in predictions:
        by_user[uid].append((est, true_r))
    for uid in by_user:
        by_user[uid].sort(key=lambda x: x[0], reverse=True)
    return by_user


def precision_at_k(ranked, k=10, threshold=THRESHOLD):
    top_k = ranked[:k]
    if not top_k:
        return 0.0
    return sum(1 for (_, r) in top_k if r >= threshold) / len(top_k)


def recall_at_k(ranked, k=10, threshold=THRESHOLD):
    total = sum(1 for (_, r) in ranked if r >= threshold)
    if total == 0:
        return np.nan
    return sum(1 for (_, r) in ranked[:k] if r >= threshold) / total


def average_precision(ranked, k=10, threshold=THRESHOLD):
    top_k = ranked[:k]
    hits, score = 0, 0.0
    for i, (_, r) in enumerate(top_k, start=1):
        if r >= threshold:
            hits += 1
            score += hits / i
    n_rel = sum(1 for (_, r) in top_k if r >= threshold)
    return score / n_rel if n_rel else 0.0


def mean_average_precision(predictions, k=10, threshold=THRESHOLD):
    by_user = build_user_ranked_lists(predictions)
    aps = [average_precision(r, k, threshold) for r in by_user.values()
           if any(tr >= threshold for (_, tr) in r[:k])]
    return float(np.mean(aps)) if aps else 0.0


def ndcg_at_k(ranked, k=10, threshold=THRESHOLD):
    top_k = ranked[:k]
    dcg = sum((1 if r >= threshold else 0) / np.log2(i + 1)
              for i, (_, r) in enumerate(top_k, start=1))
    n_rel = min(k, sum(1 for (_, r) in ranked if r >= threshold))
    idcg = sum(1 / np.log2(i + 1) for i in range(1, n_rel + 1))
    return dcg / idcg if idcg > 0 else 0.0
