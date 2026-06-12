"""Reusable EDA plots."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_rating_distribution(ratings, ax=None):
    ax = ax or plt.gca()
    sns.countplot(x="Rating", data=ratings, order=[1, 2, 3, 4, 5],
                  palette="Reds", ax=ax)
    ax.set_title("Rating Distribution")
    return ax


def plot_activity(ratings, by="User_ID", ax=None):
    """Histogram of ratings-per-user or ratings-per-movie (log y)."""
    ax = ax or plt.gca()
    counts = ratings.groupby(by).size()
    ax.hist(counts, bins=60, color="#221f1f", edgecolor="white")
    ax.set_yscale("log")
    ax.set_title(f"Ratings per {'User' if by == 'User_ID' else 'Movie'}")
    return ax
