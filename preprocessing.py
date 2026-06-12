"""Cleaning and filtering the ratings data."""
import pandas as pd


def clean_ratings(ratings):
    """Drop duplicate user-movie pairs, parse dates, downcast types."""
    ratings = ratings.drop_duplicates(subset=["User_ID", "Movie_ID"])
    ratings = ratings.copy()
    ratings["Date"] = pd.to_datetime(ratings["Date"], errors="coerce")
    ratings["User_ID"] = ratings["User_ID"].astype("int32")
    ratings["Movie_ID"] = ratings["Movie_ID"].astype("int32")
    ratings["Rating"] = ratings["Rating"].astype("int8")
    return ratings.reset_index(drop=True)


def filter_sparse(df, min_user=20, min_movie=20):
    """Keep users and movies with at least the given number of ratings."""
    user_counts = df["User_ID"].value_counts()
    movie_counts = df["Movie_ID"].value_counts()
    keep_users = user_counts[user_counts >= min_user].index
    keep_movies = movie_counts[movie_counts >= min_movie].index
    return df[df["User_ID"].isin(keep_users) &
              df["Movie_ID"].isin(keep_movies)].copy()


def sparsity(df):
    """Return the sparsity (fraction of empty cells) of the user-movie matrix."""
    n_u = df["User_ID"].nunique()
    n_m = df["Movie_ID"].nunique()
    return 1 - len(df) / (n_u * n_m)
