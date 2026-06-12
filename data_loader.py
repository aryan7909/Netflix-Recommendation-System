"""Loading the Netflix Prize dataset into tidy DataFrames."""
import os
import numpy as np
import pandas as pd


def load_combined_file(path):
    """Parse a Netflix 'combined_data_*.txt' file.

    Lines ending in ':' are movie-id headers; following lines are
    'user,rating,date' for that movie.
    """
    user_ids, movie_ids, ratings, dates = [], [], [], []
    current_movie = None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.endswith(":"):
                current_movie = int(line[:-1])
            else:
                user, rating, date = line.split(",")
                user_ids.append(int(user))
                movie_ids.append(current_movie)
                ratings.append(int(rating))
                dates.append(date)
    return pd.DataFrame({
        "User_ID": user_ids, "Movie_ID": movie_ids,
        "Rating": ratings, "Date": dates,
    })


def load_movie_titles(path):
    """Load movie_titles.csv (MovieID, YearOfRelease, Title) in Latin-1."""
    return pd.read_csv(
        path, header=None, encoding="ISO-8859-1",
        names=["Movie_ID", "Release_Year", "Title"],
        usecols=[0, 1, 2], on_bad_lines="skip",
    )


def load_dataset(data_dir, combined_file="combined_data_1.txt",
                 titles_file="movie_titles.csv"):
    """Convenience loader returning (ratings, movies)."""
    ratings = load_combined_file(os.path.join(data_dir, combined_file))
    movies = load_movie_titles(os.path.join(data_dir, titles_file))
    return ratings, movies
