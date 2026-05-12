import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres into vectors
cv = CountVectorizer()
matrix = cv.fit_transform(movies["Genre"])

# Calculate similarity
similarity = cosine_similarity(matrix)

def recommend(movie_name):
    movie_name = movie_name.lower()

    matching_movies = movies[
        movies["Movie"].str.lower() == movie_name
    ]

    if matching_movies.empty:
        print("Movie not found!")
        return

    movie_index = matching_movies.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print("\nRecommended Movies:")

    for movie in movie_list:
        print(movies.iloc[movie[0]].Movie)

movie = input("Enter movie name: ")
recommend(movie)