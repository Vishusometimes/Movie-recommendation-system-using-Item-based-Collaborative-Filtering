import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# -------------------- Load Data --------------------
@st.cache_data
def load_data():
    movies = pd.read_csv('movies.csv')
    ratings = pd.read_csv('ratings.csv')
    return movies, ratings

movies, ratings = load_data()

# -------------------- Preprocessing --------------------
# Merge movies and ratings
movie_data = pd.merge(ratings, movies, on='movieId')

# Create pivot table (user-movie matrix)
movie_matrix = movie_data.pivot_table(index='userId', columns='title', values='rating')

# Fill missing values with 0
movie_matrix.fillna(0, inplace=True)

# Compute cosine similarity between movies (item-item)
similarity = cosine_similarity(movie_matrix.T)
similarity_df = pd.DataFrame(similarity, index=movie_matrix.columns, columns=movie_matrix.columns)

# -------------------- Streamlit UI --------------------
st.title("🎬 Movie Recommendation System")
st.subheader("Item-Based Collaborative Filtering")

# Extract all unique genres
all_genres = set()
for g in movies['genres']:
    for genre in g.split('|'):
        all_genres.add(genre)
all_genres = sorted(list(all_genres))

# Step 1: Select Genre
selected_genre = st.selectbox("Select a Genre", all_genres)

# Filter 10 random movies from that genre
filtered_movies = movies[movies['genres'].str.contains(selected_genre, case=False, na=False)]
sample_movies = filtered_movies.sample(min(10, len(filtered_movies)))

# Step 2: Select Movie
selected_movie = st.selectbox("Choose a Movie", sample_movies['title'].values)

# Step 3: Recommend Similar Movies
if st.button("Recommend"):
    st.write(f"🎥 Movies similar to **{selected_movie}**:")
    if selected_movie in similarity_df.columns:
        similar_scores = similarity_df[selected_movie].sort_values(ascending=False)[1:11]
        recommended_movies = pd.DataFrame({
            'Movie': similar_scores.index,
            'Similarity Score': similar_scores.values
        })
        st.dataframe(recommended_movies)
    else:
        st.warning("Sorry, not enough data for this movie.")
