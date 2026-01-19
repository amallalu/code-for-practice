import pandas as pd
from sklearn.cluster import KMeans
import numpy as np

# Load dataset
file_path = 'project_dataset.csv' # Update this with the actual path
data = pd.read_csv(file_path)

# Drop the 'User ID' column for the model (since it's not part of the feature set)
data_features = data.drop(columns=['User ID'])

# Fit the K-Means model
n_clusters = 3 # You can adjust the number of clusters
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
data['Cluster'] = kmeans.fit_predict(data_features)

# Function to recommend movies based on K-Means clusters
def recommend_movies(user_index, n_recommendations=3):
    # Get the cluster for the current user
    user_cluster = data.iloc[user_index]['Cluster']

    # Get all users in the same cluster
    users_in_cluster = data[data['Cluster'] == user_cluster].index

    # Find movies highly rated by users in the same cluster that the current user hasn't watched
    user_ratings = data_features.iloc[user_index]
    recommended_movies = []

    for user in users_in_cluster:
        if user == user_index:
            continue # Skip the current user

        similar_user_ratings = data_features.iloc[user]

        # Suggest movies the similar user rated > 3 that the current user rated <= 2 or hasn't watched
        for i in range(len(similar_user_ratings)):
            if similar_user_ratings[i] > 3 and user_ratings[i] <= 2:
                recommended_movies.append(f'Movie {i+1}')

        if len(recommended_movies) >= n_recommendations:
            break

    return list(set(recommended_movies)) # Return unique movie recommendations

# Example: Recommend movies for the first user (index 0)
recommended_movies = recommend_movies(user_index=0, n_recommendations=3)
print("Recommended movies:", recommended_movies)
