import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# Importing the dataset
try:
    songs_df = pd.read_csv("dataset.csv")
except FileNotFoundError:
    print("File not found.")
    exit()

features = ["danceability", "energy", "loudness", "speechiness", 
            "acousticness", "instrumentalness", "liveness", "valence", "tempo"]

songs_features_df = songs_df.set_index("track_id")[features]

# Scaling the values
scaler = MinMaxScaler()

features_scaled = scaler.fit_transform(songs_features_df) #NumPy array

features_scaled_df = pd.DataFrame(features_scaled, index = songs_features_df.index, columns= songs_features_df.columns)

genres_df = songs_df.set_index("track_id")[["track_genre"]]
genres_dummies_df = pd.get_dummies(genres_df, columns=["track_genre"]) # One Hot Encoding

master_features_df = features_scaled_df.join(genres_dummies_df)

# Content Based Filtering
# cosine_sim_matrix = cosine_similarity(features_scaled_df.values)
# cosine_sim_df = pd.DataFrame(cosine_sim_matrix, index = features_scaled_df.index, columns= features_scaled_df.index)

songs_display_df = songs_df[["track_id", "track_name", "album_name", "artists", "popularity"]].set_index("track_id")

def recommendations(track_id, features_df, display_df, n=10):
    
    if track_id not in features_df.index:
        return f"Track ID {track_id} not found :/"
    
    # --- START FIX ---
    # Look up the song name
    target_song_name_lookup = display_df.loc[track_id, 'track_name']
    
    # Handle case where index is duplicated, forcing lookup to be a Series
    if isinstance(target_song_name_lookup, pd.Series):
        target_song_name = target_song_name_lookup.iloc[0] # Take the first name
    else:
        target_song_name = target_song_name_lookup # It was already a string
    # --- END FIX ---
        
    target_song_features = features_df.loc[[track_id]] 

    sim_scores_array = cosine_similarity(target_song_features, features_df.values)
    sim_scores = pd.Series(sim_scores_array[0], index = features_df.index)
    
    popularity = display_df.loc[sim_scores.index, "popularity"]
    scaled_popularity = popularity / 100.0

    alpha = 0.87
    
    combined_scores = (alpha * sim_scores) + ((1 - alpha) * scaled_popularity)

    all_sorted_songs = combined_scores.sort_values(ascending = False)

    unique_sorted_songs = all_sorted_songs.loc[~all_sorted_songs.index.duplicated(keep='first')] #Removes recc tracks with same tack_id

    sorted_details = display_df.loc[unique_sorted_songs.index]
    
    # This comparison will now work (Series != str)
    non_duplicate_songs = sorted_details[
        (sorted_details['track_name'] != target_song_name) &
        (sorted_details.index != track_id)
    ]

    final_recommendations = non_duplicate_songs.drop_duplicates(subset=['track_name', 'artists'], keep='first')

    top_songs_details = final_recommendations.head(n)[["track_name", "album_name", "artists"]]

    return top_songs_details

try:
    query = ((songs_display_df['track_name'].str.contains("Rockstar", case = False, na = False)) & 
             (songs_display_df['artists'].str.contains("Roddy", case = False, na = False)))
    test_song_id = songs_display_df[query].index[0]
    
    recs = recommendations(test_song_id, master_features_df, songs_display_df, n=5)
    
    print(recs.to_string(index = False)) #to_string removes the indexing
    
except IndexError:
    print("Song not found:/")


'''
Issues so far: 
1) Songs of different language completely fuck this up
'''