import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack


DATA_PATH = r"C:\Users\Dell\OneDrive\Documents\ml11\music_project\models\dataset1\songs_dataset.csv"
MODEL_DIR = "."

os.makedirs(MODEL_DIR, exist_ok=True)


songs = pd.read_csv(DATA_PATH)


feature_cols = ["tempo", "energy", "danceability", "acousticness"]
X = songs[feature_cols]
y = songs["mood"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
print("Mood Prediction Accuracy:", accuracy_score(y_test, y_pred))

with open(os.path.join(MODEL_DIR, "supervised_music_mood_model.pkl"), "wb") as f:
    pickle.dump(rf_model, f)


songs["combined_features"] = songs["artist"] + " " + songs["genre"] + " " + songs["mood"]

vectorizer = TfidfVectorizer(stop_words="english")
text_features = vectorizer.fit_transform(songs["combined_features"])

numeric_features = songs[["tempo", "energy", "danceability", "acousticness"]].values
combined_features = hstack([text_features, numeric_features])

similarity_matrix = cosine_similarity(combined_features, combined_features)

with open(os.path.join(MODEL_DIR, "music_vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

with open(os.path.join(MODEL_DIR, "music_similarity.pkl"), "wb") as f:
    pickle.dump(similarity_matrix, f)

with open(os.path.join(MODEL_DIR, "music_songs.pkl"), "wb") as f:
    pickle.dump(songs, f)

print("✅ All models trained and saved successfully!")
