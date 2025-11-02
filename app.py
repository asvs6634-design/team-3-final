import pickle
import numpy as np
from flask import Flask, request, jsonify
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack

# ---------------------------
# Load Models and Data
# ---------------------------
MODEL_DIR = "."

with open(f"{MODEL_DIR}/supervised_music_mood_model.pkl", "rb") as f:
    mood_model = pickle.load(f)

with open(f"{MODEL_DIR}/music_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open(f"{MODEL_DIR}/music_similarity.pkl", "rb") as f:
    similarity_matrix = pickle.load(f)

with open(f"{MODEL_DIR}/music_songs.pkl", "rb") as f:
    songs = pickle.load(f)

# ---------------------------
# Initialize Flask App
# ---------------------------
app = Flask(__name__)

# ---------------------------
# Routes
# ---------------------------

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "🎵 Music Mood Prediction & Recommendation API",
        "endpoints": {
            "/predict_mood": "POST - Predict song mood from features",
            "/recommend": "POST - Recommend similar songs"
        }
    })

@app.route("/predict_mood", methods=["POST"])
def predict_mood():
    """
    Example JSON body:
    {
        "tempo": 120,
        "energy": 0.7,
        "danceability": 0.8,
        "acousticness": 0.1
    }
    """
    data = request.json
    try:
        features = np.array([[data["tempo"], data["energy"], data["danceability"], data["acousticness"]]])
        mood_pred = mood_model.predict(features)[0]
        return jsonify({"predicted_mood": mood_pred})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/recommend", methods=["POST"])
def recommend_songs():
    """
    Example JSON body:
    {
        "artist": "Adele",
        "genre": "Pop",
        "mood": "Happy",
        "tempo": 100,
        "energy": 0.8,
        "danceability": 0.7,
        "acousticness": 0.2
    }
    """
    data = request.json
    try:
        # Combine text features
        user_text = data["artist"] + " " + data["genre"] + " " + data["mood"]
        user_text_features = vectorizer.transform([user_text])

        # Combine numeric features
        user_numeric = np.array([[data["tempo"], data["energy"], data["danceability"], data["acousticness"]]])
        user_combined = hstack([user_text_features, user_numeric])

        # Compute similarity
        sim_scores = cosine_similarity(user_combined, similarity_matrix).flatten()
        top_indices = sim_scores.argsort()[-5:][::-1]  # Top 5

        recommendations = songs.iloc[top_indices][["title", "artist", "genre", "mood"]].to_dict(orient="records")

        return jsonify({
            "input": data,
            "recommendations": recommendations
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ---------------------------
# Run App
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)