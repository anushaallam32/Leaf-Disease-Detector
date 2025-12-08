import os
import numpy as np
from flask import Flask, request, render_template, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from werkzeug.utils import secure_filename

# Flask app setup
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained top classifier model (expects 1280-d feature vectors)
model = load_model("crop_pest_model.h5")

# Backbone feature extractor to produce 1280-length embeddings
feature_extractor = MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3),
    pooling="avg",
)

# Class names
class_names = [
    'Cashew anthracnose', 'Cashew gumosis', 'Cashew healthy', 'Cashew leaf miner',
    'Cashew red rust', 'Cassava bacterial blight', 'Cassava brown spot',
    'Cassava green mite', 'Cassava healthy', 'Cassava mosaic',
    'Maize fall armyworm', 'Maize grasshoper', 'Maize healthy',
    'Maize leaf beetle', 'Maize leaf blight', 'Maize leaf spot',
    'Maize streak virus', 'Tomato healthy', 'Tomato leaf blight',
    'Tomato leaf curl', 'Tomato septoria leaf spot', 'Tomato verticulium wilt'
]

# Simple recommendation knowledge base
RECOMMENDATIONS = {
    "Cashew leaf miner": {
        "category": "pest",
        "treatments": [
            "Use neem oil (azadirachtin) sprays at recommended dose",
            "Introduce/trap natural enemies, avoid broad-spectrum insecticides",
            "Yellow sticky traps to monitor adults"
        ],
        "care_steps": [
            "Prune and dispose of heavily infested leaves",
            "Avoid excessive nitrogen that favors miners",
            "Scout weekly during flush periods"
        ],
    },
    "Maize fall armyworm": {
        "category": "pest",
        "treatments": [
            "Apply Bacillus thuringiensis (Bt) formulations early",
            "Use pheromone traps for monitoring",
            "Targeted insecticides if damage exceeds threshold"
        ],
        "care_steps": [
            "Handpick larvae when feasible",
            "Destroy crop residues harboring pupae",
            "Plant tolerant varieties and rotate crops"
        ],
    },
    "Cassava bacterial blight": {
        "category": "disease",
        "treatments": [
            "Use disease-free cuttings and resistant varieties",
            "Copper-based bactericides where permitted",
            "Rogue infected plants to limit spread"
        ],
        "care_steps": [
            "Disinfect tools between fields",
            "Improve drainage; avoid water splash",
            "Implement field sanitation and spacing"
        ],
    },
    "Tomato septoria leaf spot": {
        "category": "disease",
        "treatments": [
            "Apply protectant fungicides (chlorothalonil/copper) as label directs",
            "Remove lower infected leaves",
            "Stake and mulch to reduce splash"
        ],
        "care_steps": [
            "Water at soil level; avoid overhead irrigation",
            "Rotate away from solanaceous crops 2–3 years",
            "Ensure airflow by pruning and spacing"
        ],
    },
    "healthy": {
        "category": "healthy",
        "treatments": ["No treatment needed"],
        "care_steps": [
            "Continue regular scouting",
            "Maintain balanced fertilization",
            "Irrigate properly; avoid leaf wetness in evenings"
        ],
    },
}

PEST_KEYWORDS = ["mite", "beetle", "worm", "grasshoper", "miner"]
DISEASE_KEYWORDS = ["blight", "spot", "rust", "mosaic", "curl", "wilt", "bacterial", "virus"]

def get_advice(label: str):
    label_lower = label.lower()
    kb_key = "healthy" if "healthy" in label_lower else None
    if kb_key is None:
        # Try exact keys present in RECOMMENDATIONS
        for key in RECOMMENDATIONS.keys():
            if key.lower() in label_lower:
                kb_key = key
                break
    # Fallback to heuristic category
    if kb_key is None:
        category = "pest" if any(k in label_lower for k in PEST_KEYWORDS) else (
            "disease" if any(k in label_lower for k in DISEASE_KEYWORDS) else "unknown"
        )
        return {
            "category": category,
            "treatments": [
                "Consult local extension guidelines for recommended actives",
                "Use IPM: monitor, threshold-based control, rotate modes of action",
            ],
            "care_steps": [
                "Sanitation: remove infected/dead tissue",
                "Ensure proper nutrition and irrigation",
                "Scout weekly and record incidences",
            ],
        }
    data = RECOMMENDATIONS[kb_key]
    return data

# Preprocess image for MobileNetV2 and extract features
def preprocess_and_extract(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = feature_extractor.predict(img_array)
    return features

# Prediction route
@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            # Predict: extract 1280-d features then run classifier
            features = preprocess_and_extract(filepath)
            preds = model.predict(features)[0]
            pred_class = class_names[np.argmax(preds)]
            confidence = float(np.max(preds))

            # Top-3 predictions
            top_indices = preds.argsort()[-3:][::-1]
            top_results = [(class_names[i], float(preds[i])) for i in top_indices]

            advice = get_advice(pred_class)
            return render_template(
                "predict.html",
                filename=filename,
                pred_class=pred_class,
                confidence=f"{confidence:.2f}",
                top_results=top_results,
                advice=advice
            )
    return render_template("predict.html")

# For displaying uploaded images
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return redirect(url_for("static", filename=f"uploads/{filename}"))

if __name__ == "__main__":
    app.run(debug=True,host='0.0.0.0',port=5000)
