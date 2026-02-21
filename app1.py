import os
from flask import Flask, request, render_template, redirect, url_for, session
from werkzeug.utils import secure_filename

from inference_sdk import InferenceHTTPClient
from googletrans import Translator

# --------------------------
# Flask Setup
# --------------------------
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Required for session
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --------------------------
# Roboflow Model Setup
# --------------------------
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="sufp7FdshSJFWwVz5JA6"
)

MODEL_ID = "plants-diseases-detection-and-classification/12"


# ---------------------------------------------------------
# TRANSLATION SETUP
# ---------------------------------------------------------
translator = Translator()

def translate_text(text, dest_lang):
    """Translate text to destination language"""
    try:
        if not text or text.strip() == "":
            return text
        result = translator.translate(text, dest=dest_lang)
        return result.text
    except Exception as e:
        print(f"Translation error: {e}")
        return text  # Return original text if translation fails

# ---------------------------------------------------------
# KNOWLEDGE BASE (Pesticide + Care Recommendations)
# ---------------------------------------------------------
RECOMMENDATIONS = {
    "Apple Scab Leaf": {
        "category": "disease",
        "treatments": ["Mancozeb", "Captan", "Chlorothalonil", "Sulfur"],
        "care_steps": [
            "Remove fallen leaves",
            "Prune to improve airflow",
            "Apply fungicides early season"
        ]
    },
    "Apple leaf": {
        "category": "healthy",
        "treatments": ["No pesticide needed"],
        "care_steps": [
            "Regular irrigation",
            "Monitor for symptoms",
            "Proper nutrition"
        ]
    },
    "Apple rust leaf": {
        "category": "disease",
        "treatments": ["Myclobutanil", "Propiconazole", "Sulfur"],
        "care_steps": [
            "Remove nearby Juniper trees",
            "Prune infected branches",
            "Use resistant varieties"
        ]
    },
    "Bell_pepper leaf": {
        "category": "healthy",
        "treatments": ["No treatment needed"],
        "care_steps": ["Regular monitoring", "Proper watering"]
    },
    "Bell_pepper leaf spot": {
        "category": "disease",
        "treatments": ["Copper oxychloride", "Mancozeb", "Streptocycline"],
        "care_steps": [
            "Avoid overhead irrigation",
            "Remove infected leaves"
        ]
    },
    "Blueberry leaf": {
        "category": "healthy",
        "treatments": ["No pesticide needed"],
        "care_steps": ["Mulching", "pH balancing", "Pruning"]
    },
    "Cherry leaf": {
        "category": "healthy",
        "treatments": ["No pesticide unless symptoms appear"],
        "care_steps": ["General orchard hygiene", "Pruning"]
    },
    "Corn Gray leaf spot": {
        "category": "disease",
        "treatments": ["Azoxystrobin", "Propiconazole"],
        "care_steps": [
            "Crop rotation",
            "Remove residue",
            "Use resistant hybrid"
        ]
    },
    "Corn leaf blight": {
        "category": "disease",
        "treatments": ["Mancozeb", "Azoxystrobin", "Copper fungicides"],
        "care_steps": [
            "Improve spacing",
            "Remove infected leaves"
        ]
    },
    "Corn rust leaf": {
        "category": "disease",
        "treatments": ["Propiconazole", "Tebuconazole", "Mancozeb"],
        "care_steps": [
            "Destroy infected residue",
            "Use resistant hybrids"
        ]
    },
    "Peach leaf": {
        "category": "healthy",
        "treatments": ["No treatment needed"],
        "care_steps": ["Monitor symptoms"]
    },
    "Potato leaf": {
        "category": "healthy",
        "treatments": ["No pesticide required"],
        "care_steps": ["Regular monitoring"]
    },
    "Potato leaf early blight": {
        "category": "disease",
        "treatments": ["Mancozeb", "Chlorothalonil", "Copper fungicide"],
        "care_steps": [
            "Remove old leaves",
            "Rotate crops"
        ]
    },
    "Potato leaf late blight": {
        "category": "disease",
        "treatments": ["Metalaxyl + Mancozeb", "Cymoxanil", "Copper oxychloride"],
        "care_steps": [
            "Avoid wet leaves",
            "Destroy infected plants"
        ]
    },
    "Raspberry leaf": {
        "category": "healthy",
        "treatments": ["No pesticide needed"],
        "care_steps": ["Pruning", "Disease monitoring"]
    },
    "Soyabean leaf": {
        "category": "healthy",
        "treatments": ["No pesticide needed"],
        "care_steps": ["Balanced nutrition", "Weed control"]
    },
    "Squash Powdery mildew leaf": {
        "category": "disease",
        "treatments": ["Sulfur", "Potassium bicarbonate", "Myclobutanil"],
        "care_steps": [
            "Increase airflow",
            "Avoid overhead irrigation"
        ]
    },
    "Strawberry leaf": {
        "category": "healthy",
        "treatments": ["No pesticide required"],
        "care_steps": ["Mulching", "Regular weeding"]
    },
    "Tomato Early blight leaf": {
        "category": "disease",
        "treatments": ["Mancozeb", "Chlorothalonil", "Copper fungicides"],
        "care_steps": [
            "Mulch soil",
            "Avoid wetting leaves"
        ]
    },
    "Tomato Septoria leaf spot": {
        "category": "disease",
        "treatments": ["Chlorothalonil", "Copper sprays"],
        "care_steps": [
            "Remove lower leaves",
            "Improve airflow"
        ]
    },
    "Tomato leaf": {
        "category": "healthy",
        "treatments": ["No treatment needed"],
        "care_steps": ["Regular monitoring"]
    },
    "Tomato leaf bacterial spot": {
        "category": "disease",
        "treatments": ["Copper oxychloride", "Streptocycline"],
        "care_steps": [
            "Avoid water splash",
            "Sanitize tools"
        ]
    },
    "Tomato leaf late blight": {
        "category": "disease",
        "treatments": ["Metalaxyl", "Mancozeb", "Cymoxanil"],
        "care_steps": [
            "Remove infected plants",
            "Avoid humidity"
        ]
    },
    "Tomato leaf mosaic virus": {
        "category": "virus",
        "treatments": ["No pesticide works for viruses"],
        "care_steps": [
            "Disinfect tools",
            "Remove infected plants"
        ]
    },
    "Tomato leaf yellow virus": {
        "category": "virus",
        "treatments": ["Imidacloprid", "Neem oil"],
        "care_steps": [
            "Use sticky traps",
            "Remove infected plants"
        ]
    },
    "Tomato mold leaf": {
        "category": "disease",
        "treatments": ["Chlorothalonil", "Copper fungicides"],
        "care_steps": [
            "Improve ventilation",
            "Reduce humidity"
        ]
    },
    "Tomato two spotted spider mites leaf": {
        "category": "pest",
        "treatments": ["Abamectin", "Neem oil", "Spiromesifen"],
        "care_steps": [
            "Wash leaves with water",
            "Increase humidity"
        ]
    },
    "grape leaf": {
        "category": "healthy",
        "treatments": ["No treatment required"],
        "care_steps": ["Pruning", "Disease prevention"]
    },
    "grape leaf black rot": {
        "category": "disease",
        "treatments": ["Myclobutanil", "Captan", "Mancozeb"],
        "care_steps": [
            "Remove infected clusters",
            "Improve airflow"
        ]
    }
}


# ---------------------------------------------------------
# HELPER: Get Advice
# ---------------------------------------------------------
def get_advice(label, lang='en'):
    if label in RECOMMENDATIONS:
        advice = RECOMMENDATIONS[label]
        
        if lang != 'en':
            # Translate treatments
            translated_treatments = [translate_text(t, lang) for t in advice["treatments"]]
            # Translate care steps
            translated_care_steps = [translate_text(s, lang) for s in advice["care_steps"]]
            # Translate category
            translated_category = translate_text(advice["category"], lang)
            
            return {
                "category": translated_category,
                "treatments": translated_treatments,
                "care_steps": translated_care_steps
            }
        
        return advice

    # Fallback if unknown
    fallback = {
        "category": "unknown",
        "treatments": ["No data available"],
        "care_steps": ["Please consult local agriculture expert"]
    }
    
    if lang != 'en':
        fallback["treatments"] = [translate_text(t, lang) for t in fallback["treatments"]]
        fallback["care_steps"] = [translate_text(s, lang) for s in fallback["care_steps"]]
        fallback["category"] = translate_text(fallback["category"], lang)
    
    return fallback


# ---------------------------------------------------------
# ROUTES (unchanged)
# ---------------------------------------------------------
@app.route("/")
def landing():
    return render_template("landing.html")

@app.route("/home")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")


# ---------------------------------------------------------
# PREDICTION ROUTE
# ---------------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    # Handle language toggle
    if request.args.get('lang'):
        session['language'] = request.args.get('lang')
    
    current_lang = session.get('language', 'en')
    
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

            # Run Roboflow prediction
            result = CLIENT.infer(filepath, model_id=MODEL_ID)

            if "predictions" not in result or len(result["predictions"]) == 0:
                pred_class = "Not detected"
                confidence = 0.0
                advice = get_advice(pred_class, current_lang)
                top_results = []
            else:
                pred = sorted(result["predictions"], key=lambda x: x["confidence"], reverse=True)[0]
                pred_class = pred["class"]
                confidence = pred["confidence"]

                # top-1 only
                top_results = [(pred_class, confidence)]
                advice = get_advice(pred_class, current_lang)

            return render_template(
                "predict.html",
                filename=filename,
                pred_class=pred_class,
                confidence=f"{confidence:.2f}",
                top_results=top_results,
                advice=advice,
                current_lang=current_lang
            )

    return render_template("predict.html", current_lang=current_lang)


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return redirect(url_for("static", filename=f"uploads/{filename}"))


# ---------------------------------------------------------
# RUN APP
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
