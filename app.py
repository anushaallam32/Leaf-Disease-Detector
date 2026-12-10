import os
import io
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, send_file, jsonify, session
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from werkzeug.utils import secure_filename
from googletrans import Translator
import time
from PIL import Image, UnidentifiedImageError
from gtts import gTTS

# Flask app setup
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "agrivision-crop-pest-secret")
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
BLUR_THRESHOLD = 40.0
MIN_IMAGE_WIDTH = 120
MIN_IMAGE_HEIGHT = 120
LOW_CONTRAST_THRESHOLD = 18.0

ERROR_MESSAGES = {
    "no_file": "Please select an image and upload properly.",
    "bad_format": "Invalid file format. Please upload a proper image in PNG, JPG, JPEG, or WEBP format only.",
    "invalid_image": "This file is not a valid image. Please upload a proper clear leaf photo.",
    "too_small": "Image is too small. Please upload a clear, properly captured leaf photo.",
    "blurry": "Image is not clear. Please upload a clear, focused leaf image with good lighting.",
    "low_quality": "Image quality is too low or unclear. Please upload a proper clear leaf image.",
}

# Initialize Google Translator
translator = Translator()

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

# Recommendation knowledge base (pesticide + treatments + care)
RECOMMENDATIONS = {
    "Cashew anthracnose": {
        "category": "disease",
        "pesticide": "Mancozeb / Carbendazim",
        "treatments": [
            "Spray Mancozeb or Carbendazim as per label dose",
            "Remove and burn infected twigs and leaves",
            "Improve canopy airflow through pruning",
        ],
        "care_steps": [
            "Avoid overhead irrigation during humid weather",
            "Sanitize pruning tools between trees",
            "Monitor orchards weekly during rainy season",
        ],
    },
    "Cashew gumosis": {
        "category": "disease",
        "pesticide": "Copper oxychloride / Bordeaux mixture",
        "treatments": [
            "Apply copper-based fungicide to trunk lesions",
            "Scrape diseased bark and apply wound paste",
            "Maintain tree vigor with balanced nutrition",
        ],
        "care_steps": [
            "Avoid mechanical injury to trunks",
            "Improve drainage in waterlogged areas",
            "Remove severely affected branches",
        ],
    },
    "Cashew healthy": {
        "category": "healthy",
        "pesticide": "No pesticide required",
        "treatments": ["No treatment needed"],
        "care_steps": [
            "Continue regular scouting",
            "Maintain balanced fertilization",
            "Irrigate properly during dry spells",
        ],
    },
    "Cashew leaf miner": {
        "category": "pest",
        "pesticide": "Neem oil (azadirachtin) / Chlorantraniliprole",
        "treatments": [
            "Use neem oil (azadirachtin) sprays at recommended dose",
            "Introduce/trap natural enemies, avoid broad-spectrum insecticides",
            "Yellow sticky traps to monitor adults",
        ],
        "care_steps": [
            "Prune and dispose of heavily infested leaves",
            "Avoid excessive nitrogen that favors miners",
            "Scout weekly during flush periods",
        ],
    },
    "Cashew red rust": {
        "category": "disease",
        "pesticide": "Sulfur / Hexaconazole",
        "treatments": [
            "Apply sulfur or triazole fungicide early",
            "Remove heavily infected leaves",
            "Avoid dense canopy that traps humidity",
        ],
        "care_steps": [
            "Prune for better air circulation",
            "Avoid excessive nitrogen fertilization",
            "Monitor during humid months",
        ],
    },
    "Cassava bacterial blight": {
        "category": "disease",
        "pesticide": "Copper oxychloride / Streptocycline",
        "treatments": [
            "Use disease-free cuttings and resistant varieties",
            "Copper-based bactericides where permitted",
            "Rogue infected plants to limit spread",
        ],
        "care_steps": [
            "Disinfect tools between fields",
            "Improve drainage; avoid water splash",
            "Implement field sanitation and spacing",
        ],
    },
    "Cassava brown spot": {
        "category": "disease",
        "pesticide": "Mancozeb / Chlorothalonil",
        "treatments": [
            "Apply protectant fungicide at first symptoms",
            "Remove lower infected leaves",
            "Use resistant varieties where available",
        ],
        "care_steps": [
            "Rotate fields to reduce inoculum",
            "Avoid leaf wetness in evenings",
            "Maintain balanced potassium nutrition",
        ],
    },
    "Cassava green mite": {
        "category": "pest",
        "pesticide": "Abamectin / Spiromesifen",
        "treatments": [
            "Release or conserve predatory mites",
            "Apply miticide only above economic threshold",
            "Use resistant cassava varieties",
        ],
        "care_steps": [
            "Monitor undersides of young leaves",
            "Avoid broad-spectrum insecticides that kill predators",
            "Irrigate to reduce drought stress",
        ],
    },
    "Cassava healthy": {
        "category": "healthy",
        "pesticide": "No pesticide required",
        "treatments": ["No treatment needed"],
        "care_steps": [
            "Continue scouting for mites and mosaic",
            "Use certified planting material",
            "Maintain weed-free field borders",
        ],
    },
    "Cassava mosaic": {
        "category": "disease",
        "pesticide": "Imidacloprid (vector control) — no cure for virus",
        "treatments": [
            "Use virus-free planting stakes",
            "Control whitefly vectors with approved insecticides",
            "Rogue infected plants early",
        ],
        "care_steps": [
            "Plant resistant varieties",
            "Avoid moving infected material between fields",
            "Monitor for whitefly populations",
        ],
    },
    "Maize fall armyworm": {
        "category": "pest",
        "pesticide": "Emamectin benzoate / Spinosad",
        "treatments": [
            "Apply Bacillus thuringiensis (Bt) formulations early",
            "Use pheromone traps for monitoring",
            "Targeted insecticides if damage exceeds threshold",
        ],
        "care_steps": [
            "Handpick larvae when feasible",
            "Destroy crop residues harboring pupae",
            "Plant tolerant varieties and rotate crops",
        ],
    },
    "Maize grasshoper": {
        "category": "pest",
        "pesticide": "Lambda-cyhalothrin / Malathion",
        "treatments": [
            "Apply recommended insecticide at economic threshold",
            "Use bait formulations where appropriate",
            "Encourage natural predators and birds",
        ],
        "care_steps": [
            "Clear weeds along field margins",
            "Scout field edges first",
            "Avoid unnecessary broad-spectrum sprays",
        ],
    },
    "Maize healthy": {
        "category": "healthy",
        "pesticide": "No pesticide required",
        "treatments": ["No treatment needed"],
        "care_steps": [
            "Monitor for armyworm and beetles weekly",
            "Maintain balanced NPK fertilization",
            "Ensure adequate soil moisture",
        ],
    },
    "Maize leaf beetle": {
        "category": "pest",
        "pesticide": "Imidacloprid / Carbaryl",
        "treatments": [
            "Apply insecticide when defoliation exceeds threshold",
            "Use seed treatment in high-pressure areas",
            "Rotate insecticide modes of action",
        ],
        "care_steps": [
            "Scout at vegetative and silking stages",
            "Remove crop residues after harvest",
            "Plant early to avoid peak pest flights",
        ],
    },
    "Maize leaf blight": {
        "category": "disease",
        "pesticide": "Mancozeb / Azoxystrobin",
        "treatments": [
            "Apply fungicide at first leaf lesions",
            "Use resistant hybrids",
            "Rotate with non-host crops",
        ],
        "care_steps": [
            "Plow under infected crop residue",
            "Avoid dense planting",
            "Balanced fertilization to reduce susceptibility",
        ],
    },
    "Maize leaf spot": {
        "category": "disease",
        "pesticide": "Mancozeb / Pyraclostrobin",
        "treatments": [
            "Spray protectant fungicide during humid weather",
            "Use tolerant hybrids",
            "Remove heavily infected lower leaves",
        ],
        "care_steps": [
            "Improve field drainage",
            "Rotate crops for 2 seasons",
            "Avoid excessive nitrogen",
        ],
    },
    "Maize streak virus": {
        "category": "disease",
        "pesticide": "Imidacloprid (leafhopper control)",
        "treatments": [
            "Control leafhopper vectors with systemic insecticides",
            "Plant virus-tolerant hybrids",
            "Rogue infected plants early in season",
        ],
        "care_steps": [
            "Avoid late planting in high-risk areas",
            "Remove volunteer maize plants",
            "Monitor for leafhopper activity",
        ],
    },
    "Tomato healthy": {
        "category": "healthy",
        "pesticide": "No pesticide required",
        "treatments": ["No treatment needed"],
        "care_steps": [
            "Scout regularly for blight and curl",
            "Stake plants for airflow",
            "Mulch to reduce soil splash",
        ],
    },
    "Tomato leaf blight": {
        "category": "disease",
        "pesticide": "Chlorothalonil / Mancozeb",
        "treatments": [
            "Apply protectant fungicide on schedule",
            "Remove infected lower foliage",
            "Stake and prune for airflow",
        ],
        "care_steps": [
            "Water at soil level only",
            "Rotate away from solanaceous crops",
            "Destroy infected plant debris",
        ],
    },
    "Tomato leaf curl": {
        "category": "disease",
        "pesticide": "Imidacloprid / Thiamethoxam (whitefly control)",
        "treatments": [
            "Control whitefly vectors with approved insecticides",
            "Use virus-resistant varieties",
            "Remove severely infected plants",
        ],
        "care_steps": [
            "Use yellow sticky traps for whiteflies",
            "Avoid planting near infected fields",
            "Disinfect tools between plants",
        ],
    },
    "Tomato septoria leaf spot": {
        "category": "disease",
        "pesticide": "Chlorothalonil / Copper oxychloride",
        "treatments": [
            "Apply protectant fungicides (chlorothalonil/copper) as label directs",
            "Remove lower infected leaves",
            "Stake and mulch to reduce splash",
        ],
        "care_steps": [
            "Water at soil level; avoid overhead irrigation",
            "Rotate away from solanaceous crops 2–3 years",
            "Ensure airflow by pruning and spacing",
        ],
    },
    "Tomato verticulium wilt": {
        "category": "disease",
        "pesticide": "No effective chemical cure — use resistant varieties",
        "treatments": [
            "Plant Verticillium-resistant tomato varieties",
            "Soil solarization where feasible",
            "Avoid moving infested soil between fields",
        ],
        "care_steps": [
            "Rotate with non-solanaceous crops",
            "Maintain balanced nutrition",
            "Remove and destroy wilted plants",
        ],
    },
    "healthy": {
        "category": "healthy",
        "pesticide": "No pesticide required",
        "treatments": ["No treatment needed"],
        "care_steps": [
            "Continue regular scouting",
            "Maintain balanced fertilization",
            "Irrigate properly; avoid leaf wetness in evenings",
        ],
    },
}

NAV_LABELS = {
    "en": {"home": "Home", "about": "About", "predict": "Predict", "language": "Language"},
    "te": {"home": "హోమ్", "about": "గురించి", "predict": "అంచనా", "language": "భాష"},
}

HOME_CONTENT = {
    "title": "Welcome to AgriVision",
    "intro": "Diagnose crop pests and diseases from leaf images with AI assistance. Upload a photo and receive predictions with confidence scores.",
    "badge_1": "22 Classes",
    "badge_2": "MobileNetV2",
    "badge_3": "Fast & Lightweight",
    "cta": "Start a Prediction",
    "how_title": "How it works",
    "how_1": "Capture a clear photo of the leaf.",
    "how_2": "Upload on the Predict page.",
    "how_3": "Review prediction, pesticide advice, and confidence.",
    "model_title": "Model at a glance",
    "model_1": "Backbone: MobileNetV2 (ImageNet features)",
    "model_2": "Classifier: Custom Dense head (22 classes)",
    "model_3": "Input size: 224 × 224",
    "crops_title": "Supported Crops",
    "step1_title": "Capture",
    "step1_text": "Photograph the symptomatic leaf in good lighting.",
    "step2_title": "Upload",
    "step2_text": "Go to Predict and upload the image securely.",
    "step3_title": "Review",
    "step3_text": "Check prediction, recommended pesticide, and confidence.",
}

ABOUT_CONTENT = {
    "title": "About This Project",
    "intro": "AgriVision leverages deep learning to detect pests and diseases on key crops including Cashew, Cassava, Maize, and Tomato. It blends MobileNetV2 feature extraction with a lightweight classifier trained on curated leaf images.",
    "badge_1": "AI for Agriculture",
    "badge_2": "Privacy First",
    "badge_3": "Decision Support",
    "classes_title": "Supported Classes",
    "classes_1": "Cashew: anthracnose, gumosis, healthy, leaf miner, red rust",
    "classes_2": "Cassava: bacterial blight, brown spot, green mite, healthy, mosaic",
    "classes_3": "Maize: fall armyworm, grasshoper, healthy, leaf beetle, leaf blight, leaf spot, streak virus",
    "classes_4": "Tomato: healthy, leaf blight, leaf curl, septoria leaf spot, verticillium wilt",
    "use_title": "Intended Use",
    "use_text": "This tool provides decision support. Confirm results with local experts and consider field context before treatment.",
    "privacy_title": "Privacy",
    "privacy_text": "Uploaded images are processed to make predictions and remain on your device/server. No data is shared externally.",
    "tl1_title": "Data Collection",
    "tl1_text": "Curated leaf images across crops and conditions with quality checks.",
    "tl2_title": "Model Training",
    "tl2_text": "Transfer learning with MobileNetV2 features and custom classifier.",
    "tl3_title": "Deployment",
    "tl3_text": "Packaged into a lightweight Flask app for quick, local predictions.",
}

PEST_KEYWORDS = ["mite", "beetle", "worm", "grasshoper", "miner"]
DISEASE_KEYWORDS = ["blight", "spot", "rust", "mosaic", "curl", "wilt", "bacterial", "virus"]

# Translation cache to avoid repeated API calls
translation_cache = {}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def localized_error(message_key, target_lang="en"):
    message = ERROR_MESSAGES.get(message_key, ERROR_MESSAGES["invalid_image"])
    if target_lang != "en":
        return translate_text(message, target_lang)
    return message


def is_blurry_image(img_path):
    with Image.open(img_path) as img:
        grayscale = img.convert("L").resize((224, 224))
        img_array = np.asarray(grayscale, dtype=np.float32)

    diff_x = np.diff(img_array, axis=1)
    diff_y = np.diff(img_array, axis=0)
    sharpness_score = float(np.var(diff_x) + np.var(diff_y))
    return sharpness_score < BLUR_THRESHOLD


def is_low_quality_image(img_path):
    with Image.open(img_path) as img:
        grayscale = img.convert("L").resize((224, 224))
        img_array = np.asarray(grayscale, dtype=np.float32)
    contrast = float(np.std(img_array))
    brightness = float(np.mean(img_array))
    return contrast < LOW_CONTRAST_THRESHOLD or brightness < 25 or brightness > 245


def validate_uploaded_image(filepath):
    try:
        with Image.open(filepath) as img:
            img.load()
            width, height = img.size
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                return "too_small"
            if img.mode not in ("RGB", "RGBA", "L"):
                return "invalid_image"
    except (UnidentifiedImageError, OSError, ValueError):
        return "invalid_image"

    if is_blurry_image(filepath):
        return "blurry"
    if is_low_quality_image(filepath):
        return "low_quality"
    return None


def is_healthy_prediction(pred_class, advice):
    if advice.get("category", "").lower() == "healthy":
        return True
    return "healthy" in pred_class.lower()

def translate_text(text, target_lang='en', source_lang='en'):
    """
    Translate text using Google Translate API
    Returns the original text if target_lang is 'en' or if translation fails
    """
    if target_lang == 'en' or source_lang == target_lang:
        return text
    
    # Create cache key
    cache_key = f"{text}_{source_lang}_{target_lang}"
    
    # Check cache first
    if cache_key in translation_cache:
        return translation_cache[cache_key]
    
    try:
        # Attempt translation with retry logic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                translated = translator.translate(text, src=source_lang, dest=target_lang)
                result = translated.text
                translation_cache[cache_key] = result
                return result
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"Translation failed after {max_retries} attempts: {e}")
                    return text
                time.sleep(1)  # Wait before retry
    except Exception as e:
        print(f"Translation error: {e}")
        return text
    
    return text

def translate_advice(advice, target_lang='en'):
    """Translate advice dictionary including pesticide, category, treatments, and care steps."""
    if target_lang == 'en':
        return advice

    return {
        'category': translate_text(advice['category'], target_lang),
        'pesticide': translate_text(advice['pesticide'], target_lang),
        'treatments': [translate_text(treatment, target_lang) for treatment in advice['treatments']],
        'care_steps': [translate_text(step, target_lang) for step in advice['care_steps']],
    }


def localize_page_content(content, target_lang='en'):
    if target_lang == 'en':
        return content
    return {key: translate_text(value, target_lang) for key, value in content.items()}


def get_current_language():
    return session.get('language', 'en')


def get_pesticide_heading(category, target_lang='en'):
    category_lower = (category or '').lower()
    if category_lower == 'healthy' or 'healthy' in category_lower:
        heading = 'Pesticide Status'
    elif category_lower == 'pest' or 'pest' in category_lower:
        heading = 'Recommended Insecticide / Pesticide'
    elif category_lower == 'disease' or 'disease' in category_lower or 'virus' in category_lower:
        heading = 'Recommended Fungicide / Pesticide'
    else:
        heading = 'Recommended Pesticide'

    if target_lang == 'en':
        return heading
    return translate_text(heading, target_lang)


def get_advice(label: str):
    if label in RECOMMENDATIONS:
        return RECOMMENDATIONS[label]

    label_lower = label.lower()
    for key in sorted(RECOMMENDATIONS.keys(), key=len, reverse=True):
        if key.lower() == label_lower or key.lower() in label_lower:
            return RECOMMENDATIONS[key]

    if "healthy" in label_lower:
        return RECOMMENDATIONS["healthy"]

    category = "pest" if any(k in label_lower for k in PEST_KEYWORDS) else (
        "disease" if any(k in label_lower for k in DISEASE_KEYWORDS) else "unknown"
    )
    if category == "pest":
        pesticide = "Imidacloprid / Lambda-cyhalothrin (follow local label)"
    elif category == "disease":
        pesticide = "Mancozeb / Copper oxychloride (follow local label)"
    else:
        pesticide = "Consult local agriculture expert for recommended pesticide"
    return {
        "category": category,
        "pesticide": pesticide,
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


@app.before_request
def persist_language_choice():
    lang = request.args.get('lang') or request.form.get('language')
    if lang in {'en', 'te'}:
        session['language'] = lang


@app.context_processor
def inject_globals():
    lang = get_current_language()
    nav = NAV_LABELS.get(lang, NAV_LABELS['en'])
    return {
        'selected_lang': lang,
        'nav': nav,
    }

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
    lang = get_current_language()
    return render_template("home.html", page=localize_page_content(HOME_CONTENT, lang))


@app.route("/about")
def about():
    lang = get_current_language()
    return render_template("about.html", page=localize_page_content(ABOUT_CONTENT, lang))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        target_lang = request.form.get('language', get_current_language())
        session['language'] = target_lang

        if "file" not in request.files:
            return render_template(
                "predict.html",
                error_message=localized_error("no_file", target_lang),
                selected_lang=target_lang
            )

        file = request.files["file"]
        if file.filename == "":
            return render_template(
                "predict.html",
                error_message=localized_error("no_file", target_lang),
                selected_lang=target_lang
            )

        if file:
            if not allowed_file(file.filename):
                return render_template(
                    "predict.html",
                    error_message=localized_error("bad_format", target_lang),
                    selected_lang=target_lang
                )

            filename = secure_filename(file.filename)
            if not filename:
                return render_template(
                    "predict.html",
                    error_message=localized_error("bad_format", target_lang),
                    selected_lang=target_lang
                )

            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            validation_error = validate_uploaded_image(filepath)
            if validation_error:
                if os.path.exists(filepath):
                    os.remove(filepath)
                return render_template(
                    "predict.html",
                    error_message=localized_error(validation_error, target_lang),
                    selected_lang=target_lang
                )

            print(f"DEBUG: Selected language = {target_lang}")
            print(f"DEBUG: Form data = {request.form}")

            # Predict: extract 1280-d features then run classifier
            features = preprocess_and_extract(filepath)
            preds = model.predict(features)[0]
            pred_class = class_names[np.argmax(preds)]
            confidence = float(np.max(preds))

            advice = get_advice(pred_class)
            print(f"DEBUG: Original prediction = {pred_class}")
            
            # Translate predictions and advice if target language is not English
            if target_lang != 'en':
                print(f"DEBUG: Translating to {target_lang}")
                translated_pred_class = translate_text(pred_class, target_lang)
                translated_advice = translate_advice(advice, target_lang)
                print(f"DEBUG: Translated prediction = {translated_pred_class}")
            else:
                print("DEBUG: Using English (no translation)")
                translated_pred_class = pred_class
                translated_advice = advice

            display_advice = translated_advice if target_lang != 'en' else advice
            pesticide_heading = get_pesticide_heading(advice['category'], target_lang)
            show_confidence = not is_healthy_prediction(pred_class, advice)

            return render_template(
                "predict.html",
                filename=filename,
                pred_class=pred_class,
                translated_pred_class=translated_pred_class,
                confidence=f"{confidence * 100:.2f}%",
                show_confidence=show_confidence,
                advice=advice,
                translated_advice=translated_advice,
                display_advice=display_advice,
                pesticide_heading=pesticide_heading,
                selected_lang=target_lang
            )
    return render_template("predict.html", selected_lang=get_current_language())

@app.route("/speak", methods=["POST"])
def speak():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    lang = (data.get("lang") or "en").strip().lower()

    if not text:
        return jsonify({"error": "No text provided for voice playback."}), 400

    if lang not in {"en", "te"}:
        lang = "en"

    try:
        tts = gTTS(text=text, lang=lang)
        audio_stream = io.BytesIO()
        tts.write_to_fp(audio_stream)
        audio_stream.seek(0)
        return send_file(
            audio_stream,
            mimetype="audio/mpeg",
            as_attachment=False,
            download_name="prediction.mp3"
        )
    except Exception as exc:
        print(f"TTS generation failed: {exc}")
        return jsonify({"error": "Unable to generate voice right now. Please try again."}), 500

# For displaying uploaded images
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return redirect(url_for("static", filename=f"uploads/{filename}"))

if __name__ == "__main__":
    app.run(debug=True,host='0.0.0.0',port=5000)
