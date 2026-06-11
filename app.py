import os
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import tensorflow as tf

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

app = Flask(__name__)

# Config
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
IMG_SIZE = (256, 256)
MODEL_PATH = 'model.h5'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max

# Load model once at startup
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# Class labels — sigmoid output: <0.5 = class 0, >=0.5 = class 1
# Adjust these if your training order was different
CLASS_LABELS = {0: "Captain America", 1: "Iron Man"}
CLASS_EMOJIS = {0: "🛡️", 1: "🦾"}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0          # Normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dim → (1, 256, 256, 3)
    return img_array


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload JPG, PNG, or WEBP.'}), 400

    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        img_array = preprocess_image(filepath)
        prediction = model.predict(img_array, verbose=0)[0][0]  # Sigmoid output

        confidence = float(prediction)
        if confidence >= 0.5:
            class_id = 1
            class_confidence = confidence
        else:
            class_id = 0
            class_confidence = 1.0 - confidence

        label = CLASS_LABELS[class_id]
        emoji = CLASS_EMOJIS[class_id]
        confidence_pct = round(class_confidence * 100, 2)

        # Clean up uploaded file
        os.remove(filepath)

        return jsonify({
            'prediction': label,
            'emoji': emoji,
            'confidence': confidence_pct,
            'raw_score': round(float(prediction), 4),
            'captain_america_prob': round((1 - float(prediction)) * 100, 2),
            'iron_man_prob': round(float(prediction) * 100, 2)
        })

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model': 'loaded'})


if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    print("Starting Flask server on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
