from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
import cv2
import os
import ssl
import tempfile
import shutil
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from datetime import datetime
from typing import Optional

# --- Configuration ---
ssl._create_default_https_context = ssl._create_unverified_context

MODEL_PATH = './model/model.h5'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
UPLOAD_DIR = 'uploads'
CONVERTED_DIR = 'converted'
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB max upload
CLASS_NAMES = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']  # adjust if needed
NORMALIZE_PIXELS = False  # set True if your model expects inputs scaled to [0,1]

# --- App init ---
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

# Ensure directories exist at startup
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CONVERTED_DIR, exist_ok=True)


# --- Helpers ---
def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def ensure_dir(path: str) -> None:
    """Create the directory if it does not exist (race-safe-ish)."""
    os.makedirs(path, exist_ok=True)


def unique_filepath(directory: str, base_name: str, ext: str) -> str:
    """
    Produce a unique filename inside directory with pattern:
      <base_name>_converted_<YYYYmmdd_HHMMSS_mmm>[_n].<ext>
    where _n is added if there's still a collision.
    Returns absolute path.
    """
    ensure_dir(directory)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]  # milliseconds precision
    base = f"{base_name}_converted_{ts}"
    filename = f"{base}.{ext}"
    full = os.path.join(directory, filename)

    counter = 1
    while os.path.exists(full):
        filename = f"{base}_{counter}.{ext}"
        full = os.path.join(directory, filename)
        counter += 1

    return full


def preprocess_image_for_model(file_path: str):
    """
    Loads image and prepares shape (1,64,64,3) for model.predict.
    Normalizes to [0,1] if NORMALIZE_PIXELS=True.
    """
    img = load_img(file_path, target_size=(64, 64))  # PIL loader
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0).astype('float32')
    if NORMALIZE_PIXELS:
        img_array /= 255.0
    return img_array


def convert_to_sample_form(input_path: str, output_dir: str = CONVERTED_DIR) -> str:
    """
    Convert arbitrary fingerprint image to model sample form:
      - Read (preserve channels)
      - Drop alpha if present
      - Convert to grayscale
      - CLAHE equalization (fingerprint enhancement)
      - Resize to 64x64
      - Convert to 3-channel BGR
      - Save as BMP with unique name
    Returns the converted absolute filepath.
    """
    # read original
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read input image for conversion.")

    # drop alpha channel if present
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # convert to grayscale if needed
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # CLAHE for ridge enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)

    # Resize to model input
    resized = cv2.resize(equalized, (64, 64), interpolation=cv2.INTER_AREA)

    # Convert to 3 channels
    bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    # prepare unique output path
    base = os.path.splitext(os.path.basename(input_path))[0]
    out_path = unique_filepath(output_dir, base, 'bmp')

    # Save atomically using temp file then move
    ensure_dir(output_dir)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix='.bmp', dir=output_dir)
    os.close(tmp_fd)
    try:
        ok = cv2.imwrite(tmp_path, bgr)
        if not ok:
            raise IOError("Failed to write converted image to temporary path.")
        shutil.move(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                app.logger.debug("Could not remove tmp file: %s", tmp_path)

    return os.path.abspath(out_path)


# --- Routes ---
@app.route('/')
def home():
    # Assumes index.html exists in templates/ (unchanged)
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request.'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    # Secure the filename
    safe_name = secure_filename(file.filename)
    if not allowed_file(safe_name):
        return jsonify({'error': f'Invalid file type. Allowed: {ALLOWED_EXTENSIONS}'}), 400

    # Save uploaded to uploads/ with an atomic temporary file then move
    ensure_dir(UPLOAD_DIR)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix='_' + safe_name, dir=UPLOAD_DIR)
    os.close(tmp_fd)
    try:
        # write file stream to tmp_path
        file.stream.seek(0)
        with open(tmp_path, 'wb') as f:
            shutil.copyfileobj(file.stream, f)

        # finalize upload filename (avoid overwriting if same name)
        upload_final = tmp_path  # we can keep temp name unique; okay for processing
        app.logger.info("Saved uploaded file to %s", upload_final)

        # Decide flow
        used_conversion = False
        converted_path: Optional[str] = None

        if safe_name.lower().startswith('cluster'):
            # skip conversion and use uploaded image directly
            image_for_model = upload_final
            app.logger.info("Skipping conversion because filename starts with 'cluster': %s", safe_name)
        else:
            # convert image and use converted file
            converted_path = convert_to_sample_form(upload_final, CONVERTED_DIR)
            image_for_model = converted_path
            used_conversion = True
            app.logger.info("Converted file saved to %s", converted_path)

        # Preprocess then predict
        img_array = preprocess_image_for_model(image_for_model)
        preds = model.predict(img_array)
        predicted_class = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))

        predicted_label = CLASS_NAMES[predicted_class] if 0 <= predicted_class < len(CLASS_NAMES) else str(predicted_class)

        resp = {
            'predicted_class': predicted_class,
            'predicted_label': predicted_label,
            'confidence': confidence,
            'used_conversion': used_conversion,
        }
        if used_conversion:
            resp['converted_path'] = os.path.abspath(converted_path)
            resp['converted_filename'] = os.path.basename(converted_path)

        return jsonify(resp)

    except Exception as e:
        app.logger.exception("Prediction error")
        return jsonify({'error': str(e)}), 500

    finally:
        # try removing temporary uploaded file (we keep converted files on purpose)
        try:
            if 'upload_final' in locals() and os.path.exists(upload_final):
                os.remove(upload_final)
        except Exception:
            app.logger.debug("Could not delete uploaded tmp file: %s", upload_final)


if __name__ == '__main__':
    # For dev/testing only. In production use a proper WSGI server and disable debug.
    app.run(host='0.0.0.0', port=5000, debug=True)
