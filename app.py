
import os
import uuid
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename

from tensorflow.keras.applications.xception import Xception
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_9.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.p"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_LENGTH = 32
MAX_UPLOAD_SIZE = 10 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# Load models once when the Flask application starts.
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not TOKENIZER_PATH.is_file():
    raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")

print("Loading tokenizer...")
with TOKENIZER_PATH.open("rb") as file:
    tokenizer = pickle.load(file)

if not hasattr(tokenizer, "analyzer"):
    tokenizer.analyzer = None

print("Loading trained caption model...")
caption_model = load_model(str(MODEL_PATH), compile=False)

print("Loading Xception CNN...")
cnn_model = Xception(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

index_to_word = {
    index: word for word, index in tokenizer.word_index.items()
}

print("All AI models loaded successfully.")


def extract_features(image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((299, 299))
        array = np.asarray(image, dtype=np.float32)

    array = array / 127.5 - 1.0
    array = np.expand_dims(array, axis=0)

    return cnn_model.predict(array, verbose=0)


def generate_caption(photo):
    current_text = "start"
    generated_words = []

    for _ in range(MAX_LENGTH):
        sequence = tokenizer.texts_to_sequences([current_text])[0]
        sequence = pad_sequences([sequence], maxlen=MAX_LENGTH)

        predictions = caption_model.predict(
            [photo, sequence],
            verbose=0
        )

        predicted_id = int(np.argmax(predictions[0]))
        word = index_to_word.get(predicted_id)

        if word is None or word == "end":
            break

        generated_words.append(word)
        current_text += " " + word

    return " ".join(generated_words)


@app.route("/", methods=["GET", "POST"])
def index():
    caption = None
    image_url = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if not uploaded_file or not uploaded_file.filename:
            error = "Please select an image first."

        elif not allowed_file(uploaded_file.filename):
            error = "Upload a JPG, JPEG, PNG, or WEBP image."

        else:
            safe_name = secure_filename(uploaded_file.filename)
            extension = safe_name.rsplit(".", 1)[1].lower()
            unique_name = f"{uuid.uuid4().hex}.{extension}"
            destination = UPLOAD_FOLDER / unique_name

            try:
                uploaded_file.save(destination)

                # Validate and normalize the image before inference.
                with Image.open(destination) as image:
                    image.verify()

                features = extract_features(destination)
                caption = generate_caption(features)

                if not caption:
                    error = "The model could not generate a caption."
                else:
                    image_url = url_for(
                        "static",
                        filename=f"uploads/{unique_name}"
                    )

            except (UnidentifiedImageError, OSError, ValueError):
                error = "This image is invalid or cannot be processed."

                if destination.exists():
                    destination.unlink()

            except Exception:
                app.logger.exception("Caption generation failed.")
                error = (
                    "Caption generation failed. Please check the "
                    "server terminal for details."
                )

                if destination.exists():
                    destination.unlink()

    return render_template(
        "index.html",
        caption=caption,
        image_url=image_url,
        error=error
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html",
        caption=None,
        image_url=None,
        error="Image size must be 10 MB or less."
    ), 413


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
