
import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from tensorflow.keras.applications.xception import Xception
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "model_9.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.p"

MAX_LENGTH = 32


# ==================================================
# IMAGE FEATURE EXTRACTION
# ==================================================

def extract_features(image_path, cnn_model):
    """Extract image features using the Xception CNN."""

    image_path = Path(image_path).expanduser()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((299, 299))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

    # Match the original project's preprocessing.
    image_array = image_array / 127.5 - 1.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    features = cnn_model.predict(
        image_array,
        verbose=0
    )

    return features


# ==================================================
# CAPTION GENERATION
# ==================================================

def generate_caption(model, tokenizer, photo):
    """Generate a caption one word at a time."""

    index_to_word = {
        index: word
        for word, index in tokenizer.word_index.items()
    }

    current_text = "start"
    generated_words = []

    for _ in range(MAX_LENGTH):

        sequence = tokenizer.texts_to_sequences(
            [current_text]
        )[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=MAX_LENGTH,
            padding="pre"
        )

        predictions = model.predict(
            [photo, sequence],
            verbose=0
        )

        predicted_id = int(
            np.argmax(predictions[0])
        )

        word = index_to_word.get(predicted_id)

        if word is None:
            break

        if word == "end":
            break

        generated_words.append(word)
        current_text += " " + word

    return " ".join(generated_words)


# ==================================================
# MAIN APPLICATION
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate an image caption using "
            "Xception CNN and LSTM."
        )
    )

    parser.add_argument(
        "-i",
        "--image",
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    # Check required files.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            f"Tokenizer file not found: {TOKENIZER_PATH}"
        )

    # Load tokenizer.
    print("Loading tokenizer...")

    with TOKENIZER_PATH.open("rb") as file:
        tokenizer = pickle.load(file)

    # Compatibility fix for older saved tokenizers.
    if not hasattr(tokenizer, "analyzer"):
        tokenizer.analyzer = None

    # Load trained caption model.
    print("Loading caption model...")

    caption_model = load_model(
        str(MODEL_PATH),
        compile=False
    )

    # Load pretrained Xception CNN.
    print("Loading Xception CNN...")

    cnn_model = Xception(
        weights="imagenet",
        include_top=False,
        pooling="avg"
    )

    # Extract image features.
    print("Extracting image features...")

    photo = extract_features(
        args.image,
        cnn_model
    )

    # Generate caption.
    print("Generating caption...")

    caption = generate_caption(
        caption_model,
        tokenizer,
        photo
    )

    # Display result.
    print("\n" + "=" * 50)
    print("GENERATED IMAGE CAPTION")
    print("=" * 50)

    if caption:
        print(caption)
    else:
        print("No caption could be generated.")

    print("=" * 50)


# ==================================================
# APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
