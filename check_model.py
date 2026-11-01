import pickle
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import load_model

base = Path.cwd()
model_path = base / "models" / "model_9.h5"
tokenizer_path = base / "tokenizer.p"

print("TensorFlow:", tf.__version__)
print("Model exists:", model_path.exists())
print("Tokenizer exists:", tokenizer_path.exists())

with tokenizer_path.open("rb") as f:
    tokenizer = pickle.load(f)

print("Vocabulary size:", len(tokenizer.word_index))

model = load_model(str(model_path), compile=False)
print("MODEL LOADED SUCCESSFULLY")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
