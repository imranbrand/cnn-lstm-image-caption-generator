# CNN-LSTM Image Caption Generator

A deep-learning application that generates natural-language captions for uploaded images using a CNN-based visual feature extractor and an LSTM-based sequence model.

**Author:** Imran Hasan Badhon  
**Portfolio:** https://imran-hasan-badhon-portfolio.onrender.com  
**GitHub:** https://github.com/imranbrand

## Project Overview

The project explores an image-captioning pipeline that connects computer vision with natural-language generation:

1. An input image is provided through a web interface.
2. A convolutional neural network extracts visual features.
3. An LSTM-based decoder generates a textual description.
4. The generated caption is displayed to the user.

## Key Features

- Upload an image through a Flask web interface.
- Generate a caption using a trained deep-learning model.
- Display the generated text in the application.
- Keep model and feature artifacts under Git LFS where configured.

## Technology Stack

- Python 3.10
- TensorFlow / Keras
- CNN / Xception-based visual feature extraction
- LSTM sequence modelling
- Flask
- NumPy
- Pillow

## Local Setup

Use Python 3.10 for the environment.

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask in your terminal.

## Model and Large Files

Some model or feature files may be stored with Git LFS. Install Git LFS before cloning/downloading LFS-managed assets:

```bash
git lfs install
git lfs pull
```

The trained model and tokenizer must match the versions expected by the application. Check the repository's model files and configuration before inference.

## Research Context

This project is related to my academic work on **Image Caption Generator Using CNN-LSTM**, exploring visual feature extraction, sequence generation, and automatic image description.

## Author & Links

- **Imran Hasan Badhon**
- Portfolio: https://imran-hasan-badhon-portfolio.onrender.com
- LinkedIn: https://www.linkedin.com/in/imran-hasan-b4a4921a7/
- GitHub: https://github.com/imranbrand

## Disclaimer

This repository is an academic and portfolio project. Generated captions may be incomplete or inaccurate and should not be treated as authoritative descriptions.
