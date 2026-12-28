# Image Caption Generator Using CNN-LSTM

A deep-learning application that generates natural-language descriptions for uploaded images by combining convolutional visual feature extraction with an LSTM-based sequence decoder.

**Developed by Imran Hasan Badhon**

<p>
  <a href="https://github.com/imranbrand"><img src="https://img.shields.io/badge/GitHub-imranbrand-181717?logo=github" alt="GitHub"></a>
  <a href="https://www.python.org/downloads/release/python-3100/"><img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10"></a>
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN%20%2B%20LSTM-6A5ACD" alt="CNN and LSTM">
</p>

- **Portfolio:** [imran-hasan-badhon-portfolio.onrender.com](https://imran-hasan-badhon-portfolio.onrender.com)
- **LinkedIn:** [Imran Hasan Badhon](https://www.linkedin.com/in/imran-hasan-b4a4921a7/)

## Demo Preview

![Sample image used for image-captioning demonstration](https://raw.githubusercontent.com/imranbrand/cnn-lstm-image-caption-generator/main/example.jpg)

## Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model Files](#model-files)
- [Research Context](#research-context)
- [Limitations](#limitations)

## Overview

Image captioning connects computer vision and natural-language generation. This project takes an image as input, extracts visual information, and uses a trained sequence model to produce a text caption.

## How It Works

1. **Image input:** The user selects an image through the Flask interface.
2. **Preprocessing:** The image is prepared for the visual feature extractor.
3. **Feature extraction:** A CNN/Xception-based network encodes visual information.
4. **Caption generation:** An LSTM decoder predicts a sequence of words using the extracted features and tokenizer.
5. **Output:** The generated caption is displayed in the web application.

## Features

- Image upload through a Flask web interface.
- CNN/Xception-based visual feature extraction.
- LSTM-based sequential caption generation.
- Display of generated captions in the application.
- Separate model and tokenizer artifacts.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.10 |
| Deep learning | TensorFlow, Keras |
| Computer vision | CNN / Xception |
| Sequence modelling | LSTM |
| Web application | Flask |
| Supporting libraries | NumPy, Pillow |

## Requirements

- Python **3.10**
- pip
- Git
- Git LFS, if the repository uses LFS-managed model assets

## Installation

Run these commands in PowerShell from the folder where you want to keep the project:

```powershell
git clone https://github.com/imranbrand/cnn-lstm-image-caption-generator.git
cd cnn-lstm-image-caption-generator

py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python app.py
```

Open the local URL printed in the terminal by Flask.

If PowerShell blocks virtual-environment activation, use this command for the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Model Files

Some model or feature artifacts may be managed with Git LFS. If so, install Git LFS and retrieve the stored files:

```bash
git lfs install
git lfs pull
```

The trained model, tokenizer, and preprocessing configuration must be compatible with one another. Keep the expected filenames and paths consistent with the application code.

## Research Context

This project is associated with my academic work, **Image Caption Generator Using CNN-LSTM**, and explores visual feature extraction, sequence modelling, and automatic image description.

## Limitations

Generated captions can omit details or describe an image inaccurately. This project is an academic and portfolio demonstration, not a system for safety-critical image interpretation.

## Author

**Imran Hasan Badhon**

- [Portfolio](https://imran-hasan-badhon-portfolio.onrender.com)
- [LinkedIn](https://www.linkedin.com/in/imran-hasan-b4a4921a7/)
- [GitHub](https://github.com/imranbrand)
