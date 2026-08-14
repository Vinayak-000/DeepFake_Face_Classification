# Deepfake Face Classification (Real or Render)

A full-stack deepfake detection system designed to analyze and classify human faces in images and videos as real or AI-generated/manipulated. The project combines a MobileNetV2-based deep learning classification pipeline with OpenCV YuNet face detection and a Next.js web application.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation and Setup](#installation-and-setup)
  - [1. Backend Setup](#1-backend-setup)
  - [2. Frontend Setup](#2-frontend-setup)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Technical Stack](#technical-stack)

---

## Overview

Deepfake technology poses serious security and authenticity concerns across digital media. This repository provides an end-to-end platform for detecting manipulated facial media:
1. **Face Localization**: Uses the OpenCV YuNet ONNX model for high-accuracy face detection and bounding box extraction.
2. **Deepfake Classification**: Employs a custom MobileNetV2 model fine-tuned on deepfake image datasets.
3. **Interactive UI**: A modern dashboard providing drag-and-drop file upload, real-time confidence scores, visual bounding boxes, and PDF verification reports.

---

## Key Features

- **Single and Multi-Face Image Analysis**: Detects all faces in an image, computes individual confidence and classification scores, and provides an aggregated prediction.
- **Video Stream Analysis**: Extracts frames at regular intervals, evaluates facial regions, and generates temporal fake vs. real probability distributions.
- **Visual Feedback**: Returns base64 annotated images with bounding boxes showing face detection confidence and fake/real classifications.
- **PDF Report Generation**: Exports verification summaries and detailed analytics for forensic audit.
- **Model Training Pipeline**: Includes Jupyter notebooks for training, validation, and evaluation on custom datasets.

---

## System Architecture

```
[ User / Client ]
       |
       v
[ Next.js Frontend (Port 3000) ]
       |
       |  REST API Requests (multipart/form-data)
       v
[ FastAPI Backend (Port 8000) ]
       |
       +---> [ YuNet Face Detection ONNX ] (Locate and crop faces)
       |
       +---> [ MobileNetV2 Classifier ]    (Classify cropped faces)
       |
       v
[ Response: Labels, Confidence, Annotated Base64 Image ]
```

---

## Repository Structure

```
Deepfake_Face_Classification/
├── README.md
└── real-or-render/
    ├── api_for_mini_project.py        # FastAPI backend service
    ├── face_detection_yunet_2023mar.onnx # OpenCV YuNet face detection model
    ├── package.json                   # Node.js dependencies and scripts
    ├── Model_Creaton/                 # Training and evaluation notebooks
    │   ├── deepfake_train.ipynb       # MobileNetV2 training pipeline
    │   └── deefake_test.ipynb         # Evaluation, classification report, PR curves
    ├── app/                           # Next.js App Router (pages and routes)
    │   ├── layout.tsx
    │   ├── page.tsx
    │   ├── verify-image/              # Image verification page
    │   ├── verify-video/              # Video verification page
    │   └── api/generate-pdf/          # Server-side PDF export route
    ├── components/                    # UI and business logic components
    │   ├── file-uploader.tsx
    │   ├── verification-result.tsx
    │   ├── statistics-section.tsx
    │   └── ui/                        # Reusable UI elements
    ├── config/                        # Site configuration
    └── lib/                           # Utility functions and theme helpers
```

---

## Prerequisites

- **Python**: 3.9 or higher
- **Node.js**: 18.x, 20.x, or higher
- **npm** or **yarn** / **pnpm**
- **Model Files**:
  - `real-or-render/face_detection_yunet_2023mar.onnx` (included in repository)
  - `real-or-render/project512.pkl` or exported `.keras` model artifact

---

## Installation and Setup

### 1. Backend Setup

Navigate to the project directory and create a virtual environment:

```bash
cd real-or-render
python3 -m venv venv
source venv/bin/activate
```

Install the required Python dependencies:

```bash
pip install fastapi uvicorn tensorflow opencv-python-headless pillow numpy scikit-learn python-multipart
```

Ensure the pre-trained classification model (`project512.pkl`) is placed in the `real-or-render` directory alongside `api_for_mini_project.py`.

### 2. Frontend Setup

In a separate terminal, install the Node.js packages:

```bash
cd real-or-render
npm install
```

---

## Running the Application

### Start the Backend Service

```bash
cd real-or-render
source venv/bin/activate
uvicorn api_for_mini_project:app --host 0.0.0.0 --port 8000 --reload
```

The backend documentation will be accessible at `http://localhost:8000/docs`.

### Start the Frontend Service

```bash
cd real-or-render
npm run dev
```

Open your browser and navigate to `http://localhost:3000`.

---

## API Endpoints

### POST `/predict_image`
Upload an image to detect faces and receive classification results.

- **Request Form Data**:
  - `file`: Image file (JPG, PNG, WebP)
- **Response Format**:
  ```json
  {
    "prediction": "Fake",
    "probability": 0.8842,
    "face_confidence": 0.9412,
    "box": [120, 85, 310, 290],
    "annotated_image": "<base64_encoded_image>",
    "explanation": "High likelihood of deepfake artifacts detected in facial region."
  }
  ```

### POST `/predict_video`
Upload a video file for temporal frame-level deepfake analysis.

- **Request Form Data**:
  - `file`: Video file (MP4, AVI, MOV)
- **Response Format**:
  ```json
  {
    "prediction": "Fake",
    "average_probability": 0.8231,
    "analyzed_frames": 45,
    "fake_frames": 38,
    "real_frames": 7,
    "frame_data": [ ... ]
  }
  ```

---

## Model Training and Evaluation

Training workflows are located in `real-or-render/Model_Creaton/`:

1. **Training (`deepfake_train.ipynb`)**:
   - Resizes input faces to 256x256 pixels.
   - Uses `MobileNetV2` (pre-trained feature extractor) with global average pooling, dense layers (128 units, ReLU), dropout (0.5), and sigmoid output.
   - Compiles with Adam optimizer (`lr=0.001`) and binary cross-entropy loss.
   - Exports the trained model as `project512.keras`.

2. **Testing and Metrics (`deefake_test.ipynb`)**:
   - Generates precision, recall, and F1-score classification reports.
   - Computes Precision-Recall (PR) curves and ROC analytics across test sets.

---

## Technical Stack

- **Frontend**: Next.js 15, React 19, TypeScript, Tailwind CSS, Lucide React, Radix UI, Framer Motion, Recharts
- **Backend**: FastAPI, Uvicorn, Python 3
- **Computer Vision & ML**: OpenCV (YuNet Face Detector), TensorFlow / Keras (MobileNetV2), NumPy, Scikit-learn, Pillow
- **Export Utilities**: html2pdf.js, jsPDF, pdf-lib
