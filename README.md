🧠 AI-Powered Skin Disease Detection System

An intelligent web-based application for multi-class skin disease classification using deep learning and explainable AI (Grad-CAM). The system assists early dermatological assessment by providing predictions, visual explanations, and automated diagnostic reports.

## Project Overview

This project is a Flask web app that classifies uploaded skin images into five configured categories. Its ResNet50-based model can generate a Grad-CAM heatmap alongside the prediction. Users can upload an image or capture one with a webcam, enter patient details, and download a PDF report.

## Skin Conditions Supported

- Acne and rosacea
- Eczema
- Melanoma / nevi and moles
- Hair loss / alopecia
- Psoriasis / lichen planus

## Key Features

- Image upload and webcam capture
- Five-class image classification with confidence score
- Grad-CAM visualization
- Optional patient information
- Downloadable PDF report

## Technology Stack

| Area | Technologies |
| --- | --- |
| User interface | HTML, CSS, JavaScript |
| Web server | Python, Flask |
| Machine learning | TensorFlow / Keras, ResNet50 |
| Image handling | NumPy, Pillow, OpenCV |
| Upload handling | Werkzeug |
| PDF reports | xhtml2pdf |
| WSGI server dependency | Gunicorn |

## Model Architecture

The model is a custom classification head on top of ImageNet-pretrained ResNet50:

- Input: 224 × 224 RGB image
- ResNet50 convolutional base with its original classification head removed
- Global average pooling
- Dense layer with 1,024 ReLU units
- Dropout rate 0.5
- Softmax output with five classes

## Dataset Description and Counts

The supplied `archive/` dataset contains 19,559 JPEG/PNG skin-condition images organized into 23 diagnosis folders. It is split into `archive/train/` (15,557 images) and `archive/test/` (4,002 images). The class folder names provide the labels; the counts below were measured from the files currently in the project. The dataset is the Kaggle [Skin Diseases Image Dataset](https://www.kaggle.com/datasets/ismailpromus/skin-diseases-image-dataset) by ismailpromus, whose images are drawn from DermNet. Check the dataset page for its license and terms of use. The `archive/` folder is not included in this repository (it is listed in `.gitignore`); download the dataset from Kaggle and extract it to `archive/` to retrain.

| Class | Train | Test | Total |
| --- | ---: | ---: | ---: |
| Acne and Rosacea Photos | 840 | 312 | 1,152 |
| Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions | 1,149 | 288 | 1,437 |
| Atopic Dermatitis Photos | 489 | 123 | 612 |
| Bullous Disease Photos | 448 | 113 | 561 |
| Cellulitis Impetigo and other Bacterial Infections | 288 | 73 | 361 |
| Eczema Photos | 1,235 | 309 | 1,544 |
| Exanthems and Drug Eruptions | 404 | 101 | 505 |
| Hair Loss Photos Alopecia and other Hair Diseases | 239 | 60 | 299 |
| Herpes HPV and other STDs Photos | 405 | 102 | 507 |
| Light Diseases and Disorders of Pigmentation | 568 | 143 | 711 |
| Lupus and other Connective Tissue diseases | 420 | 105 | 525 |
| Melanoma Skin Cancer Nevi and Moles | 463 | 116 | 579 |
| Nail Fungus and other Nail Disease | 1,040 | 261 | 1,301 |
| Poison Ivy Photos and other Contact Dermatitis | 260 | 65 | 325 |
| Psoriasis pictures Lichen Planus and related diseases | 1,405 | 352 | 1,757 |
| Scabies Lyme Disease and other Infestations and Bites | 431 | 108 | 539 |
| Seborrheic Keratoses and other Benign Tumors | 1,371 | 343 | 1,714 |
| Systemic Disease | 606 | 152 | 758 |
| Tinea Ringworm Candidiasis and other Fungal Infections | 1,300 | 325 | 1,625 |
| Urticaria Hives | 212 | 53 | 265 |
| Vascular Tumors | 482 | 121 | 603 |
| Vasculitis Photos | 416 | 105 | 521 |
| Warts Molluscum and other Viral Infections | 1,086 | 272 | 1,358 |
| **Total (23 classes)** | **15,557** | **4,002** | **19,559** |

The trainer selects only five folders: Acne and Rosacea Photos, Eczema Photos, Melanoma Skin Cancer Nevi and Moles, Hair Loss Photos Alopecia and other Hair Diseases, and Psoriasis pictures Lichen Planus and related diseases. Those selected folders contain 4,182 training images and 1,149 validation images (5,331 total). The other 18 dataset classes are not model outputs.

**Validation note:** `train_model.py` uses the supplied `archive/test/` split as Keras validation data during both training phases. It is therefore not an untouched independent test set, and no trustworthy independent evaluation metrics are currently reported.

## Training Configuration

- Image size: 224 × 224
- Batch size: 32
- Training: up to 20 epochs with the ResNet50 base frozen, followed by up to 20 fine-tuning epochs
- Optimizer: Adam for the first phase; Adam with learning rate `1e-5` for fine-tuning
- Loss: categorical cross-entropy
- Augmentation: rotation, width/height shifts, shear, zoom, horizontal flip
- Callbacks: best-validation-accuracy checkpoint, early stopping (patience 10), and learning-rate reduction on validation-loss plateaus
- Model outputs: `models/best_model.h5` checkpoint and `models/final_model.h5` after the full training script completes

Reported accuracy, precision, recall, and F1 values are not included because they have not been independently verified for this model.

## Installation and Running

Run commands from the project root in PowerShell. Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current terminal only, then activate the environment:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

### Dataset layout

The trainer expects the dataset folders already supplied in `archive/train/` and `archive/test/`. It does not reorganize or copy images:

```text
archive/
├── train/
│   ├── Acne and Rosacea Photos/
│   ├── Eczema Photos/
│   ├── Melanoma Skin Cancer Nevi and Moles/
│   ├── Hair Loss Photos Alopecia and other Hair Diseases/
│   └── Psoriasis pictures Lichen Planus and related diseases/
└── test/
    ├── Acne and Rosacea Photos/
    ├── Eczema Photos/
    ├── Melanoma Skin Cancer Nevi and Moles/
    ├── Hair Loss Photos Alopecia and other Hair Diseases/
    └── Psoriasis pictures Lichen Planus and related diseases/
```

### Train

Training is a one-time step for a given set of model weights. Run this only when you need to create the model for the first time or intentionally retrain it; the trained checkpoint is saved as `models/best_model.h5` and remains available after the script exits.

```powershell
python train_model.py
```

Training downloads ResNet50 ImageNet weights on first use. It runs up to 20 frozen-base epochs and 20 fine-tuning epochs, with early stopping, over 4,182 training images and 1,149 validation images. As a rough, unbenchmarked planning estimate, allow about 2–8 hours on a GPU or 12–48+ hours on a CPU. Actual training hours depend on the processor/GPU, disk speed, TensorFlow setup, and early stopping.

### Run the web app

The app loads the existing `models/best_model.h5` when it starts; it does not train the model. Once training has completed successfully, use this command on later runs:

```powershell
python app.py
```

Open [http://localhost:7860](http://localhost:7860). The default port is 7860; the app also reads a `PORT` environment variable.

## Using the App

1. Choose **Upload an Image & Start Diagnosis**.
2. Enter name, age, and gender.
3. Upload a skin image or capture one with the webcam.
4. Review the predicted class, confidence score, and Grad-CAM visualization.
5. Download the generated PDF report if needed.

Uploads are limited to 16 MB. The report includes the entered patient details, prediction, confidence, original image, Grad-CAM image, and condition-specific guidance.

## Important Limitations

- This is an educational/demo project, not a medical diagnostic device. Predictions and confidence scores are not a diagnosis; consult a qualified healthcare professional.
- The model has five output classes and cannot identify the other 18 classes in the supplied archive, including normal skin.
- The provided test split is used for validation during training, so independent performance is unknown.
- Dataset class counts are imbalanced; results may vary by class and image quality.
- Webcam capture requires browser camera permission.

## Contributor

| Contributor |
| --- |
| Sadikshya Sharma |

