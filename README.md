# 🧠 Alzheimer Disease Detection and Classification

A deep learning project for detecting and classifying Alzheimer's disease stages from brain MRI images using Convolutional Neural Networks (CNN). This repository contains the complete model training pipeline, evaluation scripts, and the trained model.

---

## 📌 Features

- Deep Learning-based MRI image classification
- Multi-class Alzheimer's stage prediction
- CNN model built using TensorFlow/Keras
- Image preprocessing and normalization
- Training and validation pipeline
- Model evaluation using confusion matrix and classification report
- Modular project structure for easy maintenance

---

## 🏷️ Disease Classes

The model classifies MRI images into the following four categories:

- Non Demented
- Very Mild Demented
- Mild Demented
- Moderate Demented

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 📂 Project Structure

```text
Alzheimer_Disease_Detection_And_Classfication
│
├── dataset/
│   ├── README.md
│   └── .gitkeep
│
├── models/
│   └── model.h5
│
├── training/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

This project uses the **Augmented Alzheimer MRI Dataset**.

Dataset Link:

https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset

After downloading the dataset, place it inside the `dataset` folder and update the dataset path in `training/data_loader.py` if required.

---

## 🧠 Model Architecture

The CNN architecture includes:

- Conv2D
- SeparableConv2D
- MaxPooling2D
- BatchNormalization
- Dropout
- Dense Layers
- Softmax Output Layer

**Optimizer:** Adam

**Loss Function:** Categorical Crossentropy

**Output Classes:** 4

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/Surya200241/Alzheimer_Disease_Detection_And_Classfication.git
```

Move into the project directory:

```bash
cd Alzheimer_Disease_Detection_And_Classfication
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
cd training
python train.py
```

The trained model will be saved inside the `models` directory.

---

## 📈 Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

---

## 📷 Visualizations

The training pipeline generates:

- Dataset Distribution
- Sample MRI Images
- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss
- Confusion Matrix

---

## 🚧 Future Work

The following features will be added in future updates:

- Flask REST API
- React Frontend
- Real-time MRI Prediction
- Web Dashboard
- Model Deployment
- Docker Support

---

## 👨‍💻 AuthorS

1) Surya Pratap Singh
2) Sanyam Upadhyay 
3) Adit Kumar Mishra

B.Tech Information Technology

GitHub: https://github.com/Surya200241

---

## ⭐ If you found this project useful, consider giving it a star!
