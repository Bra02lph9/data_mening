# 🧬 Blood Cell Anomaly Detection using Machine Learning

## 📌 Project Overview

This project focuses on detecting **blood cell anomalies** using different Machine Learning models.  
We compare multiple algorithms to identify the most effective model for classifying cells as **normal or abnormal** based on biological and morphological features.

The goal is to build a complete ML pipeline including:
- Data preprocessing
- Feature engineering
- Model training
- Model evaluation
- Performance comparison

---

## 🧠 Problem Statement

Given a dataset of blood cell measurements, the task is to classify each cell as:

- `0` → Normal cell  
- `1` → Abnormal cell  

This is a **binary classification problem** in the medical domain.

---

## 📊 Dataset

- Total samples: ~5880
- Features: 30+ numerical and categorical attributes
- Target variable: `anomaly_label`

### Class distribution:
- Normal (0): 4000 samples  
- Abnormal (1): 1880 samples  

---

## ⚙️ Features Used

The dataset includes:

- Morphological features (size, circularity, eccentricity)
- Nuclear and cytoplasm measurements
- Color intensity (RGB)
- Blood test indicators (WBC, RBC, hemoglobin, etc.)
- Imaging metadata (microscope, staining, resolution)

---

## 🤖 Machine Learning Models

We compare the following models:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Linear Regression (converted to classification baseline)

---

## 🏗️ Project Structure

```text
blood-cell-ml-project/
│
├── data/
├── notebooks/
├── src/
│   ├── models/
│   ├── train.py
│   ├── evaluate.py
│   └── data_preprocessing.py
│
├── results/
├── reports/
├── requirements.txt
└── README.md