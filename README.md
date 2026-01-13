# Customer Churn Prediction
- End-to-end Machine Learning project to predict customer churn
using structured customer data, with EDA, model training, FastAPI inference, and Docker deployment.

# Overview
- Binary classification to predict customer churn
- Focus on business insights and production readiness

# Key Highlights
- performed EDA to identify churn drivers
- Built preprocessing pipeline using ColumnTransformer
- Trained and evaluated model using ROC-AUC
- Exposed predictions vai FastAPI REST API
- Dockerized application using python 3.11

# Tech Stack
- python 3.11
- Pandas, Numpy, Scikit-learn
- FastAPI, Uvicorn
- Docker

# Project Structure
|__app.py
|__Dockerfile
|__requirements.txt
|__notebooks/EDA.ipynb
|__artifacts/
|   |__model.pkl
|   |__preprocessor.pkl



# Notes
- Dataset shows moderate class imbalance
- SMOTE not used; ROC-AUC chosen for robust evaluation
- Tree-based models handled imbalance effectively

# Run with Docker
docker build -t churn-predictor .
docker run -p 8000:8000 churn predictor

# API Docs:
http://localhost:8000/docs


# Author
Ajit Rout
