# Fashion MNIST CNN Classification using Keras

## Overview
This project implements a Convolutional Neural Network (CNN) using Keras to classify the Fashion MNIST dataset. 
The dataset includes 70,000 grayscale images across 10 clothing categories.

## Steps
1. Load and preprocess dataset
2. Build and train CNN (6 layers)
3. Evaluate model performance
4. Predict for 2 test images
5. Save trained model as `fashion_cnn_model.h5`

## CNN Architecture
1. Conv2D (32 filters, 3x3, ReLU)
2. MaxPooling2D (2x2)
3. Conv2D (64 filters, 3x3, ReLU)
4. MaxPooling2D (2x2)
5. Flatten
6. Dense (128 neurons, ReLU)
7. Output Dense (10 classes, softmax)

## Requirements
- Python 3.8+
- TensorFlow / Keras
- NumPy
- Matplotlib

Install dependencies:
```bash
pip install tensorflow numpy matplotlib
```

## Run the script
```bash
python3.9 ./fashion_prediction_model.py
```

## Results
- Accuracy: ~90% (varies slightly per run)
- Two prediction images are displayed with predicted vs actual labels

## Author
Kayode Ogunyemi  
Junior Machine Learning Researcher — Microsoft AI
