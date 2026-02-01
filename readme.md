# Handwritten Digit Classification using TensorFlow (MNIST)

    This project implements a basic neural network to classify handwritten digits (0–9) using the MNIST dataset and TensorFlow/Keras. The model is trained on grayscale 28×28 images and evaluated using accuracy as the primary metric.

## What This Project Actually Does

    Loads the MNIST dataset from Keras

    Normalizes pixel values to [0, 1]

    Trains a fully connected neural network

    Evaluates classification accuracy

    Visualizes sample training and test images

## Dataset

    MNIST Handwritten Digits

    60,000 training images

    10,000 test images

    Image size: 28 × 28

    Labels: digits 0–9

## Code Workflow

    Load MNIST dataset

    Normalize pixel values

    Build Sequential model

    Compile model

    Train with validation split

    Visualize sample images

    Sample Visualization

## Results (Typical)

    Training Accuracy: ~98%

    Validation Accuracy: ~97%
