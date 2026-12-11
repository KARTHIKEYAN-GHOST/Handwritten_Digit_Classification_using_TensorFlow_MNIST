# Handwritten Digit Classification using TensorFlow and MNIST

This project trains a basic neural network on the MNIST handwritten digit dataset. The model learns to classify grayscale images of handwritten digits into one of ten classes (`0` through `9`).

## Dataset

The script loads MNIST through `tensorflow.keras.datasets.mnist`. The dataset is downloaded by Keras if it is not already available locally. Each image is 28 × 28 pixels.

## Model and workflow

1. Load the MNIST training and test splits.
2. Normalize pixel values from the integer range to floating-point values between 0 and 1 by dividing by `255.0`.
3. Build a Keras `Sequential` model with:
   - A `Flatten` layer
   - A dense layer with 128 units and ReLU activation
   - A 10-unit output layer with softmax activation
4. Compile with Adam, sparse categorical cross-entropy, and accuracy.
5. Train for 20 epochs, reserving 10% of the training data for validation.
6. Display example images from the training and test arrays.

## Technology

- Python
- TensorFlow / Keras
- Matplotlib

## Run locally

```bash
git clone https://github.com/KARTHIKEYAN-GHOST/Handwritten_Digit_Classification_using_TensorFlow_MNIST.git
cd Handwritten_Digit_Classification_using_TensorFlow_MNIST

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install tensorflow matplotlib
python hand_written_classification.py
```

Use a Python version supported by the TensorFlow version installed on your operating system.

## Important shape check

The MNIST arrays loaded by Keras have shape `(samples, 28, 28)`, while the current model declares an input shape of `(28, 28, 1)`. These shapes do not match as written. Before training, either change the `Flatten` input shape to `(28, 28)` or add a channel dimension to both image arrays (for example, `x_tr = x_tr[..., None]` and `x_te = x_te[..., None]`).

## Output

After the input shape is corrected, Keras prints training progress for each epoch. The script then displays example training and test images. It currently does not print final test accuracy, generate predictions for selected images, or save the trained model.

## Possible next steps

Evaluate the model with `model.evaluate(x_te, y_te)`, add a prediction example, and save the model with `model.save(...)` if it needs to be reused.
