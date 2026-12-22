# Handwriting Guesser: Capstone Project

A computer vision project that looks at a handwritten digit (0 to 9) and guesses which number it is, with a confidence score and its top three guesses.

**Project type:** applied machine learning, multi-class image classification

## Results

| Model | Test accuracy |
|---|---|
| Logistic regression (baseline) | 92.45% |
| **Convolutional neural network** | **99.30%** |

Measured on the 10,000 MNIST test images. The neural network made 70 mistakes.

## How it works

1. Load MNIST, a dataset of 70,000 labeled images of handwritten digits.
2. Train a simple baseline model.
3. Train a convolutional neural network.
4. Compare both models on images they have never seen.
5. Study the mistakes.
6. Guess the digit in an image file.

## Run it

Open `Handwriting_Guesser_Capstone_Project.ipynb` in Google Colab and choose **Runtime > Run all**.

## Limitations

- Reads one digit at a time, not whole numbers.
- Always answers 0 to 9, even for a letter or a scribble.
- Accuracy on real photos has not been measured and will probably be lower.

## Tools

Python, TensorFlow/Keras, scikit-learn, NumPy, SciPy, Matplotlib, Pillowet.
