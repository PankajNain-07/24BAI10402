# CSA3007: Deep Learning Laboratory Manual

This repository contains trained Artificial Neural Network (ANN) models, evaluation plots, and experiment documentation for CSA3007 (Deep Learning).

### Experiment 1: Handwritten Digit Recognition Using ANN
* **Objective:** Develop an ANN model to recognize handwritten digits (0–9) using the MNIST dataset.
* **Architecture:**
  * **Input Layer:** Flat vector of size 784 (flattened 28x28 grayscale pixel inputs).
  * **Hidden Layers:**
    * Dense Layer (128 units, ReLU activation)
    * Dense Layer (64 units, ReLU activation)
  * **Output Layer:** Dense Layer (10 units representing classes 0–9, Softmax activation).
* **Loss Function:** Categorical Cross-Entropy.
* **Evaluation Visualizations:** `plots/experiment1_mnist_predictions.png`

![MNIST Predictions](plots/experiment1_mnist_predictions.png)
