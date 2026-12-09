# CSA3007: Deep Learning Laboratory Manual

This repository contains the trained Keras/TensorFlow Artificial Neural Network (ANN) models, prediction visualizations, and architectural documentation for 5 Deep Learning experiments.

---

## Directory Structure
```text
├── README.md
├── models/
│   ├── experiment1_mnist.keras
│   ├── experiment2_spam.keras
│   ├── experiment3_housing.keras
│   ├── experiment4_iris.keras
│   └── experiment5_cancer_reg.keras
└── plots/
    ├── experiment1_mnist_predictions.png
    ├── experiment2_spam_confusion_matrix.png
    ├── experiment3_housing_predictions.png
    └── experiment4_iris_predictions.png
```

---

## Detailed Experiment Reports

### Experiment 1: Handwritten Digit Recognition Using ANN
* **Objective:** Develop an ANN model to recognize handwritten digits (0–9) using the MNIST dataset.
* **Architecture:**
  * **Input Layer:** Flat vector of size 784 (flattened 28x28 grayscale pixel inputs).
  * **Hidden Layers:**
    * Dense Layer (128 units, ReLU activation)
    * Dense Layer (64 units, ReLU activation)
  * **Output Layer:** Dense Layer (10 units representing classes 0–9, Softmax activation).
* **Loss Function:** Categorical Cross-Entropy.
* **Evaluation Visualizations:** `plots/experiment1_mnist_predictions.png` showcases a grid displaying both correct predictions (green headers) and incorrect ones (red headers) to show the qualitative boundaries of classification failures.

![MNIST Predictions](plots/experiment1_mnist_predictions.png)

### Experiment 2: Email Spam Classification Using ANN
* **Objective:** Classify communication entries as spam or ham using the SMS Spam Collection dataset.
* **Methodology:** Preprocessed using a 3,000-feature TF-IDF Vectorizer with stop-word removal.
* **Architecture:**
  * **Input Layer:** Size 3000 TF-IDF features.
  * **Hidden Layers:** Dense Layer (64 units, ReLU) -> Dense Layer (32 units, ReLU).
  * **Output Layer:** Dense Layer (1 unit, Sigmoid activation for binary classification).
* **Loss Function:** Binary Cross-Entropy.
* **Evaluation Visualizations:** `plots/experiment2_spam_confusion_matrix.png` plots the confusion matrix mapping exact true versus predicted spam indicators.

![Spam Confusion Matrix](plots/experiment2_spam_confusion_matrix.png)

### Experiment 3: House Price Prediction Using ANN (Regression)
* **Objective:** Perform regression analysis to forecast housing valuation on the California Housing dataset.
* **Methodology:** Normalized using Standard Scaling to stabilize the backpropagation gradient updates.
* **Architecture:**
  * **Input Layer:** Size 8 (Dataset features).
  * **Hidden Layers:** Dense Layer (128 units, ReLU) -> Dense Layer (64 units, ReLU).
  * **Output Layer:** Dense Layer (1 unit, Linear activation for numerical output regression).
* **Optimizer:** Adam Optimizer (customized learning rate = 0.01).
* **Evaluation Visualizations:** `plots/experiment3_housing_predictions.png` features an actual-vs-predicted scatter plot. A red diagonal dashed line represents a perfect-fit reference pattern.

![Housing Predictions](plots/experiment3_housing_predictions.png)

### Experiment 4: Multiclass Flower Classification Using ANN
* **Objective:** Classify flowers into three distinct species (Setosa, Versicolor, Virginica) using the Iris dataset.
* **Architecture:**
  * **Input Layer:** Size 4 (Sepal/Petal lengths & widths).
  * **Hidden Layers:** Dense Layer (32 units, ReLU) -> Dense Layer (16 units, ReLU).
  * **Output Layer:** Dense Layer (3 units, Softmax activation representing class confidence probabilities).
* **Evaluation Visualizations:** `plots/experiment4_iris_predictions.png` graphs multi-class softmax probability predictions as distinct vertical bars to visualize confidence distributions.

![Iris Predictions](plots/experiment4_iris_predictions.png)

### Experiment 5: Hyperparameters and Architecture Study
* **Objective:** Analyze how hidden layer depth, learning rate tuning, and Dropout layers combat overfitting using the Breast Cancer Wisconsin dataset.
* **Tested Architectures:**
  * **Shallow Model:** 1 hidden layer, no Dropout, learning rate 0.001.
  * **Deep Overfitted Model:** 4 hidden layers, no Dropout, high learning rate (0.01).
  * **Regularized Model:** 4 hidden layers, 30% Dropout on each intermediate layer, optimized learning rate (0.001).
* **Summary:** Deep networks without regularization quickly exhibit diverging validation losses over epochs. Applying Dropout layers stabilizes training error, showcasing a model designed to generalize on unseen test data.
