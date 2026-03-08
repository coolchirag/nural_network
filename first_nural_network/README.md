# House Price Prediction — Neural Network from Scratch

A fully-connected feedforward neural network implemented in **pure NumPy** (no ML frameworks) that predicts house prices from three input features: **location**, **size**, and **number of rooms**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Requirements](#2-requirements)
3. [How to Run](#3-how-to-run)
4. [Project Structure](#4-project-structure)
5. [Network Architecture](#5-network-architecture)
6. [Code Walkthrough — Execution Flow](#6-code-walkthrough--execution-flow)
   - [Step 1 — Data Generation](#step-1--data-generation)
   - [Step 2 — Normalisation](#step-2--normalisation)
   - [Step 3 — Activation Functions & Loss](#step-3--activation-functions--loss)
   - [Step 4 — Weight Initialisation](#step-4--weight-initialisation)
   - [Step 5 — Forward Pass](#step-5--forward-pass)
   - [Step 6 — Backward Pass (Backpropagation)](#step-6--backward-pass-backpropagation)
   - [Step 7 — Training Loop](#step-7--training-loop)
   - [Step 8 — Evaluation](#step-8--evaluation)
   - [Step 9 — Inference](#step-9--inference)
7. [Key Concepts Explained](#7-key-concepts-explained)
8. [Sample Output](#8-sample-output)
9. [Tuning the Network](#9-tuning-the-network)

---

## 1. Project Overview

| Item | Detail |
|---|---|
| **Goal** | Predict house price in USD |
| **Inputs** | `location` (1–5), `size_sqft` (500–5000), `num_rooms` (1–9) |
| **Output** | Estimated price in USD |
| **Method** | Feedforward neural network trained with mini-batch SGD |
| **Dependencies** | NumPy only |

The network learns a hidden price formula:

```
price = location × $50,000 + size × $100 + rooms × $20,000 + noise
```

---

## 2. Requirements

```
Python >= 3.8
numpy  >= 1.21
```

Install NumPy if not already present:

```bash
pip install numpy
```

---

## 3. How to Run

```bash
# Clone or navigate to the project folder
cd D:/dev/gen_ai/first_nural_network

# Run the script
python house_price_nn.py
```

You will see training progress logged every 200 epochs, followed by test metrics and three sample predictions.

**Expected runtime:** ~5–10 seconds on any modern CPU.

---

## 4. Project Structure

```
first_nural_network/
│
├── house_price_nn.py   ← main script (everything is in one file)
└── README.md           ← this file
```

The entire implementation is intentionally kept in a single file to make it easy to read top-to-bottom as a learning resource.

---

## 5. Network Architecture

```
Input Layer          Hidden Layer 1       Hidden Layer 2       Output Layer
  (3 neurons)          (16 neurons)         (8 neurons)          (1 neuron)

  location   ─┐
               ├──► [16 ReLU neurons] ──► [8 ReLU neurons] ──► [linear] ──► price
  size       ─┤
               │
  num_rooms  ─┘

  Activation:  none (raw input)    ReLU              ReLU          linear (no activation)
  Parameters:                    W1(3×16), b1(16)  W2(16×8), b2(8)  W3(8×1), b3(1)
```

**Total trainable parameters:**
- W1: 3×16 = 48 weights + 16 biases = **64**
- W2: 16×8 = 128 weights + 8 biases = **136**
- W3: 8×1  = 8 weights + 1 bias     = **9**
- **Total: 209 parameters**

**Why these choices?**

| Choice | Reason |
|---|---|
| ReLU activation | Computationally cheap; avoids vanishing gradient problem |
| Linear output | Regression task — output can be any positive real number |
| 2 hidden layers | Enough depth to capture non-linear feature interactions |
| 16 → 8 neurons | Gradually compresses information (feature extraction pattern) |

---

## 6. Code Walkthrough — Execution Flow

The script runs sequentially through 10 labelled sections. Here is what each does:

---

### Step 1 — Data Generation

```python
location  = np.random.randint(1, 6, N)        # 1=rural, 5=prime urban
size      = np.random.uniform(500, 5000, N)   # square feet
num_rooms = np.random.randint(1, 10, N)
price     = location*50000 + size*100 + num_rooms*20000 + noise
```

- Generates **500 synthetic houses** with random feature values.
- Price follows a known linear formula with Gaussian noise ($10k std).
- Noise simulates real-world market fluctuations the model cannot predict perfectly.

---

### Step 2 — Normalisation

```python
X = (X_raw - X_mean) / X_std    # z-score normalisation per feature
y = (y_raw - y_mean) / y_std
```

**Why it matters:**
- `size` ranges 500–5000, while `location` ranges 1–5.
- Without normalisation, gradients for `size` would dominate and training would be unstable.
- After normalisation, all features have **mean ≈ 0** and **std ≈ 1**.
- The stored `X_mean`, `X_std`, `y_mean`, `y_std` are reused at inference time.

**Train / Test Split:** 80% (400 samples) for training, 20% (100 samples) for testing.

---

### Step 3 — Activation Functions & Loss

| Function | Formula | Purpose |
|---|---|---|
| `relu(z)` | `max(0, z)` | Non-linearity in hidden layers |
| `relu_grad(z)` | `1 if z>0 else 0` | Gradient of ReLU for backprop |
| `mse(y_pred, y_true)` | `mean((pred - true)²)` | Training loss to minimise |

---

### Step 4 — Weight Initialisation

```python
W = np.random.randn(fan_in, fan_out) * sqrt(2 / fan_in)   # He init
b = np.zeros((1, fan_out))
```

**He initialisation** ensures that at the start of training:
- Neuron outputs have a consistent variance across layers.
- Gradients are neither too large (explode) nor too small (vanish).
- Biases start at zero — safe because weight randomness breaks symmetry.

Parameters are stored in a dict: `{"W1": ..., "b1": ..., "W2": ..., ...}`.

---

### Step 5 — Forward Pass

```
For each layer l = 1, 2, 3:
    Z[l] = A[l-1] @ W[l] + b[l]      ← linear transformation
    A[l] = relu(Z[l])                  ← non-linear activation (hidden layers)
    A[3] = Z[3]                        ← linear output (last layer only)
```

- `@` is NumPy's matrix multiplication operator.
- All intermediate `Z` and `A` values are saved in a `cache` dict.
- The cache is passed directly to the backward pass — avoids recomputation.

**Data shapes through the network (batch size = 64):**

```
Input  X:     (64, 3)
After W1:     (64, 16)
After W2:     (64, 8)
After W3:     (64, 1)   ← predicted price
```

---

### Step 6 — Backward Pass (Backpropagation)

The chain rule applied layer-by-layer in **reverse** order (L → 1):

```
Output layer (l = 3, linear):
    dZ[3] = dA[3] = 2 * (A[3] - y_true) / m

Hidden layers (l = 2, 1, with ReLU):
    dZ[l] = dA[l] * relu_grad(Z[l])      ← chain rule through activation

For every layer l:
    dW[l] = A[l-1].T @ dZ[l]             ← gradient w.r.t. weights
    db[l] = sum(dZ[l], axis=0)           ← gradient w.r.t. biases
    dA[l-1] = dZ[l] @ W[l].T            ← error to propagate further back
```

The computed gradients `dW` and `db` tell us: *"in which direction does the loss increase for each parameter?"* We step in the **opposite** direction.

---

### Step 7 — Training Loop

```
for each epoch (1 → 2000):
    shuffle training indices
    for each mini-batch of 64 samples:
        forward(batch) → prediction
        backward()     → gradients
        W -= lr * dW   ← gradient descent update
        b -= lr * db
    every 200 epochs: print training loss
```

**Mini-batch SGD advantages over full-batch:**
- Uses less memory per update.
- Gradient noise from small batches acts as regularisation.
- Converges faster in practice.

**Hyperparameters:**

| Parameter | Value | Description |
|---|---|---|
| `epochs` | 2000 | Full passes over training data |
| `lr` | 0.01 | Learning rate — step size for weight updates |
| `batch_size` | 64 | Samples per gradient update |

---

### Step 8 — Evaluation

After training, predictions on the 100 test samples are **de-normalised** back to USD:

```python
y_pred_real = y_pred_norm * y_std + y_mean
```

Two error metrics are reported:

| Metric | Formula | Meaning |
|---|---|---|
| **MAE** | mean(|pred − actual|) | Average dollar error |
| **RMSE** | sqrt(mean((pred − actual)²)) | Error sensitive to large mistakes |

Typical results after 2000 epochs:
- MAE  ≈ $10,000–$12,000
- RMSE ≈ $12,000–$14,000

---

### Step 9 — Inference

```python
def predict_price(location_score, size_sqft, rooms, params):
    x      = np.array([[location_score, size_sqft, rooms]])
    x_norm = (x - X_mean) / X_std       # MUST use training statistics
    y_norm = forward(x_norm, params)
    return y_norm * y_std + y_mean       # de-normalise to USD
```

> **Important:** Always normalise new inputs using the **training set's** mean and std — never recompute them on the new input alone.

---

## 7. Key Concepts Explained

### What is a Neural Network?
A neural network is a stack of matrix multiplications and non-linear functions. Each layer transforms its input into a new representation. With enough layers and neurons, the network can approximate any continuous function (Universal Approximation Theorem).

### What is Backpropagation?
Backpropagation is an efficient algorithm to compute how much each weight contributed to the prediction error. It applies the chain rule of calculus backward through the network, layer by layer, producing gradients that guide weight updates.

### What is Gradient Descent?
An optimisation algorithm that repeatedly nudges each weight in the direction that reduces the loss:
```
weight = weight - learning_rate × gradient
```
The learning rate controls the step size. Too large → overshooting; too small → slow convergence.

### Why ReLU?
- Simple: just `max(0, z)` — very fast to compute.
- Gradient is 1 for positive inputs, so gradients flow freely during backprop.
- Avoids the vanishing gradient problem that plagued older activations like sigmoid.

### Why Linear Output for Regression?
For classification we use softmax/sigmoid to bound output to [0,1]. For regression (predicting a real number like price) we leave the output unbounded — hence a plain linear transformation with no activation.

---

## 8. Sample Output

```
==================================================
Training Neural Network for House Price Prediction
==================================================
Epoch  200 | Train MSE (normalised): 0.007592
Epoch  400 | Train MSE (normalised): 0.005442
Epoch  600 | Train MSE (normalised): 0.004786
Epoch  800 | Train MSE (normalised): 0.004340
Epoch 1000 | Train MSE (normalised): 0.004065
Epoch 1200 | Train MSE (normalised): 0.003934
Epoch 1400 | Train MSE (normalised): 0.003792
Epoch 1600 | Train MSE (normalised): 0.003701
Epoch 1800 | Train MSE (normalised): 0.003622
Epoch 2000 | Train MSE (normalised): 0.003534

==================================================
Test Set Results
==================================================
MAE  : $10,321
RMSE : $12,215

==================================================
Sample Predictions
==================================================
Rural  | Small  | 2-room  -> Predicted Price: $168,305
Mid    | Medium | 4-room  -> Predicted Price: $435,358
Urban  | Large  | 8-room  -> Predicted Price: $852,472
```

The MSE decreases steadily — the network is learning. Predictions scale correctly across the feature space.

---

## 9. Tuning the Network

| What to change | Where in code | Effect |
|---|---|---|
| More neurons | `layer_dims = [3, 32, 16, 1]` | More capacity, but may overfit small data |
| Deeper network | `layer_dims = [3, 16, 8, 4, 1]` | Learns more complex patterns |
| Learning rate | `lr=0.01` in `train()` call | Higher → faster but unstable; lower → stable but slow |
| More epochs | `epochs=2000` in `train()` call | Lower loss, but more training time |
| Batch size | `batch_size=64` in `train()` call | Smaller → noisier gradients, sometimes better generalisation |
| Real data | Replace Section 1 with CSV loading | `np.loadtxt()` or `pandas.read_csv()` |
