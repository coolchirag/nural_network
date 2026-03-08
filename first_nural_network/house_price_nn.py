import numpy as np

# =============================================================================
# HOUSE PRICE PREDICTION — Neural Network from Scratch (NumPy only)
#
# Inputs  : location (1–5), size_of_house (sq ft), number_of_rooms
# Output  : predicted house price in USD
# Network : 3 → 16 → 8 → 1  (fully-connected, ReLU hidden layers)
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Generate Synthetic Training Data
#
# Real datasets are expensive to get. We generate 500 fake houses whose prices
# follow a known formula so we can verify the network learns it correctly.
# ─────────────────────────────────────────────────────────────────────────────

np.random.seed(42)   # fix seed so results are reproducible across runs
N = 500              # total number of house samples

# --- Feature generation ---
# location   : integer score 1 (rural) to 5 (prime urban)
# size       : house area in square feet, uniformly between 500 and 5000
# num_rooms  : integer count of rooms, 1 to 9
location  = np.random.randint(1, 6, N)
size      = np.random.uniform(500, 5000, N)
num_rooms = np.random.randint(1, 10, N)

# --- Ground-truth price formula ---
# This is the hidden relationship the network must discover during training.
#   location   contributes $50,000 per score point
#   size       contributes $100 per sq ft
#   num_rooms  contributes $20,000 per room
#   noise      simulates real-world market unpredictability
noise = np.random.normal(0, 10_000, N)        # Gaussian noise, std = $10k
price = (location  * 50_000
         + size    * 100
         + num_rooms * 20_000
         + noise)

# --- Assemble feature matrix X and target vector y ---
# X_raw shape: (500, 3) — each row is one house [location, size, rooms]
# y_raw shape: (500, 1) — each row is the price for that house
X_raw = np.column_stack([location, size, num_rooms]).astype(float)
y_raw = price.reshape(-1, 1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Normalisation (Z-score / Standardisation)
#
# Raw features have very different scales:
#   location  : 1–5      (range of 4)
#   size      : 500–5000 (range of 4500)
#   num_rooms : 1–9      (range of 8)
#
# Without normalisation, large-scale features dominate gradient updates and
# training becomes slow / unstable.  We subtract the mean and divide by std
# so every feature has mean≈0 and std≈1.
#
# IMPORTANT: We compute mean/std on the FULL dataset here for simplicity.
# In production you should compute these only on the training set.
# ─────────────────────────────────────────────────────────────────────────────

X_mean, X_std = X_raw.mean(axis=0), X_raw.std(axis=0)  # per-feature statistics
y_mean, y_std = y_raw.mean(),        y_raw.std()         # single scalar stats for price

X = (X_raw - X_mean) / X_std   # normalised features:  shape (500, 3)
y = (y_raw - y_mean) / y_std   # normalised prices:    shape (500, 1)

# --- Train / test split (80 % train, 20 % test) ---
# We take the first 400 rows for training and the last 100 for testing.
# Because data was randomly generated, this simple slice is unbiased.
split   = int(0.8 * N)                          # split index = 400
X_train, X_test = X[:split], X[split:]          # (400,3) and (100,3)
y_train, y_test = y[:split], y[split:]          # (400,1) and (100,1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Activation Functions & Loss
# ─────────────────────────────────────────────────────────────────────────────

def relu(z):
    """
    Rectified Linear Unit: max(0, z).
    Used in hidden layers to introduce non-linearity so the network can learn
    complex, non-linear relationships between features and price.
    """
    return np.maximum(0, z)

def relu_grad(z):
    """
    Derivative of ReLU with respect to z.
    Returns 1 where z > 0, and 0 elsewhere.
    Used during backpropagation to pass gradients only through active neurons.
    """
    return (z > 0).astype(float)

def mse(y_pred, y_true):
    """
    Mean Squared Error loss: average of (predicted - actual)^2.
    This is our training objective — we minimise this value over epochs.
    Squaring penalises large errors more than small ones.
    """
    return np.mean((y_pred - y_true) ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Network Architecture  [3 → 16 → 8 → 1]
#
#   Input layer  (3 neurons)  : location, size, num_rooms
#   Hidden layer (16 neurons) : learns low-level feature combinations
#   Hidden layer (8 neurons)  : learns higher-level abstractions
#   Output layer (1 neuron)   : final price prediction (linear, no activation)
# ─────────────────────────────────────────────────────────────────────────────

layer_dims = [3, 16, 8, 1]   # list of neuron counts per layer (input → output)

def init_weights(dims):
    """
    Initialise all weight matrices W and bias vectors b for the network.

    He initialisation is used for weights:
        W ~ N(0, sqrt(2 / fan_in))
    This prevents vanishing/exploding gradients in deep ReLU networks by
    keeping the variance of activations roughly constant across layers.

    Biases are initialised to zero — this is safe because asymmetry is
    already provided by the random weight initialisation.

    Returns
    -------
    params : dict
        Keys are "W1", "b1", "W2", "b2", "W3", "b3"
        W{l} shape: (neurons_in_prev_layer, neurons_in_current_layer)
        b{l} shape: (1, neurons_in_current_layer)
    """
    params = {}
    for l in range(1, len(dims)):
        # He init: scale factor sqrt(2 / fan_in) keeps gradient flow healthy
        params[f"W{l}"] = np.random.randn(dims[l-1], dims[l]) * np.sqrt(2 / dims[l-1])
        params[f"b{l}"] = np.zeros((1, dims[l]))   # zeros are fine for biases
    return params


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Forward Pass
#
# Propagates input X through every layer to produce a prediction.
# At each layer: Z = A_prev @ W + b   (linear combination)
#                A = relu(Z)           (non-linear activation, hidden layers)
#                A = Z                 (linear, output layer — regression task)
#
# We store every Z and A in a `cache` dict so backward() can reuse them
# without recomputing.
# ─────────────────────────────────────────────────────────────────────────────

def forward(X, params):
    """
    Run a full forward pass through the network.

    Parameters
    ----------
    X      : ndarray, shape (m, 3)  — batch of normalised input features
    params : dict                   — weights and biases from init_weights()

    Returns
    -------
    y_pred : ndarray, shape (m, 1)  — raw network output (normalised price)
    cache  : dict                   — intermediate Z and A values for each layer
                                      (needed by backward pass)
    """
    cache = {"A0": X}           # store input as "activation of layer 0"
    L = len(layer_dims) - 1     # index of the last (output) layer

    for l in range(1, L + 1):
        # Linear step: weighted sum of previous layer's activations + bias
        Z = cache[f"A{l-1}"] @ params[f"W{l}"] + params[f"b{l}"]

        # Activation step: ReLU for hidden layers, identity for output layer
        # Using identity (linear) at output lets the network predict any real value
        A = relu(Z) if l < L else Z

        cache[f"Z{l}"] = Z   # save pre-activation (needed for backprop)
        cache[f"A{l}"] = A   # save post-activation (used as input to next layer)

    return cache[f"A{L}"], cache   # return final prediction + full cache


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Backward Pass (Backpropagation)
#
# Computes gradients of the MSE loss with respect to every W and b by
# applying the chain rule layer-by-layer in reverse order.
#
# Math recap (per layer l):
#   dLoss/dZ  = dLoss/dA * dA/dZ   (element-wise product with ReLU derivative)
#   dLoss/dW  = A_prev.T @ dZ       (gradient w.r.t. weights)
#   dLoss/db  = sum(dZ, over batch) (gradient w.r.t. biases)
#   dLoss/dA_prev = dZ @ W.T        (propagate error to previous layer)
# ─────────────────────────────────────────────────────────────────────────────

def backward(y_true, cache, params):
    """
    Compute gradients for all weights and biases via backpropagation.

    Parameters
    ----------
    y_true : ndarray, shape (m, 1)  — true normalised prices for the batch
    cache  : dict                   — intermediate values saved by forward()
    params : dict                   — current weights and biases

    Returns
    -------
    grads : dict
        Keys "W1","b1","W2","b2","W3","b3" — gradient of loss w.r.t. each param
    """
    grads = {}
    m = y_true.shape[0]         # batch size (used for averaging the gradient)
    L = len(layer_dims) - 1     # index of the output layer

    # --- Output layer gradient ---
    # d(MSE)/d(A_L) = 2*(A_L - y) / m
    # The factor 2 comes from differentiating (pred - true)^2
    dA = 2 * (cache[f"A{L}"] - y_true) / m

    # --- Iterate backward from output layer to first hidden layer ---
    for l in range(L, 0, -1):
        Z      = cache[f"Z{l}"]      # pre-activation saved during forward pass
        A_prev = cache[f"A{l-1}"]    # activations from the layer below

        # For the output layer: activation is linear, so dZ = dA (no extra term)
        # For hidden layers:    multiply by ReLU derivative (chain rule)
        dZ = dA if l == L else dA * relu_grad(Z)

        # Gradient w.r.t. weight matrix W{l}: outer product of inputs and error
        grads[f"W{l}"] = A_prev.T @ dZ

        # Gradient w.r.t. bias b{l}: sum dZ across the batch dimension
        grads[f"b{l}"] = dZ.sum(axis=0, keepdims=True)

        # Pass the error signal further back to the previous layer
        dA = dZ @ params[f"W{l}"].T

    return grads


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Training Loop (Mini-batch Stochastic Gradient Descent)
#
# Each epoch:
#   1. Shuffle the training data randomly (prevents ordering bias)
#   2. Split into mini-batches of `batch_size` samples
#   3. For each mini-batch: forward → backward → update weights
#   4. Every 200 epochs: compute and print loss on the full training set
# ─────────────────────────────────────────────────────────────────────────────

def train(X_train, y_train, epochs=2000, lr=0.01, batch_size=64):
    """
    Train the neural network using mini-batch SGD.

    Parameters
    ----------
    X_train    : ndarray, shape (400, 3)  — normalised training features
    y_train    : ndarray, shape (400, 1)  — normalised training prices
    epochs     : int   — number of full passes over the training set
    lr         : float — learning rate (step size for weight updates)
    batch_size : int   — number of samples per mini-batch

    Returns
    -------
    params  : dict               — trained weights and biases
    history : list of (epoch, loss) tuples — loss log every 200 epochs
    """
    params  = init_weights(layer_dims)  # randomly initialise all parameters
    history = []                        # will store (epoch, loss) checkpoints

    for epoch in range(1, epochs + 1):

        # Shuffle indices so each epoch sees data in a different order.
        # This prevents the network from memorising the sequence of samples.
        idx = np.random.permutation(X_train.shape[0])

        # --- Mini-batch loop ---
        for start in range(0, X_train.shape[0], batch_size):
            batch = idx[start : start + batch_size]   # random subset of indices
            Xb, yb = X_train[batch], y_train[batch]   # extract mini-batch

            # Forward: compute predictions for this mini-batch
            y_pred, cache = forward(Xb, params)

            # Backward: compute gradients of loss w.r.t. all parameters
            grads = backward(yb, cache, params)

            # Gradient descent update: move each parameter opposite to gradient
            # new_W = old_W - lr * dLoss/dW
            for l in range(1, len(layer_dims)):
                params[f"W{l}"] -= lr * grads[f"W{l}"]
                params[f"b{l}"] -= lr * grads[f"b{l}"]

        # --- Logging every 200 epochs ---
        # Run a full forward pass (no gradients needed) to measure training loss
        if epoch % 200 == 0:
            y_pred_all, _ = forward(X_train, params)
            loss = mse(y_pred_all, y_train)
            history.append((epoch, loss))
            print(f"Epoch {epoch:4d} | Train MSE (normalised): {loss:.6f}")

    return params, history


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Run Training
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 50)
print("Training Neural Network for House Price Prediction")
print("=" * 50)

# Train for 2000 epochs with learning rate 0.01 and mini-batch size of 64
params, history = train(X_train, y_train, epochs=2000, lr=0.01, batch_size=64)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — Evaluate on Test Set
#
# After training, we run the network on the 100 held-out test samples.
# Predictions are still in normalised scale, so we de-normalise them back to
# real dollar values before computing error metrics.
# ─────────────────────────────────────────────────────────────────────────────

# Forward pass on test data (network has never seen these during training)
y_pred_norm, _ = forward(X_test, params)

# De-normalise: reverse the z-score transform to get actual dollar values
# Formula: original_value = normalised_value * std + mean
y_pred_real = y_pred_norm * y_std + y_mean   # predicted prices in USD
y_test_real = y_test      * y_std + y_mean   # actual prices in USD

# MAE  — average absolute dollar error (easy to interpret)
# RMSE — penalises large errors more; useful to detect outlier mistakes
mae  = np.mean(np.abs(y_pred_real - y_test_real))
rmse = np.sqrt(np.mean((y_pred_real - y_test_real) ** 2))

print("\n" + "=" * 50)
print("Test Set Results")
print("=" * 50)
print(f"MAE  : ${mae:,.0f}")
print(f"RMSE : ${rmse:,.0f}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — Inference: Predict Price for a New House
#
# To predict a new house we must apply the SAME normalisation transform that
# was used during training (using the stored X_mean / X_std values).
# Then we de-normalise the output back to USD.
# ─────────────────────────────────────────────────────────────────────────────

def predict_price(location_score, size_sqft, rooms, params):
    """
    Predict the price of a single house.

    Parameters
    ----------
    location_score : int   — 1 (rural) to 5 (prime urban)
    size_sqft      : float — house area in square feet
    rooms          : int   — number of rooms
    params         : dict  — trained network weights (from train())

    Returns
    -------
    float — predicted house price in USD
    """
    # Build a (1, 3) feature array for this single house
    x = np.array([[location_score, size_sqft, rooms]], dtype=float)

    # Normalise using the TRAINING statistics (not new-sample statistics)
    # Using different stats would shift the input distribution and break predictions
    x_norm = (x - X_mean) / X_std

    # Run forward pass to get normalised prediction
    y_norm, _ = forward(x_norm, params)

    # De-normalise the output back to actual USD price
    return float((y_norm * y_std + y_mean).item())


print("\n" + "=" * 50)
print("Sample Predictions")
print("=" * 50)

# Three representative houses spanning the feature space
examples = [
    (1, 800,  2, "Rural  | Small  | 2-room "),
    (3, 2000, 4, "Mid    | Medium | 4-room "),
    (5, 4500, 8, "Urban  | Large  | 8-room "),
]

for loc, sz, rm, label in examples:
    price = predict_price(loc, sz, rm, params)
    print(f"{label} -> Predicted Price: ${price:,.0f}")
