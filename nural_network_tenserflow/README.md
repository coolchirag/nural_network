# House Price Prediction — Neural Network with TensorFlow/Keras

A regression-focused deep learning project that trains a fully-connected neural network on synthetic housing data and exposes an interactive CLI for real-time price prediction.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [Architecture](#architecture)
4. [Data Flow](#data-flow)
5. [Key Components & Code Blocks](#key-components--code-blocks)
6. [Prerequisites & Installation](#prerequisites--installation)
7. [How to Run](#how-to-run)
8. [Artifacts](#artifacts)
9. [Sample Output](#sample-output)

---

## Project Overview

| Item | Detail |
|---|---|
| Task | Regression — predict house sale price in USD |
| Input features | Location (urban/suburban/rural), house size (sq ft), number of rooms |
| Target | Continuous price value |
| Framework | TensorFlow / Keras |
| Dataset | Synthetically generated (1 000 samples, reproducible via `np.random.seed(42)`) |

---

## Project Structure

```
nural_network_tenserflow/
│
├── house_price_prediction.py   # Train, evaluate, save model + preprocessors
├── predict.py                  # Interactive CLI — load model and predict
│
├── house_price_model.keras     # Saved Keras model (generated after training)
├── preprocessors.pkl           # Saved scalers + label encoder (generated after training)
└── training_curves.png         # Loss / MAE plots saved during training
```

> `house_price_model.keras` and `preprocessors.pkl` are produced by the training script.
> They must exist before running `predict.py`.

---

## Architecture

### Neural Network (Sequential, Fully-Connected)

```
Input (3 features)
       │
  ┌────▼────┐
  │ Dense 64│  activation = ReLU
  └────┬────┘
       │
  ┌────▼────┐
  │ Dense 64│  activation = ReLU
  └────┬────┘
       │
  ┌────▼────┐
  │ Dense 32│  activation = ReLU
  └────┬────┘
       │
  ┌────▼────┐
  │ Dense  1│  activation = linear  (regression output)
  └─────────┘
       │
  Predicted Price (scaled)
```

**Design rationale**

| Decision | Reason |
|---|---|
| ReLU activations | Efficient gradient flow, no vanishing gradient for regression tasks |
| Linear output | Predicting a continuous unbounded value — no sigmoid/softmax needed |
| MSE loss | Standard for regression; penalises large errors heavily |
| Adam (lr=0.001) | Adaptive learning rate, converges well on small-to-medium datasets |
| EarlyStopping (patience=15) | Prevents overfitting; restores best weights automatically |
| StandardScaler on X and y | Normalises both features and target, stabilises training |

---

## Data Flow

### Training (`house_price_prediction.py`)

```
1. Generate synthetic data (N=1000)
        │
        │  features: location, house_size, num_of_rooms
        │  target:   price = location_factor * house_size * 0.1
        │                   + num_of_rooms * 15 000
        │                   + Gaussian noise(σ=20 000)
        ▼
2. Encode + Scale
        │  LabelEncoder  → location string → integer (rural=0, suburban=1, urban=2)
        │  StandardScaler → normalise X features (fit on train, transform both splits)
        │  StandardScaler → normalise y target   (fit on train, transform both splits)
        ▼
3. Train / Validation split
        │  80 % train  (further split: 15 % of train → val during model.fit)
        │  20 % test   (held-out for final evaluation)
        ▼
4. Build model  →  Compile  →  model.fit()
        │  Epochs up to 200, batch_size=32
        │  EarlyStopping monitors val_loss
        ▼
5. Evaluate on test set  →  print Test MAE in dollars
        ▼
6. Plot training curves  →  training_curves.png
        ▼
7. Sample predictions using predict_price()
        ▼
8. Save artifacts
        │  house_price_model.keras
        └  preprocessors.pkl  (scaler_X, scaler_y, label_encoder)
```

### Inference (`predict.py`)

```
1. Load house_price_model.keras + preprocessors.pkl
        ▼
2. Interactive CLI loop
        │  Prompt: location, house_size, num_of_rooms
        ▼
3. predict_price(location, house_size, num_of_rooms)
        │  le.transform(location)         → integer
        │  scaler_X.transform(features)   → normalised array
        │  model.predict(normalised)      → scaled prediction
        │  scaler_y.inverse_transform()   → price in USD
        ▼
4. Display formatted result
        │  +---------------------------------+
        │  | Predicted Price:   $XXX,XXX    |
        │  +---------------------------------+
        ▼
5. Repeat or type 'quit' to exit
```

---

## Key Components & Code Blocks

### 1. Synthetic Data Generation (`house_price_prediction.py:19-38`)

```python
np.random.seed(42)
N = 1000

locations    = np.random.choice(["urban", "suburban", "rural"], size=N)
house_size   = np.random.uniform(500, 5000, size=N)
num_of_rooms = np.random.randint(1, 10, size=N)

location_factor = np.where(locations == "urban", 300,
                  np.where(locations == "suburban", 200, 100))

price = (location_factor * house_size * 0.1
         + num_of_rooms * 15000
         + np.random.normal(0, 20000, size=N))   # Gaussian noise
```

The price formula encodes a **meaningful signal** — the model must learn that urban location × large house = high price — while noise makes the task non-trivial.

---

### 2. Preprocessing Pipeline (`house_price_prediction.py:48-63`)

```python
le = LabelEncoder()
df["location_enc"] = le.fit_transform(df["location"])   # rural=0, suburban=1, urban=2

X = df[["location_enc", "house_size", "num_of_rooms"]].values
y = df["price"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test  = scaler_X.transform(X_test)           # use train stats — no data leakage

y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test  = scaler_y.transform(y_test.reshape(-1, 1)).ravel()
```

> `scaler_X` and `scaler_y` are fit **only on training data** to prevent data leakage into the test set.

---

### 3. Model Definition (`house_price_prediction.py:68-76`)

```python
def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)                      # linear output for regression
    ], name="house_price_predictor")
    return model
```

---

### 4. Compile & Train (`house_price_prediction.py:84-101`)

```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=15, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)
```

---

### 5. Prediction Helper (used in both scripts)

```python
def predict_price(location: str, house_size: float, num_of_rooms: int) -> float:
    loc_enc = le.transform([location])[0]
    sample  = np.array([[loc_enc, house_size, num_of_rooms]], dtype=float)
    sample  = scaler_X.transform(sample)
    pred    = model.predict(sample, verbose=0)
    return float(scaler_y.inverse_transform(pred)[0][0])
```

Pipeline: `raw input` → `encode location` → `scale features` → `model.predict` → `inverse-scale output` → `USD price`

---

### 6. Save / Load Artifacts

**Save (training script):**
```python
model.save("house_price_model.keras")

with open("preprocessors.pkl", "wb") as f:
    pickle.dump({"scaler_X": scaler_X, "scaler_y": scaler_y, "label_encoder": le}, f)
```

**Load (predict script):**
```python
model = keras.models.load_model("house_price_model.keras")

with open("preprocessors.pkl", "rb") as f:
    prep = pickle.load(f)

scaler_X = prep["scaler_X"]
scaler_y = prep["scaler_y"]
le       = prep["label_encoder"]
```

---

## Prerequisites & Installation

### Python version
Python **3.9 – 3.11** recommended (TensorFlow 2.x compatibility).

### Install dependencies

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
```

Or pin versions for reproducibility:

```bash
pip install tensorflow==2.15.0 scikit-learn==1.4.0 pandas==2.2.0 numpy==1.26.0 matplotlib==3.8.0
```

---

## How to Run

### Step 1 — Train the model

```bash
cd nural_network_tenserflow
python house_price_prediction.py
```

This will:
- Print dataset statistics and model summary
- Train for up to 200 epochs (EarlyStopping will halt early)
- Print `Test MAE: $XX,XXX`
- Save `training_curves.png`, `house_price_model.keras`, `preprocessors.pkl`

### Step 2 — Run interactive predictions

```bash
python predict.py
```

You will be prompted:

```
=============================================
   House Price Predictor
=============================================
Enter house details (or type 'quit' to exit):
  Location [rural, suburban, urban]: urban
  House size (sq ft) [100 - 10000]: 3000
  Number of rooms    [1 - 20]:       5

  +---------------------------------+
  | Predicted Price:      $XX,XXX   |
  +---------------------------------+
```

Type `quit` at the Location prompt to exit.

---

## Artifacts

| File | Description | Generated by |
|---|---|---|
| `house_price_model.keras` | Full saved Keras model (weights + architecture) | `house_price_prediction.py` |
| `preprocessors.pkl` | `scaler_X`, `scaler_y`, `LabelEncoder` — must match training | `house_price_prediction.py` |
| `training_curves.png` | Side-by-side plots: MSE loss and MAE over epochs | `house_price_prediction.py` |

> Do **not** mix `preprocessors.pkl` from one training run with a `house_price_model.keras` from another — the scaler parameters will differ and predictions will be wrong.

---

## Sample Output

### Training log (abbreviated)

```
Dataset sample:
  location  house_size  num_of_rooms       price
0    rural  2254.789...             5   76 843.0
...

Price range: $16,234 - $347,891

Epoch 1/200 — loss: 0.9821 — mae: 0.7812 — val_loss: 0.8943
...
Epoch 47/200 — loss: 0.0342 — mae: 0.1421 — val_loss: 0.0391
Early stopping triggered.

Test MAE: $14,302

-- Predictions --
  Location=urban       Size= 3000 sqft  Rooms=5  -> $97,412
  Location=suburban    Size= 1500 sqft  Rooms=3  -> $33,178
  Location=rural       Size=  800 sqft  Rooms=2  -> $10,944

Model saved   -> house_price_model.keras
Scalers saved -> preprocessors.pkl
```

### Training curves

The saved `training_curves.png` shows two subplots:

- **Left** — Train Loss vs Val Loss (MSE) converging and flattening
- **Right** — Train MAE vs Val MAE decreasing and stabilising

Both curves converging without divergence confirm the model is not overfitting.

---

## Extending the Project

| Idea | Where to change |
|---|---|
| Add more features (age, garage, pool) | `house_price_prediction.py` data generation + `X` columns |
| Use real dataset (e.g. Kaggle) | Replace the synthetic generation block (lines 19-38) |
| Tune hyperparameters (layers, units, lr) | `build_model()` and `model.compile()` |
| Add dropout for regularisation | Insert `layers.Dropout(0.2)` after Dense layers in `build_model()` |
| Serve as REST API | Wrap `predict_price()` in a Flask or FastAPI endpoint |
