import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib
matplotlib.use("Agg")   # non-interactive backend - no window, just file output
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------
# 1. Generate synthetic dataset
# ---------------------------------------------
np.random.seed(42)
N = 1000

locations    = np.random.choice(["urban", "suburban", "rural"], size=N)
house_size   = np.random.uniform(500, 5000, size=N)     # sq ft
num_of_rooms = np.random.randint(1, 10, size=N)

# Base price logic (so the network has a real signal to learn)
location_factor = np.where(locations == "urban", 300,
                  np.where(locations == "suburban", 200, 100))

price = (location_factor * house_size * 0.1
         + num_of_rooms * 15000
         + np.random.normal(0, 20000, size=N))           # noise

df = pd.DataFrame({
    "location":     locations,
    "house_size":   house_size,
    "num_of_rooms": num_of_rooms,
    "price":        price
})

print("Dataset sample:")
print(df.head())
print(f"\nPrice range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")

# ---------------------------------------------
# 2. Preprocessing
# ---------------------------------------------
le = LabelEncoder()
df["location_enc"] = le.fit_transform(df["location"])   # urban=2, suburban=1, rural=0

X = df[["location_enc", "house_size", "num_of_rooms"]].values
y = df["price"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test  = scaler_X.transform(X_test)

y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test  = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

# ---------------------------------------------
# 3. Build the Neural Network
# ---------------------------------------------
def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)                         # linear output for regression
    ], name="house_price_predictor")
    return model

model = build_model(X_train.shape[1])
model.summary()

# ---------------------------------------------
# 4. Compile & Train
# ---------------------------------------------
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

# ---------------------------------------------
# 5. Evaluate
# ---------------------------------------------
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

mae_dollars = scaler_y.scale_[0] * test_mae
print(f"\nTest MAE: ${mae_dollars:,.0f}")

# ---------------------------------------------
# 6. Plot training curves
# ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["loss"],     label="Train Loss")
axes[0].plot(history.history["val_loss"], label="Val Loss")
axes[0].set_title("Loss (MSE)")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["mae"],     label="Train MAE")
axes[1].plot(history.history["val_mae"], label="Val MAE")
axes[1].set_title("Mean Absolute Error")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_curves.png"), dpi=120)
print("Training curves saved -> training_curves.png")

# ---------------------------------------------
# 7. Predict on sample inputs
# ---------------------------------------------
def predict_price(location: str, house_size: float, num_of_rooms: int) -> float:
    loc_enc = le.transform([location])[0]
    sample  = np.array([[loc_enc, house_size, num_of_rooms]], dtype=float)
    sample  = scaler_X.transform(sample)
    pred    = model.predict(sample, verbose=0)
    return float(scaler_y.inverse_transform(pred)[0][0])

examples = [
    ("urban",    3000, 5),
    ("suburban", 1500, 3),
    ("rural",     800, 2),
]

print("\n-- Predictions --")
for loc, size, rooms in examples:
    price_pred = predict_price(loc, size, rooms)
    print(f"  Location={loc:10s}  Size={size:5} sqft  Rooms={rooms}  -> ${price_pred:,.0f}")

# ---------------------------------------------
# 8. Save model and preprocessors
# ---------------------------------------------
model.save(os.path.join(MODEL_DIR, "house_price_model.keras"))

with open(os.path.join(MODEL_DIR, "preprocessors.pkl"), "wb") as f:
    pickle.dump({"scaler_X": scaler_X, "scaler_y": scaler_y, "label_encoder": le}, f)

print("\nModel saved   -> house_price_model.keras")
print("Scalers saved -> preprocessors.pkl")
