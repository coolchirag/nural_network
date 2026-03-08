import os
import pickle
import numpy as np
from tensorflow import keras

# ─────────────────────────────────────────────
# Load model and preprocessors
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "house_price_model.keras")
PREP_PATH  = os.path.join(BASE_DIR, "preprocessors.pkl")

if not os.path.exists(MODEL_PATH) or not os.path.exists(PREP_PATH):
    print("ERROR: Model files not found. Run house_price_prediction.py first to train and save the model.")
    exit(1)

model = keras.models.load_model(MODEL_PATH)

with open(PREP_PATH, "rb") as f:
    prep = pickle.load(f)

scaler_X = prep["scaler_X"]
scaler_y = prep["scaler_y"]
le       = prep["label_encoder"]

VALID_LOCATIONS = list(le.classes_)   # ['rural', 'suburban', 'urban']

# ─────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────
def predict_price(location: str, house_size: float, num_of_rooms: int) -> float:
    loc_enc = le.transform([location])[0]
    sample  = np.array([[loc_enc, house_size, num_of_rooms]], dtype=float)
    sample  = scaler_X.transform(sample)
    pred    = model.predict(sample, verbose=0)
    return float(scaler_y.inverse_transform(pred)[0][0])

def get_float(prompt: str, min_val: float, max_val: float) -> float:
    while True:
        try:
            val = float(input(prompt))
            if min_val <= val <= max_val:
                return val
            print(f"  Please enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input. Please enter a number.")

def get_int(prompt: str, min_val: int, max_val: int) -> int:
    while True:
        try:
            val = int(input(prompt))
            if min_val <= val <= max_val:
                return val
            print(f"  Please enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input. Please enter a whole number.")

def get_location(prompt: str) -> str:
    opts = ", ".join(VALID_LOCATIONS)
    while True:
        val = input(prompt).strip().lower()
        if val in VALID_LOCATIONS:
            return val
        print(f"  Invalid location. Choose from: {opts}")

# ─────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────
print("=" * 45)
print("   House Price Predictor")
print("=" * 45)
print(f"Model loaded from: {MODEL_PATH}\n")

while True:
    print("Enter house details (or type 'quit' to exit):")

    # Location
    loc_opts = ", ".join(VALID_LOCATIONS)
    raw = input(f"  Location [{loc_opts}]: ").strip().lower()
    if raw == "quit":
        print("Goodbye!")
        break
    if raw not in VALID_LOCATIONS:
        print(f"  Invalid location. Choose from: {loc_opts}\n")
        continue

    house_size   = get_float("  House size (sq ft) [100 - 10000]: ", 100, 10000)
    num_of_rooms = get_int(  "  Number of rooms    [1 - 20]:       ", 1, 20)

    price = predict_price(raw, house_size, num_of_rooms)

    print("\n  +---------------------------------+")
    print(f"  | Predicted Price: ${price:>12,.0f} |")
    print("  +---------------------------------+\n")
