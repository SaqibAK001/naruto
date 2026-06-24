import os
import cv2
import joblib
import numpy as np
import mediapipe as mp

from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost not found — install with: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("lightgbm not found — install with: pip install lightgbm")

# =========================
# CONFIG
# =========================

DATASET_PATH = "train"
SAVE_DIR     = "../services/worker-1/model_weights"
MODEL_PATH   = os.path.join(SAVE_DIR, "model.pkl")

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

# =========================
# LANDMARK INDICES
# =========================

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 7, 11, 15, 19]
FINGER_MCPS = [2, 6, 10, 14, 18]
FINGER_CMCS = [1, 5, 9, 13, 17]

# (A, B, C) -> angle at B
ANGLE_TRIPLETS = [
    # Each finger: two joint angles
    (1, 2, 3),   (2, 3, 4),    # thumb
    (5, 6, 7),   (6, 7, 8),    # index
    (9, 10, 11), (10, 11, 12), # middle
    (13, 14, 15),(14, 15, 16), # ring
    (17, 18, 19),(18, 19, 20), # pinky
    # MCP-to-MCP spread across palm
    (5, 0, 17),
    # Finger splay (angle between adjacent base knuckles)
    (5, 0, 9), (9, 0, 13), (13, 0, 17),
    # Thumb vs each fingertip
    (4, 0, 8), (4, 0, 12), (4, 0, 16), (4, 0, 20),
    # Wrist-to-tip vs wrist-to-MCP
    (4, 2, 0), (8, 6, 0), (12, 10, 0), (16, 14, 0), (20, 18, 0),
]


def angle_between(a, b, c):
    """Angle in degrees at point b, formed by vectors b->a and b->c."""
    ba = a - b
    bc = c - b
    n_ba = np.linalg.norm(ba)
    n_bc = np.linalg.norm(bc)
    if n_ba < 1e-6 or n_bc < 1e-6:
        return 0.0
    cos_a = np.clip(np.dot(ba, bc) / (n_ba * n_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_a))


# =========================
# FEATURE EXTRACTION
# =========================

def extract_features(hand_landmarks):
    """
    318-dimensional scale-invariant feature vector.

    Group 1 — Normalized offsets (63):
        (x, y, z) of every landmark relative to wrist,
        divided by bounding-box diagonal so hand distance
        from camera does not matter.

    Group 2 — ALL pairwise distances (210):
        21 choose 2 = 210 Euclidean distances between every
        pair of landmarks, divided by the same scale factor.
        This captures inter-finger spread, finger interlocking,
        and global hand shape far better than only using key points.

    Group 3 — Joint angles (22):
        Angles at each joint triplet. Most discriminative
        feature for bent-vs-extended fingers and thumb position.

    Group 4 — Curl ratios (5):
        tip_distance / mcp_distance from wrist for each finger.
        Compact encoding of how curled each finger is.

    Group 5 — Finger extension flags (5):
        Binary: is fingertip higher (lower y) than its PIP joint?
        Explicit open/closed signal per finger.

    Group 6 — Inter-finger spread angles (4):
        Angle between adjacent fingertip pairs at the wrist.
        Encodes how spread apart neighboring fingers are.

    Group 7 — Thumb pinch distances (4):
        Distance from thumb tip to each of the other 4 fingertips.
        Critical for signs with thumb-finger contact.

    Group 8 — Palm normal vector (3):
        Cross product of two palm vectors — encodes palm
        orientation (facing camera vs sideways vs away).

    Group 9 — Fingertip height ranks (2):
        Rank of each fingertip by y-coordinate (which finger
        is highest). Helps with signs where one finger sticks up.
    """
    lms = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])  # (21, 3)

    wrist    = lms[0]
    xy_range = lms[:, :2].max(axis=0) - lms[:, :2].min(axis=0)
    scale    = np.linalg.norm(xy_range) + 1e-6

    # --- Group 1: Normalized offsets (63) ---
    offsets  = (lms - wrist) / scale
    features = offsets.flatten().tolist()

    # --- Group 2: ALL pairwise distances (210) ---
    for i in range(21):
        for j in range(i + 1, 21):
            features.append(np.linalg.norm(lms[i] - lms[j]) / scale)

    # --- Group 3: Joint angles (22) ---
    for (a, b, c) in ANGLE_TRIPLETS:
        features.append(angle_between(lms[a], lms[b], lms[c]) / 180.0)

    # --- Group 4: Curl ratios (5) ---
    for tip, mcp in zip(FINGER_TIPS, FINGER_MCPS):
        tip_d = np.linalg.norm(lms[tip] - wrist)
        mcp_d = np.linalg.norm(lms[mcp] - wrist) + 1e-6
        features.append(tip_d / mcp_d)

    # --- Group 5: Finger extension flags (5) ---
    # In image coords y increases downward, so lower y = higher on screen
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        features.append(1.0 if lms[tip][1] < lms[pip][1] else 0.0)

    # --- Group 6: Inter-finger spread angles (4) ---
    for i in range(len(FINGER_TIPS) - 1):
        features.append(
            angle_between(lms[FINGER_TIPS[i]], wrist, lms[FINGER_TIPS[i + 1]]) / 180.0
        )

    # --- Group 7: Thumb pinch distances (4) ---
    thumb_tip = lms[4]
    for tip in FINGER_TIPS[1:]:  # index, middle, ring, pinky tips
        features.append(np.linalg.norm(thumb_tip - lms[tip]) / scale)

    # --- Group 8: Palm normal vector (3) ---
    # Two vectors across the palm base
    v1 = lms[5]  - lms[0]   # wrist -> index MCP
    v2 = lms[17] - lms[0]   # wrist -> pinky MCP
    normal = np.cross(v1, v2)
    n_norm = np.linalg.norm(normal) + 1e-6
    features.extend((normal / n_norm).tolist())

    # --- Group 9: Fingertip height rank (encoded as 2 values) ---
    # Rank fingertips by y (ascending = higher on screen)
    tip_ys    = [lms[t][1] for t in FINGER_TIPS]
    ranks     = np.argsort(np.argsort(tip_ys)).astype(float) / 4.0  # normalize to [0,1]
    features.extend(ranks.tolist())  # 5 values — wait, let's keep it

    return features  # 63 + 210 + 22 + 5 + 5 + 4 + 4 + 3 + 5 = 321


# =========================
# AUGMENTATION
# =========================

def make_hand(arr):
    """Wrap a (21, 3) numpy array as a fake MediaPipe hand landmark object."""
    class _LM:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    class _Hand:
        def __init__(self, a): self.landmark = [_LM(*r) for r in a]
    return _Hand(arr)


def augment_landmarks(hand_landmarks):
    """
    Yield multiple augmented versions of the same hand.

    1. Original
    2. Horizontal flip (left-right mirror) — handles both hands
    3-6. Small in-plane rotations (±5°, ±10°) — handles slight
         wrist tilt variation between users
    """
    lms = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])

    yield hand_landmarks  # 1. original

    # 2. Horizontal flip
    flipped = lms.copy()
    flipped[:, 0] = 1.0 - lms[:, 0]
    yield make_hand(flipped)

    # 3-6. Small rotations around z-axis (in the image plane)
    cx, cy = lms[:, 0].mean(), lms[:, 1].mean()
    for deg in [-10, -5, 5, 10]:
        rad = np.radians(deg)
        cos_r, sin_r = np.cos(rad), np.sin(rad)
        rotated = lms.copy()
        dx = lms[:, 0] - cx
        dy = lms[:, 1] - cy
        rotated[:, 0] = cx + cos_r * dx - sin_r * dy
        rotated[:, 1] = cy + sin_r * dx + cos_r * dy
        yield make_hand(rotated)

    # 7. Flipped + rotations
    for deg in [-5, 5]:
        rad = np.radians(deg)
        cos_r, sin_r = np.cos(rad), np.sin(rad)
        rotated = flipped.copy()
        dx = flipped[:, 0] - cx
        dy = flipped[:, 1] - cy
        rotated[:, 0] = cx + cos_r * dx - sin_r * dy
        rotated[:, 1] = cy + sin_r * dx + cos_r * dy
        yield make_hand(rotated)


# =========================
# DATA COLLECTION
# =========================

X = []
y = []

total_images     = 0
processed_images = 0

print("\nLoading dataset...\n")

for label in sorted(os.listdir(DATASET_PATH)):

    folder = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(folder):
        continue

    print(f"Processing class: {label}")

    for image_name in os.listdir(folder):

        path = os.path.join(folder, image_name)
        total_images += 1

        image = cv2.imread(path)
        if image is None:
            continue

        rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if not result.multi_hand_landmarks:
            continue

        hand = result.multi_hand_landmarks[0]

        for aug_hand in augment_landmarks(hand):
            X.append(extract_features(aug_hand))
            y.append(label)

        processed_images += 1

print("\n====================")
print("Dataset Statistics")
print("====================")
print(f"Total Images       : {total_images}")
print(f"Hands Detected     : {processed_images}")
print(f"Samples (w/ aug)   : {len(X)}")
print(f"Features per sample: {len(X[0]) if X else 0}")
print(f"Classes Found      : {len(set(y))}")
print("====================\n")

if not X:
    raise Exception("No hand landmarks were extracted from the dataset.")

X = np.array(X, dtype=np.float32)
y = np.array(y)

# =========================
# TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# BUILD MODEL
# =========================
# Soft-voting ensemble of XGBoost + LightGBM + MLP.
# Each model sees the data differently; averaging their
# probability outputs produces better calibrated predictions
# and consistently beats any single model on landmark data.

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)

estimators = []

if HAS_XGB:
    xgb = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    estimators.append(("xgb", xgb))

if HAS_LGB:
    lgb = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    estimators.append(("lgb", lgb))

mlp = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128),
    activation="relu",
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
)
estimators.append(("mlp", mlp))

if len(estimators) >= 2:
    base_model = VotingClassifier(
        estimators=estimators,
        voting="soft",
        n_jobs=-1
    )
else:
    # Fallback if neither xgb nor lgb installed
    base_model = mlp

# Wrap in pipeline with scaler (MLP needs it; XGB/LGB tolerate it)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    base_model),
])

# =========================
# CROSS-VALIDATION
# =========================

print("Running 5-fold cross-validation...\n")

cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)

print(f"CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Per-fold:    {[f'{s:.4f}' for s in cv_scores]}\n")

# =========================
# FINAL TRAINING
# =========================

print("Training final model on full training set...\n")
model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================

predictions = model.predict(X_test)
accuracy    = accuracy_score(y_test, predictions)

print(f"Test Accuracy: {accuracy:.4f}\n")
print("Classification Report:\n")
print(classification_report(y_test, predictions))

# =========================
# SAVE
# =========================

os.makedirs(SAVE_DIR, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\n====================")
print("MODEL SAVED")
print("====================")
print(MODEL_PATH)
