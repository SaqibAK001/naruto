import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 7, 11, 15, 19]
FINGER_MCPS = [2, 6, 10, 14, 18]

ANGLE_TRIPLETS = [
    (1, 2, 3), (2, 3, 4),
    (5, 6, 7), (6, 7, 8),
    (9, 10, 11), (10, 11, 12),
    (13, 14, 15), (14, 15, 16),
    (17, 18, 19), (18, 19, 20),
    (5, 0, 17),
    (5, 0, 9),
    (9, 0, 13),
    (13, 0, 17),
    (4, 0, 8),
    (4, 0, 12),
    (4, 0, 16),
    (4, 0, 20),
    (4, 2, 0),
    (8, 6, 0),
    (12, 10, 0),
    (16, 14, 0),
    (20, 18, 0),
]


def angle_between(a, b, c):
    ba = a - b
    bc = c - b

    n_ba = np.linalg.norm(ba)
    n_bc = np.linalg.norm(bc)

    if n_ba < 1e-6 or n_bc < 1e-6:
        return 0.0

    cos_a = np.clip(
        np.dot(ba, bc) / (n_ba * n_bc),
        -1.0,
        1.0
    )

    return np.degrees(np.arccos(cos_a))


def extract_landmarks(image):

    print("IMAGE SHAPE:", image.shape)

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    if not results.multi_hand_landmarks:
        print("NO HAND DETECTED")
        return None

    print("HAND DETECTED")

    hand = results.multi_hand_landmarks[0]

    lms = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand.landmark
        ],
        dtype=np.float32
    )

    wrist = lms[0]

    xy_range = (
        lms[:, :2].max(axis=0)
        - lms[:, :2].min(axis=0)
    )

    scale = np.linalg.norm(xy_range) + 1e-6

    features = []

    # Group 1: normalized offsets (63)
    offsets = (lms - wrist) / scale
    features.extend(
        offsets.flatten().tolist()
    )

    # Group 2: pairwise distances (210)
    for i in range(21):
        for j in range(i + 1, 21):
            features.append(
                np.linalg.norm(
                    lms[i] - lms[j]
                ) / scale
            )

    # Group 3: angles (23)
    for a, b, c in ANGLE_TRIPLETS:
        features.append(
            angle_between(
                lms[a],
                lms[b],
                lms[c]
            ) / 180.0
        )

    # Group 4: curl ratios (5)
    for tip, mcp in zip(
        FINGER_TIPS,
        FINGER_MCPS
    ):
        tip_d = np.linalg.norm(
            lms[tip] - wrist
        )

        mcp_d = (
            np.linalg.norm(
                lms[mcp] - wrist
            ) + 1e-6
        )

        features.append(
            tip_d / mcp_d
        )

    # Group 5: extension flags (5)
    for tip, pip in zip(
        FINGER_TIPS,
        FINGER_PIPS
    ):
        features.append(
            1.0
            if lms[tip][1] < lms[pip][1]
            else 0.0
        )

    # Group 6: finger spread (4)
    for i in range(
        len(FINGER_TIPS) - 1
    ):
        features.append(
            angle_between(
                lms[FINGER_TIPS[i]],
                wrist,
                lms[FINGER_TIPS[i + 1]]
            ) / 180.0
        )

    # Group 7: thumb pinch distances (4)
    thumb_tip = lms[4]

    for tip in FINGER_TIPS[1:]:
        features.append(
            np.linalg.norm(
                thumb_tip - lms[tip]
            ) / scale
        )

    # Group 8: palm normal (3)
    v1 = lms[5] - lms[0]
    v2 = lms[17] - lms[0]

    normal = np.cross(v1, v2)

    normal = normal / (
        np.linalg.norm(normal)
        + 1e-6
    )

    features.extend(
        normal.tolist()
    )

    # Group 9: fingertip ranks (5)
    tip_ys = [
        lms[t][1]
        for t in FINGER_TIPS
    ]

    ranks = (
        np.argsort(
            np.argsort(tip_ys)
        ).astype(float)
        / 4.0
    )

    features.extend(
        ranks.tolist()
    )

    print(
        "FEATURE COUNT:",
        len(features)
    )

    return {
        "features": np.array(
            features,
            dtype=np.float32
        ),
        "x": float(lms[9][0]),
        "y": float(lms[9][1])
    }