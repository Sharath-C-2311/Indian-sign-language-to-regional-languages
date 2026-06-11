"""
============================================================
  STEP 3 — REAL-TIME GESTURE RECOGNITION
  Run after training is complete.

  Usage:
      python recognize.py
      python recognize.py --camera 1          # use a different camera index
      python recognize.py --threshold 0.6     # confidence threshold (0–1)
      python recognize.py --no-landmarks      # hide skeleton overlay

  Controls (while the window is open):
      Q / ESC  — quit
============================================================
"""

import os
import sys
import argparse
import collections
import time
import cv2
import mediapipe as mp
import numpy as np
import joblib

# project-local import
sys.path.insert(0, os.path.dirname(__file__))
from utils.features import landmarks_to_features

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "gesture_model.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def load_model():
    if not os.path.exists(MODEL_PATH):
        sys.exit(
            f"[ERROR] Trained model not found: {MODEL_PATH}\n"
            "        Run  python train_model.py  first."
        )
    bundle = joblib.load(MODEL_PATH)
    model  = bundle["model"]
    le     = bundle["label_encoder"]
    print(f"[INFO] Model loaded from {MODEL_PATH}")
    print(f"       Gesture classes : {list(le.classes_)}\n")
    return model, le


def extract_landmarks(hand_landmarks) -> np.ndarray:
    """
    Normalise 21 landmarks to wrist-origin + max-abs-scale-1,
    then flatten to a 63-dim array — identical to collect_data.py.
    """
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )                          # (21, 3)
    coords -= coords[0]        # translate: wrist → origin
    scale   = np.max(np.abs(coords))
    if scale > 1e-6:
        coords /= scale
    return coords.flatten()    # (63,)


def get_prediction(model, le, raw_63: np.ndarray):
    """
    Returns (label_str, confidence_float).

    Confidence is derived from the soft votes of the three sub-classifiers
    inside the VotingClassifier.  Each sub-classifier casts one vote;
    confidence = votes_for_winner / total_votes  (0.33, 0.67, or 1.00).
    """
    feat = landmarks_to_features(raw_63).reshape(1, -1)  # (1, 84)

    # Collect individual votes from each fitted estimator
    # model.estimators_ is a flat list of fitted estimators (not name-tuples)
    votes = []
    for estimator in model.estimators_:
        pred = estimator.predict(feat)[0]
        votes.append(pred)

    # Majority vote (same as VotingClassifier.predict)
    vote_count  = collections.Counter(votes)
    winner_idx  = vote_count.most_common(1)[0][0]
    confidence  = vote_count[winner_idx] / len(votes)
    label       = le.inverse_transform([winner_idx])[0]
    return label, confidence


def draw_hud(
    frame: np.ndarray,
    label: str,
    confidence: float,
    fps: float,
    threshold: float,
    show_conf: bool = True,
):
    h, w = frame.shape[:2]

    # ── semi-transparent banner at top ───────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # ── gesture label ────────────────────────────────────────────────────────
    if confidence >= threshold:
        bar_color  = (50, 220, 100)   # green  — confident
        text_color = (50, 255, 120)
    else:
        bar_color  = (30, 100, 220)   # blue   — below threshold
        text_color = (100, 160, 255)
        label      = f"{label}  (low conf)"

    cv2.putText(
        frame, label,
        (16, 52), cv2.FONT_HERSHEY_DUPLEX, 1.5, text_color, 2, cv2.LINE_AA,
    )

    # ── confidence bar ───────────────────────────────────────────────────────
    if show_conf:
        bar_x, bar_y, bar_w, bar_h = 16, 68, 220, 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (60, 60, 60), -1)
        filled = int(bar_w * confidence)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                      bar_color, -1)
        cv2.putText(
            frame, f"{confidence*100:.0f}%",
            (bar_x + bar_w + 8, bar_y + 11),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
        )

    # ── FPS counter ──────────────────────────────────────────────────────────
    cv2.putText(
        frame, f"FPS {fps:.1f}",
        (w - 110, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1, cv2.LINE_AA,
    )

    # ── quit hint ────────────────────────────────────────────────────────────
    cv2.putText(
        frame, "Q / ESC  quit",
        (w - 155, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
        (120, 120, 120), 1, cv2.LINE_AA,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

def run(camera_idx: int, threshold: float, show_landmarks: bool):
    model, le = load_model()

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera index {camera_idx}")

    # FPS smoothing
    fps_deque = collections.deque(maxlen=30)
    prev_time = time.time()

    # Prediction smoothing — majority-vote over last N frames
    SMOOTH_N     = 7
    pred_history = collections.deque(maxlen=SMOOTH_N)

    print("[INFO] Starting real-time recognition …  (press Q or ESC to quit)\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        model_complexity=1,               # 0 = fastest, 1 = balanced, 2 = most accurate
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Empty frame — retrying …")
                continue

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            # ── FPS ──────────────────────────────────────────────────────────
            now      = time.time()
            fps_deque.append(1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            fps       = float(np.mean(fps_deque))

            # ── Detection & Prediction ───────────────────────────────────────
            label, confidence = "No hand detected", 0.0

            if result.multi_hand_landmarks:
                hl = result.multi_hand_landmarks[0]

                # draw skeleton
                if show_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hl,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                raw_63              = extract_landmarks(hl)
                raw_label, raw_conf = get_prediction(model, le, raw_63)

                # temporal smoothing: append raw prediction, then majority-vote
                pred_history.append(raw_label)
                smooth_label = collections.Counter(pred_history).most_common(1)[0][0]

                label, confidence = smooth_label, raw_conf

            # ── Draw HUD ─────────────────────────────────────────────────────
            draw_hud(frame, label, confidence, fps, threshold, show_conf=True)
            cv2.imshow("Hand Gesture Recognition", frame)

            # ── Key handling ─────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):   # Q or ESC
                break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Exited.")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Real-time hand gesture recognition using trained model"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index (default: 0)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.55,
        help="Confidence threshold to accept a prediction (default: 0.55)",
    )
    parser.add_argument(
        "--no-landmarks", dest="no_landmarks", action="store_true",
        help="Hide the hand skeleton overlay",
    )
    args = parser.parse_args()
    run(
        camera_idx     = args.camera,
        threshold      = args.threshold,
        show_landmarks = not args.no_landmarks,
    )


if __name__ == "__main__":
    main()