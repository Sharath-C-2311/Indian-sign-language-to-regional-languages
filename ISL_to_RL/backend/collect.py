"""
============================================================
  STEP 1 — DATA COLLECTION
  Run this script once per gesture to build your dataset.

  Usage:
      python collect_data.py --gesture "thumbs_up" --samples 300
      python collect_data.py --gesture "peace"     --samples 300
      python collect_data.py --gesture "fist"      --samples 300
      ... repeat for every gesture class you want

  Controls (while the window is open):
      SPACE  — start / pause recording
      Q      — quit and save
============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import argparse
import time

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_CSV = os.path.join(DATA_DIR, "landmarks.csv")
os.makedirs(DATA_DIR, exist_ok=True)


def extract_landmarks(hand_landmarks) -> list[float]:
    """
    Returns 63 normalised floats (21 landmarks × x,y,z).

    Normalisation strategy
    ──────────────────────
    • Translate so wrist (landmark 0) is the origin.
    • Scale so the max absolute coordinate across all 21 points is 1.0.

    This makes features invariant to hand position and size in the frame,
    which is the single most important step for avoiding class confusion.
    """
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )                                     # shape (21, 3)

    # translate to wrist origin
    coords -= coords[0]

    # scale to [-1, 1]
    scale = np.max(np.abs(coords))
    if scale > 1e-6:
        coords /= scale

    return coords.flatten().tolist()      # 63 values


def record_gesture(gesture_name: str, num_samples: int):
    # ── open / create CSV with header ────────────────────────────────────────
    write_header = not os.path.exists(DATA_CSV)
    csv_file = open(DATA_CSV, "a", newline="")
    writer   = csv.writer(csv_file)
    if write_header:
        header = ["label"] + [f"f{i}" for i in range(63)]
        writer.writerow(header)

    cap       = cv2.VideoCapture(0)
    recording = False
    count     = 0

    print(f"\n[INFO] Collecting '{gesture_name}' — target {num_samples} samples")
    print("       Press SPACE to start/pause  |  Q to quit\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                hl = result.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame, hl,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                if recording:
                    row = [gesture_name] + extract_landmarks(hl)
                    writer.writerow(row)
                    count += 1

            # ── HUD ──────────────────────────────────────────────────────────
            status = "● REC" if recording else "■ PAUSED"
            color  = (0, 0, 220) if recording else (0, 180, 255)
            cv2.putText(frame, f"{status}  [{count}/{num_samples}]",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(frame, f"Gesture: {gesture_name}",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Data Collection — Hand Gesture", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
                time.sleep(0.3)          # debounce
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    csv_file.close()
    print(f"[DONE] Saved {count} samples for '{gesture_name}'  →  {DATA_CSV}")


def main():
    parser = argparse.ArgumentParser(description="Collect hand gesture landmark data")
    parser.add_argument("--gesture", required=True,
                        help="Name of the gesture class (e.g. thumbs_up)")
    parser.add_argument("--samples", type=int, default=300,
                        help="Number of samples to collect (default: 300)")
    args = parser.parse_args()
    record_gesture(args.gesture, args.samples)


if __name__ == "__main__":
    main()