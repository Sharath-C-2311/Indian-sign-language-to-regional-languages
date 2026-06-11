"""
utils/features.py
─────────────────
All feature-engineering logic lives here so both the trainer
and the real-time recogniser use IDENTICAL transformations.
"""

import numpy as np


# ── Raw landmark → feature vector ────────────────────────────────────────────

def landmarks_to_features(landmarks_63: np.ndarray) -> np.ndarray:
    """
    Input : 1-D array of 63 floats  (21 landmarks × x,y,z, already normalised
            to wrist-origin & max-abs-scale-1 as done in collect_data.py)

    Output: 1-D feature vector of length 84
            • 63  raw normalised coordinates
            • 15  inter-finger-tip distances  (C(6,2) pairs among 5 tips + wrist)
             ──────
               78  total  →  but we also add 6 finger-curl angles  =  84

    Why extra features?
    ───────────────────
    Adding geometric descriptors (distances + angles) on top of raw coords
    gives the SVM / RF explicit discriminative cues that pure coordinates
    encode only implicitly.  In practice this eliminates the most common
    confusion pairs (e.g. "peace" vs "two", "ok" vs "three").
    """
    coords = landmarks_63.reshape(21, 3)      # (21, 3)

    # ── 1. inter-key-point distances ─────────────────────────────────────────
    # Key points: wrist(0), thumb-tip(4), index-tip(8), mid-tip(12),
    #             ring-tip(16), pinky-tip(20)
    key_idx = [0, 4, 8, 12, 16, 20]
    key_pts = coords[key_idx]                 # (6, 3)
    dists = []
    for i in range(len(key_pts)):
        for j in range(i + 1, len(key_pts)):
            d = np.linalg.norm(key_pts[i] - key_pts[j])
            dists.append(d)
    # len(dists) == 15

    # ── 2. finger-curl angles ─────────────────────────────────────────────────
    # For each finger: angle at the middle joint (MCP → PIP → DIP)
    # Finger landmark triplets:  [MCP, PIP, DIP]
    finger_triplets = [
        (1,  2,  3 ),   # thumb
        (5,  6,  7 ),   # index
        (9,  10, 11),   # middle
        (13, 14, 15),   # ring
        (17, 18, 19),   # pinky
        (0,  5,  9 ),   # palm spread (bonus)
    ]
    curl_angles = []
    for a_idx, b_idx, c_idx in finger_triplets:
        a = coords[a_idx]
        b = coords[b_idx]
        c = coords[c_idx]
        ba = a - b
        bc = c - b
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        curl_angles.append(cos_angle)           # cos ∈ [-1, 1]
    # len(curl_angles) == 6

    feature_vector = np.concatenate([
        landmarks_63,                           # 63
        np.array(dists,       dtype=np.float32),# 15
        np.array(curl_angles, dtype=np.float32),# 6
    ])
    return feature_vector.astype(np.float32)    # 84-dim


# ── Batch helper (used by trainer) ───────────────────────────────────────────

def build_feature_matrix(raw_X: np.ndarray) -> np.ndarray:
    """Apply landmarks_to_features row-wise.  raw_X shape: (N, 63) → (N, 84)"""
    return np.vstack([landmarks_to_features(row) for row in raw_X])