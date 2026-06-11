from flask import Flask, request, jsonify
from flask_cors import CORS

import cv2
import mediapipe as mp
import numpy as np
import base64
import io
import tempfile
import joblib

from PIL import Image
from gtts import gTTS
from deep_translator import GoogleTranslator

from utils.features import landmarks_to_features

app = Flask(__name__)
CORS(app)

# Load model
bundle = joblib.load("models/gesture_model.pkl")
model = bundle["model"]
le = bundle["label_encoder"]

# MediaPipe
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.7
)


def extract_landmarks(hand_landmarks):

    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32
    )

    coords -= coords[0]

    scale = np.max(np.abs(coords))

    if scale > 1e-6:
        coords /= scale

    return coords.flatten()


@app.route("/predict", methods=["POST"])
def predict():

    try:

        image_data = request.json.get("image")
        lang = request.json.get("lang", "en")

        image_bytes = base64.b64decode(
            image_data.split(",")[1]
        )

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        frame = np.array(image)

        results = hands.process(frame)

        if not results.multi_hand_landmarks:
            return jsonify({
                "label": "No Hand Detected"
            })

        hand = results.multi_hand_landmarks[0]

        raw_63 = extract_landmarks(hand)

        features = landmarks_to_features(raw_63)

        pred = model.predict(
            features.reshape(1, -1)
        )[0]

        label = le.inverse_transform([pred])[0]

        # Translation
        translated = GoogleTranslator(
            source="auto",
            target=lang
        ).translate(label)

        # Speech generation
        tts = gTTS(
            text=translated,
            lang=lang
        )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp3"
        ) as fp:

            tts.save(fp.name)

            with open(fp.name, "rb") as audio_file:

                audio_base64 = base64.b64encode(
                    audio_file.read()
                ).decode("utf-8")
        print({
            "label": label,
            "translated": translated,
            "audio":
            f"data:audio/mpeg;base64,{audio_base64}"
        })
        return jsonify({
            "label": label,
            "translated": translated,
            "audio":
            f"data:audio/mpeg;base64,{audio_base64}"
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(
        port=5000,
        debug=True
    )