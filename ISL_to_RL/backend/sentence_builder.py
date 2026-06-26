from flask import Flask, request, jsonify
from flask_cors import CORS

import re
from google import genai

app = Flask(__name__)
CORS(app)

# -------------------------------------------------------------------
# Gemini Setup
# -------------------------------------------------------------------

GEMINI_API_KEY = "AIzaSyAIB9kOLJakS02MWGSqJQSHSDjHmsOPFMY"

client = None

try:
    client = genai.Client(api_key=GEMINI_API_KEY)
    print("✅ Gemini initialized.")
except Exception as e:
    print("Gemini initialization failed:", e)

# -------------------------------------------------------------------
# Fallback Grammar Rules
# -------------------------------------------------------------------

QUESTION_WORDS = {"what", "who", "where", "when", "why", "how", "which"}

def fallback_sentence(words):
    if not words:
        return ""

    lower = [w.lower() for w in words]

    if len(words) == 1:
        return words[0].capitalize() + "."

    has_question = any(w in QUESTION_WORDS for w in lower)

    sentence = " ".join(
        w.capitalize() if i == 0 else w
        for i, w in enumerate(words)
    )

    if has_question:
        return sentence.rstrip(".?!") + "?"
    else:
        return sentence.rstrip(".?!") + "."


# -------------------------------------------------------------------
# Route
# -------------------------------------------------------------------

@app.route("/build-sentence", methods=["POST"])
def build_sentence():

    try:
        data = request.get_json(force=True)

        gestures = data.get("gestures", [])

        if not gestures:
            return jsonify({"error": "No gestures provided"}), 400

        # ---------------- Gemini ----------------

        if client:

            cleaned = list(dict.fromkeys(gestures))  # Remove consecutive duplicates while preserving order

            prompt = f"""
            You are an expert AI for Sign Language to English translation.

            The gesture recognition system is noisy:
            - It may repeat the same word multiple times.
            - It may miss words.
            - It may incorrectly detect a nearby gesture.
            - Some detected words may be fillers or accidental.

            Detected gesture sequence:
            {cleaned}

            Your job is to infer the MOST LIKELY sentence the signer intended.

            Rules:
            1. Ignore repeated words if they are obviously duplicates.
            2. Correct obvious recognition mistakes.
            3. Add missing helper words (is, am, are, do, does, the, a, my, your, etc.).
            4. If a detected word clearly doesn't fit the sentence, you may ignore it.
            5. Produce a fluent, grammatically correct English sentence.
            6. Preserve the intended meaning rather than the exact word order.
            7. Output ONLY the final sentence with no explanation.

            Examples:
            Input: ["what","your","name"]
            Output: What is your name?

            Input: ["yes","yes","name"]
            Output: What is your name?

            Input: ["me","want","water"]
            Output: I want water.

            Input: ["where","bathroom"]
            Output: Where is the bathroom?

            Input: ["help","please"]
            Output: Please help me.
            """

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )

            sentence = response.text.strip()

            sentence = re.sub(r"^[`\"']+|[`\"']+$", "", sentence)

            return jsonify({
                "sentence": sentence,
                "source": "gemini"
            })

        # ---------------- Fallback ----------------

        sentence = fallback_sentence(gestures)

        return jsonify({
            "sentence": sentence,
            "source": "fallback"
        })

    except Exception as e:

        gestures = request.get_json(force=True).get("gestures", [])

        sentence = fallback_sentence(gestures)

        return jsonify({
            "sentence": sentence,
            "source": "fallback",
            "warning": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True, port=5001)