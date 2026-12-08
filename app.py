import os
import requests
import numpy as np
import base64
import io
import matplotlib.pyplot as plt
from scipy.io import loadmat
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)
CORS(app)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
LUXURY_MODEL = "llama-3.3-70b-versatile"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORRECTED_PATH = os.path.join(BASE_DIR, "Indian_pines_corrected.mat")
GT_PATH = os.path.join(BASE_DIR, "Indian_pines_gt.mat")

# --- LEAN DATA PREP (The Speed Hack) ---
print("Bruh, I'm cleaning the data so Render doesn't die...")

def get_prepped_data():
    if not os.path.exists(CORRECTED_PATH):
        return None, None, {"status": "Offline", "error": "WTH? Dataset missing."}
    
    try:
        # Load, extract, and DELETE from RAM immediately after
        raw_data = loadmat(CORRECTED_PATH)['indian_pines_corrected']
        gt_data = loadmat(GT_PATH)['indian_pines_gt']
        
        # 1. RGB Reconstruction (Bands 29, 19, 9)
        rgb = raw_data[:, :, [29, 19, 9]].astype(float)
        rgb /= np.max(rgb)
        
        # 2. Spectral Signature for pixel (50, 50)
        sig = raw_data[50, 50, :].tolist()
        
        meta = {
            "dimensions": f"{raw_data.shape[0]}x{raw_data.shape[1]}",
            "bands": raw_data.shape[2],
            "classes": len(np.unique(gt_data)) - 1,
            "status": "Loaded & Slaying"
        }
        
        # Crucial: Free up RAM so Render stays fast
        del raw_data
        del gt_data
        return rgb, sig, meta
    except Exception as e:
        return None, None, {"status": "Error", "error": str(e)}

# These global variables stay tiny in memory
PREPPED_RGB, PREPPED_SIG, HSI_META = get_prepped_data()

@app.route('/')
def home():
    return "<h1>Professor Pookie is Online, Bruh!</h1><p>Ready for the research slay.</p>"

@app.route("/api/visualize/rgb", methods=["GET"])
def get_rgb_image():
    if PREPPED_RGB is None:
        return jsonify({"error": "No data, WTH?"}), 500
    try:
        plt.figure(figsize=(5, 5), facecolor='black')
        plt.imshow(PREPPED_RGB)
        plt.axis('off')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        return jsonify({"image": img_base64})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/visualize/spectral", methods=["GET"])
def get_spectral_graph():
    if PREPPED_SIG is None:
        return jsonify({"error": "No signature, Ig something went wrong."}), 500
    try:
        plt.style.use('dark_background')
        plt.figure(figsize=(10, 4))
        plt.plot(PREPPED_SIG, color='#d4af37', linewidth=2)
        plt.title("Spectral Signature: Pixel (50, 50)", color='#d4af37')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', transparent=True)
        buf.seek(0)
        graph_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        return jsonify({"graph": graph_base64})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

import traceback

@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    try:
        # Check 1: Key presence
        if not GROQ_API_KEY:
            return jsonify({
                "answer": "DEBUG ERROR: GROQ_API_KEY environment variable is None or empty on Render."
            }), 200

        user_input = request.json.get('question', '')
        
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY.strip()}",
            "Content-Type": "application/json"
        }

        meta = analyze_hsi_metadata()

        system_instructions = (
            f"You are Professor Pookie, PhD mentor for Indian Pines. "
            f"Dataset Status: {meta.get('bands', 'N/A')} bands of pure data. "
            "Tone: Academic Elite meets GenZ. You are highly technical but use words like 'slay', 'main character energy', and 'diva'. "
            "Keep responses very short and sweet, and intellectually stimulating. "
            "Call them 'Boss Babe' or 'Scholar Diva'. No yap, just facts and vibes."
        )

        payload = {
            "model": LUXURY_MODEL,
            "messages": [
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_input}
            ],
            "temperature": 0.5
        }

        # Check 2: Groq API call execution
        response = requests.post(GROQ_URL, headers=headers, json=payload, timeout=25)
        
        # If Groq returns any error (400, 401, 404, etc.), print its exact response
        if response.status_code == 200:
            answer = response.json()['choices'][0]['message']['content']
            return jsonify({"answer": answer, "metadata": meta}), 200
        else:
            return jsonify({
                "answer": f"DEBUG - Groq HTTP {response.status_code} Error: {response.text}"
            }), 200

    except requests.exceptions.Timeout:
        return jsonify({
            "answer": "DEBUG ERROR: Request to Groq timed out after 25 seconds."
        }), 200
    except Exception as e:
        # Capture the exact line and traceback of any Python crash
        error_details = traceback.format_exc()
        return jsonify({
            "answer": f"DEBUG BACKEND CRASH:\n{str(e)}\n\nTraceback:\n{error_details}"
        }), 200
        
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
