from flask import Flask, render_template, Response, jsonify
import cv2
from deepface import DeepFace
from collections import deque
import time

app = Flask(__name__)
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

session_start = time.time()

current_state = {
    "emotion": "neutral",
    "confidence": 82.0,
    "scores": {
        "happy": 12.0,
        "sad": 4.0,
        "angry": 3.0,
        "surprise": 5.0,
        "fear": 4.0,
        "neutral": 72.0
    },
    "face_detected": False,
    "fps": 24.0
}

emotion_history = deque(maxlen=80)
emotion_counts = {
    "happy": 0,
    "sad": 0,
    "angry": 0,
    "surprise": 0,
    "fear": 0,
    "neutral": 0
}

mental_care_tips = {
    "happy": {
        "emoji": "😄",
        "title": "Radiant & Joyful",
        "badge": "ELEVATED POSITIVITY",
        "advice": "Your facial expression radiates genuine warmth and optimism. Anchor this positive state—channel it into creative flow or share encouragement with someone close.",
        "accent": "#10b981",
        "glow": "rgba(16, 185, 129, 0.30)",
        "prompt": "What specific moment or thought sparked this smile right now?",
        "action": "Log a quick gratitude highlight in the Mindful Journal.",
        "affirmation": "I allow myself to fully experience and savor positive moments."
    },
    "sad": {
        "emoji": "😢",
        "title": "Reflective or Low",
        "badge": "COMPASSIONATE CARE",
        "advice": "Emotional heaviness is a signal for gentleness, not judgment. Step back from intense tasks, hydrate, soften your posture, and allow a quiet 5-minute reset.",
        "accent": "#38bdf8",
        "glow": "rgba(56, 189, 248, 0.30)",
        "prompt": "What is one gentle comfort that could lighten your load by 10% today?",
        "action": "Activate the 4-4-4 Breathwork Studio or Soundscape Mixer.",
        "affirmation": "It is okay to slow down; my feelings are valid and temporary."
    },
    "angry": {
        "emoji": "😡",
        "title": "Tense or Frustrated",
        "badge": "NEURAL COOL-DOWN",
        "advice": "Micro-tension is concentrated around your brow and jawline. Unclench your jaw, drop your shoulders away from your ears, and take three slow exhales.",
        "accent": "#f43f5e",
        "glow": "rgba(244, 63, 94, 0.30)",
        "prompt": "If I pause for 60 seconds, what response aligns best with my calmest self?",
        "action": "Run one 60-second Box Breathing cycle right now.",
        "affirmation": "I can observe frustration without letting it control my next action."
    },
    "fear": {
        "emoji": "😨",
        "title": "Anxious or Uneasy",
        "badge": "SOMATIC GROUNDING",
        "advice": "When mental static rises, anchor back into physical space. Press both feet firmly on the floor, name three visible objects, and lengthen your exhale.",
        "accent": "#f59e0b",
        "glow": "rgba(245, 158, 11, 0.30)",
        "prompt": "What is one small, controllable action I can take in the next two minutes?",
        "action": "Complete the 5-4-3-2-1 Sensory Grounding protocol.",
        "affirmation": "Right here, right now, I am safe and capable of taking one step at a time."
    },
    "surprise": {
        "emoji": "😲",
        "title": "Alert & Surprised",
        "badge": "COGNITIVE SHIFT",
        "advice": "An unexpected stimulus just captured your focus. Take an unhurried breath to let your nervous system settle before deciding how to respond.",
        "accent": "#a855f7",
        "glow": "rgba(168, 85, 247, 0.30)",
        "prompt": "Does this sudden shift feel energizing, neutral, or overwhelming?",
        "action": "Take two steady breaths to re-center your attention.",
        "affirmation": "I adapt to unexpected moments with clarity and composure."
    },
    "neutral": {
        "emoji": "😌",
        "title": "Calm & Centered",
        "badge": "OPTIMAL BASELINE",
        "advice": "Your expression reflects emotional equilibrium and steady focus. This is an ideal state for deep work, structured problem-solving, or mindful reflection.",
        "accent": "#818cf8",
        "glow": "rgba(129, 140, 248, 0.30)",
        "prompt": "How aligned are my energy and focus with my top priority today?",
        "action": "Stay in flow or schedule a 2-minute eye-rest break.",
        "affirmation": "My mind is clear, grounded, and ready for purposeful focus."
    }
}

def compute_wellness_index():
    total = sum(emotion_counts.values())
    if total == 0:
        return 84
    positive_weight = (emotion_counts["happy"] * 1.0 + emotion_counts["neutral"] * 0.85 + emotion_counts["surprise"] * 0.7)
    raw_score = (positive_weight / total) * 100
    return max(25, min(99, round(raw_score)))

def generate_frames():
    frame_count = 0
    prev_time = time.time()
    while True:
        success, frame = camera.read()
        if not success:
            break

        now = time.time()
        dt = now - prev_time
        if dt > 0:
            current_state["fps"] = round(0.9 * current_state["fps"] + 0.1 * (1.0 / dt), 1)
        prev_time = now

        frame = cv2.flip(frame, 1)
        frame_count += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

        if frame_count % 5 == 0:
            try:
                result = DeepFace.analyze(
                    frame,
                    actions=['emotion'],
                    enforce_detection=False,
                    detector_backend='opencv'
                )
                res_obj = result[0]
                raw_emotions = res_obj.get('emotion', {})
                dominant = res_obj.get('dominant_emotion', 'neutral')

                if dominant == 'disgust':
                    dominant = 'angry'

                if dominant in mental_care_tips:
                    current_state["emotion"] = dominant
                    current_state["confidence"] = round(float(raw_emotions.get(dominant, 80.0)), 1)
                    current_state["scores"] = {
                        k: round(float(raw_emotions.get(k, 0.0)), 1)
                        for k in ["happy", "sad", "angry", "surprise", "fear", "neutral"]
                    }
                    emotion_counts[dominant] += 1
                    emotion_history.append({
                        "time": time.strftime("%H:%M:%S"),
                        "emotion": dominant,
                        "emoji": mental_care_tips[dominant]["emoji"],
                        "confidence": current_state["confidence"]
                    })
            except Exception:
                pass

        emo = current_state["emotion"]
        conf = current_state["confidence"]

        # Sleek HUD corner brackets on detected face
        if len(faces) > 0:
            current_state["face_detected"] = True
            for (x, y, w, h) in faces[:1]:
                color = (16, 185, 129) if emo == "happy" else (56, 189, 248) if emo == "sad" else (244, 63, 94) if emo == "angry" else (129, 140, 248)
                corner_len = max(18, int(min(w, h) * 0.18))
                t = 2
                # Top-left
                cv2.line(frame, (x, y), (x + corner_len, y), color, t)
                cv2.line(frame, (x, y), (x, y + corner_len), color, t)
                # Top-right
                cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, t)
                cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, t)
                # Bottom-left
                cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, t)
                cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, t)
                # Bottom-right
                cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, t)
                cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, t)

                tag = f"{emo.upper()} {conf:.0f}%"
                cv2.rectangle(frame, (x, max(0, y - 28)), (x + 165, y - 2), (10, 15, 29), -1)
                cv2.putText(frame, tag, (x + 8, max(18, y - 9)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (248, 250, 252), 2)
        else:
            current_state["face_detected"] = False

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_care_advice')
def get_care_advice():
    emo = current_state["emotion"]
    meta = mental_care_tips.get(emo, mental_care_tips["neutral"])
    elapsed = int(time.time() - session_start)
    return jsonify({
        "emotion": emo,
        "confidence": current_state["confidence"],
        "scores": current_state["scores"],
        "face_detected": current_state["face_detected"],
        "fps": current_state["fps"],
        "wellness_index": compute_wellness_index(),
        "session_seconds": elapsed,
        "history": list(emotion_history)[-12:],
        "counts": emotion_counts,
        **meta
    })

if __name__ == '__main__':
    app.run(debug=True)
