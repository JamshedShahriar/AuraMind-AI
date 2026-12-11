# 🧠 AuraMind AI — Real-Time Affective Computing & Mental Wellness Studio

**AuraMind AI** is a full-stack computer vision and affective computing web application that analyzes real-time facial expressions via webcam and adapts its spatial UI, therapeutic audio frequencies, breathing exercises, and self-reflection prompts to support mental well-being.

---

## ✨ Key Features

- **Real-Time Facial Expression Recognition:** Powered by **OpenCV** and **DeepFace**, detecting 6 core emotional states (`Happy`, `Neutral`, `Sad`, `Angry`, `Fear`, `Surprise`) with live confidence scores and probability distributions.
- **Spatial Glassmorphic HUD:** Dynamic color-shifting interface with corner-bracket face tracking, scanline telemetry, live FPS counter, and a **Privacy Blur** toggle.
- **Live Wellness Index & Telemetry:** Real-time session wellness score gauge, cumulative emotional distribution bar, and affective timeline history.
- **Calm & Sound Lab (Web Audio API):** Built-in browser synthesizer generating soothing harmonic tones (**432 Hz**, **528 Hz**, **396 Hz**) alongside an interactive **4-4-4 Box Breathing** visualizer.
- **Emotion-Tagged Mindful Journal:** Automatically tags journal reflections with the user's live detected emotional state.
- **One-Click Session Report Export:** Downloads a structured `.json` wellness summary for personal tracking.

---

## 🛠️ Tech Stack

- **Backend:** Python 3.12, Flask
- **Computer Vision & Deep Learning:** OpenCV (`cv2`), DeepFace, TensorFlow / `tf-keras`
- **Frontend:** HTML5, Spatial CSS3 (Glassmorphism & CSS Variables), Vanilla JavaScript, Web Audio API

---

## 🚀 Installation & Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/JamshedShahriar/AuraMind-AI.git
   cd AuraMind-AI
   ```

2. **Install dependencies:**
   ```bash
   py -3.12 -m pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   py -3.12 app.py
   ```

4. **Open in browser:**
   Navigate to `http://127.0.0.1:5000`
