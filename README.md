# VÖRR - Visual Oversight & Risk Reasoning

> Epistemic Safety Engine powered by Gemini 3.0
> Real-time gaze tracking + multimodal AI for industrial safety interventions

[![Gemini 3 Hackathon](https://img.shields.io/badge/Gemini%203-Hackathon-blue)](https://gemini.devpost.com)

---

## Overview

VÖRR detects "Inattentional Blindness" — a phenomenon where operators look at hazards but fail to perceive them. By analyzing gaze direction, environmental context, and technical standard operating procedures (SOPs), the system triggers audio interventions before unsafe actions occur.

### Demo Scenario
An operator reaches for a control while a live busbar is visible in the frame. Their gaze is directed elsewhere (e.g., at a smartphone). VÖRR detects the discrepancy between the hazard's presence and the operator's attention, triggering a vocal command: "STOP. LIVE BUSBAR."

---

## Quick Start

### Prerequisites
- Python 3.10+
- Webcam (for Live Mode)
- Google API Key (Required for Gemini 3.0 Flash)

### Configuration
1.  **Get an API Key**: Visit [Google AI Studio](https://aistudio.google.com/app/apikey) and create a new key.
2.  **Environment Setup**:
    - Copy `.env.example` to `.env`.
    - Add your `GOOGLE_API_KEY` to the `.env` file.

### Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd vorr

# Install dependencies
pip install -r requirements.txt


```

### Run Demo Mode
Demo mode uses a pre-recorded video and a scripted gaze timeline to showcase the system's reasoning without requiring a physical laboratory setup.
```bash
python main.py --demo-video data/demo.mp4 --gaze-script data/demo_script.json
```

**What happens:**
- Loads a pre-recorded video of an industrial task
- Simulates operator gaze using a scripted timeline
- Sends frames to Gemini 3.0 for analysis
- Triggers audio intervention when hazard is missed

### Live Mode (Requires Webcam)
```bash
python main.py
```
Press `q` to terminate the application.

---

## Architecture

```
┌─────────────┐
│   Camera    │ → Gaze Tracking (MediaPipe)
└─────────────┘
       ↓
┌─────────────────────────────────────────┐
│  VÖRR System (main.py)                  │
│  ┌─────────────────┐                    │
│  │ Gaze Reticle    │ (Visual Ghost)     │
│  └─────────────────┘                    │
│           ↓                              │
│  ┌─────────────────────────────────┐   │
│  │ Gemini 3.0 Live API             │   │
│  │ • Frame + Gaze Metadata         │   │
│  │ • Audio IN (Microphone)         │   │
│  │ • Audio OUT (Interventions)     │   │
│  └─────────────────────────────────┘   │
│           ↓                              │
│  ┌─────────────────┐                    │
│  │ State Machine   │ (Safety HUD)       │
│  └─────────────────┘                    │
└─────────────────────────────────────────┘
```

---

## Technical Features

### PRD v2.0 Schema
VÖRR uses a strict 3-layer epistemic model:
```json
{
  "operator_state": {
    "focus_object": "Valve A",
    "attention_score": 0.85
  },
  "safety_evaluation": {
    "current_hazard": "Live Busbar",
    "is_hazard_perceived": false,
    "sop_step_compliance": false
  },
  "decision": {
    "intervention_required": true,
    "alert_type": "CRITICAL",
    "voice_string": "STOP. LIVE BUSBAR."
  }
}
```

### Sensor Fusion
- **Dual-Camera Support**: Face (gaze) + World (hazards)
- **Audio Input**: Microphone streams to Gemini
- **Audio Output**: Native Gemini TTS interventions

### Sci-Fi HUD
- Glassmorphism panels
- Safety Shield status indicator
- Real-time Intent Log (AI reasoning)
- Latency monitoring

---

## 🧪 Testing Commands

```bash
# Mock Mode (No API Key Required)
python main.py --mock

# Gaze Tracking Only
python main.py --test-gaze

# API Connection Test
python main.py --test-api

# System Integration Test
python main.py --test-system
```

---

## Project Structure

```
vorr/
├── main.py                 # Core orchestration loop
├── config.py               # System constants and prompts
├── .env.example            # Template for environment variables
├── requirements.txt        # Python dependency manifest
├── gaze/
│   └── overlay.py          # MediaPipe-based gaze tracking logic
├── gemini/
│   └── live_client.py      # Multimodal Live API integration
├── core/
│   ├── schemas.py          # AI response models
│   ├── state_machine.py    # Safety alert levels and transitions
│   └── demo_manager.py     # Scripted gaze interpolation for demos
└── data/
    ├── sample_sop.md       # Target technical manual for AI focus
    ├── demo_script.json    # Pre-defined gaze path for demonstrations
    └── demo.mp4            # Sample industrial environment video
```

---

## 🎬 Creating Your Own Demo

1. **Record a video** showing a hazard scenario (e.g., tool near live wire)
2. **Create a gaze script** (`data/my_script.json`):
   ```json
   {
     "00:00": {"x": 640, "y": 360},
     "00:05": {"x": 1000, "y": 600},
     "00:10": {"x": 640, "y": 360}
   }
   ```
3. **Run**: `python main.py --demo-video data/my_video.mp4 --gaze-script data/my_script.json`

---

## 🏆 Hackathon Compliance

### Gemini 3 Integration
- ✅ Uses `gemini-3.0` model
- ✅ Multimodal Live API (video + audio)
- ✅ Real-time streaming (2 FPS)

### Judging Criteria
- **Technical Execution**: MediaPipe + Gemini Live + State Machine
- **Potential Impact**: Industrial safety (1M+ workers in high-risk environments)
- **Innovation**: First multimodal epistemic safety system
- **Presentation**: Sci-Fi HUD + Demo Mode for reproducibility

---

## 📝 License & Credits

Built by Ayomide Emmanuel Ibitola for the Google DeepMind Gemini 3 Hackathon.

## Tech Stack
- Gemini 3.0 Flash (Multimodal Live API)
- MediaPipe (Face Landmark Detection)
- OpenCV (Vision Processing)
- Sounddevice (Audio Feedback)
- Remotion (Cinematic Explainer Video)

---

Built for the Gemini 3.0 Hackathon.
VÖRR: Protecting the mind to save the body.

## 🐛 Troubleshooting

### "GOOGLE_API_KEY not set"
Set the environment variable:
```bash
$env:GOOGLE_API_KEY='your-key'  # PowerShell
```

### "Face Camera failed"
Check camera index in `config.py`. Most laptops use `0`.

### "Video file not found"
Ensure your video is in the `data/` folder and the path is correct.

---

**Ready to prevent accidents before they happen? Let's go. 🚀**
