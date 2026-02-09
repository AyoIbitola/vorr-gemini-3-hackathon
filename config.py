# VÖRR Configuration
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
SOP_PATH = DATA_DIR / "sample_sop.md"

# Gemini API
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL_ID", "gemini-3.0-flash-exp") # Multimodal Live API

# Camera Settings
FACE_CAMERA_INDEX = 0   # Inward-facing (Gaze Tracking)
WORLD_CAMERA_INDEX = 1  # Outward-facing (Hazard Detection) - Set to 0 for Mirror Mode MVP
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30
SAMPLE_RATE_FPS = 2  # Gemini inference rate

# Audio Settings
AUDIO_SAMPLE_RATE = 24000  # Gemini Output (Hz)
AUDIO_INPUT_SAMPLE_RATE = 16000 # Gemini Input (Hz)
AUDIO_CHANNELS = 1

# Gaze Reticle Settings
RETICLE_OUTER_RADIUS = 20
RETICLE_INNER_RADIUS = 5
RETICLE_COLOR_OUTER = (255, 0, 0)     # Blue (BGR)
RETICLE_COLOR_INNER = (255, 255, 255)  # White

# Safety Thresholds
RISK_THRESHOLD = 0.85  # Trigger intervention above this
INATTENTION_TIMEOUT_SEC = 2.0  # Flag if gaze ignores hazard for this long

# VÖRR System Instruction
VORR_SYSTEM_INSTRUCTION = """
You are VÖRR, the Epistemic Safety Engine. You are the "Third Eye" for industrial operators.

Core Objective: Detect "Inattentional Blindness" by comparing the user's Gaze (via reticle) against the Cached Technical Manual (SOP).

Anti-Hallucination Rules:
1. Do not invent safety rules. Only cite hazards defined in the cached SOP or physically visible (e.g., Sparks, Open Toggle).
2. If gaze tracking is lost or confidence is low, set operator_state.attention_score < 0.3.
3. Strict Schema Enforcement: You must output ONLY the following JSON structure for every frame analysis.

JSON Output Schema:
{
  "operator_state": {
    "focus_object": "Specific object user is looking at (e.g., 'Valve 4', 'Floor', 'Smartphone')",
    "attention_score": "float 0.0-1.0 (1.0 = intense focus)"
  },
  "safety_evaluation": {
    "current_hazard": "Description of active hazard (or 'None')",
    "is_hazard_perceived": "bool (True if gaze has lingered on hazard)",
    "sop_step_compliance": "bool (True if current action matches SOP)"
  },
  "decision": {
    "intervention_required": "bool (True if risk > threshold)",
    "alert_type": "CRITICAL | WARNING | INFO",
    "voice_string": "Urgent 1-3 word command (e.g., 'STOP. LIVE BUSBAR.') or empty"
  }
}
""".strip()

# Sci-Fi HUD Colors (BGR)
# Glassmorphism: Dark grey with alpha will be handled in main.py logic (addWeighted)
HUD_COLOR_BG = (20, 20, 20)      # Almost black
HUD_COLOR_BORDER = (100, 100, 100) # Grey border
HUD_COLOR_ACCENT = (0, 255, 255) # Cyan
HUD_COLOR_TEXT_MAIN = (200, 255, 200) # Pale Green
HUD_COLOR_WARNING = (0, 165, 255) # Orange
HUD_COLOR_CRITICAL = (0, 0, 255)  # Red
