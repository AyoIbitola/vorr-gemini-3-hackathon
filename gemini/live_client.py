# VÖRR Gemini Multimodal Live API Client
# WebSocket-based streaming with Context Caching and Native Audio Output

import asyncio
import base64
import json
import sounddevice as sd
import numpy as np
import time
from pathlib import Path
from typing import Optional, Callable, Any
from termcolor import colored

from google import genai
from google.genai import types

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    GOOGLE_API_KEY, 
    GEMINI_MODEL, 
    VORR_SYSTEM_INSTRUCTION,
    SOP_PATH,
    AUDIO_SAMPLE_RATE,
    AUDIO_INPUT_SAMPLE_RATE,
    AUDIO_CHANNELS
)


class VORRLiveClient:
    """
    Gemini Multimodal Live API client for VÖRR.
    Handles bidirectional streaming of video frames and receives
    JSON reasoning + native audio interventions.
    """
    
    def __init__(self, on_json_response: Optional[Callable] = None):
        """
        Initialize the VÖRR Live Client.
        
        Args:
            on_json_response: Callback for JSON epistemic responses
        """
        self.client = genai.Client(api_key=GOOGLE_API_KEY)
        self.session = None
        self.session_ctx = None  # To hold the context manager
        self.on_json_response = on_json_response
        self.is_connected = False
        self.sop_content = ""
        
        # Audio playback setup
        self.audio_stream = None
        
        # Timing metrics
        self.last_frame_time = 0
        self.latency_samples = []
        
    async def setup_context_cache(self) -> None:
        """
        Create or retrieve cached context for the SOP.
        This freezes the SOP in Gemini's memory to reduce per-frame token costs.
        """
        print(colored("[VORR-LOG]: Setting up Context Cache for SOP...", "cyan"))
        
        try:
            # Read SOP content
            if SOP_PATH.exists():
                self.sop_content = SOP_PATH.read_text(encoding='utf-8')
                print(colored("[VORR-LOG]: SOP loaded and ready for session context.", "green"))
            else:
                print(colored(f"[VORR-LOG]: Warning - SOP file not found at {SOP_PATH}", "yellow"))
                self.sop_content = "No SOP loaded."
            
        except Exception as e:
            print(colored(f"[VORR-LOG]: Warning - Could not load SOP: {e}", "yellow"))
            self.sop_content = ""
    
    def _init_audio_stream(self) -> None:
        """Initialize audio output (using sounddevice)."""
        # sounddevice is initialized on demand, just check availability
        try:
            sd.query_devices(kind='output')
            print(colored("[VORR-LOG]: Audio output initialized (sounddevice).", "green"))
        except Exception as e:
            print(colored(f"[VORR-LOG]: Warning - No audio output device found: {e}", "yellow"))

    async def connect(self) -> None:
        """
        Establish connection to Gemini Multimodal Live API.
        Configures session with VÖRR system instruction and SOP context.
        """
        print(colored("[VORR-LOG]: Connecting to Gemini Live API...", "cyan"))
        
        await self.setup_context_cache()
        
        # Build full system instruction with SOP embedded
        full_instruction = f"""{VORR_SYSTEM_INSTRUCTION}

---
CACHED SAFETY PROTOCOL (ALPHA-9 SWITCHGEAR SOP):
{self.sop_content}
---
"""
        
        # Configure the Live API session
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO", "TEXT"],  # Enable native audio output
            system_instruction=types.Content(
                parts=[types.Part(text=full_instruction)]
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Aoede"  # Clear, authoritative voice
                    )
                )
            ),
            # Default generation config (simplified for native-audio models)
            generation_config=types.GenerationConfig(
                temperature=0.7
            )
        )
        
        try:
            # Create async live session context manager
            self.session_ctx = self.client.aio.live.connect(
                model=GEMINI_MODEL,
                config=config
            )
            # Enter the context manually to keep session open
            self.session = await self.session_ctx.__aenter__()
            self.is_connected = True
            
            # Start Audio I/O
            self._init_audio_stream() # Output
            self._init_audio_input() # Input
            self.audio_sender_task = asyncio.create_task(self._send_audio_loop())
            
            print(colored("[VORR-LOG]: Connected to Gemini Live API. Session active.", "green"))
            
        except Exception as e:
            print(colored(f"[VORR-LOG]: Connection failed: {e}", "red"))
            self.session = None
            self.session_ctx = None
            raise

    def _init_audio_input(self) -> None:
        """Initialize audio input stream (Microphone)."""
        try:
            # Check for input devices
            sd.query_devices(kind='input')
            print(colored("[VORR-LOG]: Microphone input initialized.", "green"))
            
            # Create input stream
            # We use a queue to bridge the callback-based sounddevice and async asyncio
            self.audio_in_queue = asyncio.Queue()
            
            def audio_callback(indata, frames, time, status):
                if status:
                    print(status, file=sys.stderr)
                self.audio_in_queue.put_nowait(indata.copy())
            
            self.audio_in_stream = sd.InputStream(
                samplerate=AUDIO_INPUT_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                dtype='int16',
                callback=audio_callback
            )
            self.audio_in_stream.start()
            
        except Exception as e:
            print(colored(f"[VORR-LOG]: Warning - No microphone found: {e}", "yellow"))
            self.audio_in_stream = None

    async def _send_audio_loop(self) -> None:
        """Continuously send audio chunks to Gemini."""
        if not self.audio_in_stream:
            return
            
        print(colored("[VORR-LOG]: Audio Input Streaming Started.", "cyan"))
        try:
            while self.is_connected:
                audio_chunk = await self.audio_in_queue.get()
                
                # Send raw PCM audio
                await self.session.send(
                    input=types.LiveClientRealtimeInput(
                        media_chunks=[
                            types.Blob(mime_type="audio/pcm;rate=16000", data=audio_chunk.tobytes())
                        ]
                    )
                )
        except Exception as e:
            print(colored(f"[VORR-LOG]: Audio send loop error: {e}", "red"))

    async def send_frame(self, image_date: bytes, metadata: dict, timestamp: float) -> None:
        """
        Send a video frame and metadata to Gemini.
        """
        if not self.is_connected or not self.session:
            return

        self.last_frame_time = timestamp
        
        try:
            # Metadata as text context (e.g., "Gaze is at Zone A")
            metadata_str = json.dumps(metadata)
            
            await self.session.send(
                input=types.LiveClientRealtimeInput(
                    media_chunks=[
                        types.Blob(mime_type="image/jpeg", data=image_date),
                        types.Blob(mime_type="text/plain", data=metadata_str.encode("utf-8"))
                    ]
                )
            )
            
        except Exception as e:
            print(colored(f"[VORR-LOG]: Error sending frame: {e}", "red"))
            self.is_connected = False

    async def receive_responses(self) -> None:
        """
        Background task to receive responses (Audio + JSON).
        """
        if not self.session:
            return

        print(colored("[VORR-LOG]: Response listener started.", "cyan"))
        
        try:
            async for response in self.session.receive():
                # 1. Handle Audio (Native Intervention)
                if response.data:
                    self._play_audio(response.data)

                # 2. Handle Text (JSON Analysis)
                if response.text:
                    try:
                        # Gemini Live can stream partial text chunks. 
                        # We need to accumulate? Or assumes "response_mime_type" handles it.
                        # With response_mime_type="application/json", it usually tries 
                        # to output valid JSON.
                        text = response.text
                        if text.strip().startswith('{'):
                             data = json.loads(text)
                             
                             # Calculate latency
                             latency = (time.time() - self.last_frame_time) * 1000
                             self.latency_samples.append(latency)
                             # Keep last 100 samples
                             if len(self.latency_samples) > 100:
                                 self.latency_samples.pop(0)
                                 
                             # Callback
                             if self.on_json_response:
                                 self.on_json_response(data)
                                 
                    except json.JSONDecodeError:
                        # Partial JSON or conversational text
                        pass
        except Exception as e:
            print(colored(f"[VORR-LOG]: Error in receive loop: {e}", "red"))
            self.is_connected = False

    def _play_audio(self, audio_data: bytes) -> None:
        """Play native audio from Gemini through speakers."""
        try:
            # Gemini Live audio is PCM 16-bit, 24kHz, 1 channel
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            # Play non-blocking
            sd.play(audio_array, samplerate=AUDIO_SAMPLE_RATE)
            
        except Exception as e:
            print(colored(f"[VORR-LOG]: Audio playback error: {e}", "yellow"))
    
    def get_average_latency(self) -> float:
        """Get average end-to-end latency in milliseconds."""
        if not self.latency_samples:
            return 0.0
        return sum(self.latency_samples) / len(self.latency_samples)
    
    async def disconnect(self) -> None:
        """Clean up resources and disconnect."""
        self.is_connected = False
        sd.stop() 
        
        # Stop Input Stream
        if hasattr(self, 'audio_in_stream') and self.audio_in_stream:
            self.audio_in_stream.stop()
            self.audio_in_stream.close()
        
        if self.session_ctx:
            await self.session_ctx.__aexit__(None, None, None)
            self.session = None
            self.session_ctx = None
            
        print(colored(f"[VORR-LOG]: Disconnected. Avg Latency: {self.get_average_latency():.0f}ms", "cyan"))


# Test function
async def test_api_connection():
    """Test Gemini Live API connection."""
    print(colored("[VORR-LOG]: Testing Gemini Live API connection...", "cyan"))
    
    client = VORRLiveClient()
    
    try:
        await client.connect()
        print(colored("[VORR-LOG]: API connection test PASSED.", "green"))
        await asyncio.sleep(2)
        await client.disconnect()
    except Exception as e:
        print(colored(f"[VORR-LOG]: API connection test FAILED: {e}", "red"))

async def list_available_models():
    """List all models available to the API key."""
    print(colored("[VORR-LOG]: Fetching available Gemini models...", "cyan"))
    try:
        if not GOOGLE_API_KEY:
            print(colored("[VORR-LOG]: Error - GOOGLE_API_KEY not set.", "red"))
            return

        client = genai.Client(api_key=GOOGLE_API_KEY)
        
        print(colored("--- Available Models ---", "yellow"))
        print(colored("Looking for models that support Live API (bidiGenerateContent)...\n", "cyan"))
        
        for model in client.models.list():
            # Filter for Gemini models
            if "gemini" in model.name.lower():
                print(f"- {model.name}")
                # Try to access supported methods - the attribute name might vary
                try:
                    if hasattr(model, 'supported_generation_methods'):
                        methods = model.supported_generation_methods
                        print(f"  Methods: {methods}")
                        if 'bidiGenerateContent' in methods:
                            print(colored("  ✓ SUPPORTS LIVE API", "green"))
                except:
                    pass
                print()
        print(colored("------------------------", "yellow"))
            
    except Exception as e:
         print(colored(f"[VORR-LOG]: Failed to list models: {e}", "red"))
         import traceback
         traceback.print_exc()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-models", action="store_true", help="List available Gemini models")
    args = parser.parse_args()
    
    if args.list_models:
        asyncio.run(list_available_models())
    else:
        asyncio.run(test_api_connection())


class MockVORRLiveClient(VORRLiveClient):
    """
    Mock client for testing VÖRR logic without an API key.
    Simulates a session where safety degrades over time.
    """
    def __init__(self, on_json_response: Optional[Callable] = None):
        super().__init__(on_json_response)
        self.mock_start_time = 0
        
    async def connect(self) -> None:
        self.is_connected = True
        self.mock_start_time = time.time()
        print(colored("[VORR-MOCK]: Connected to MOCK Gemini Session.", "magenta"))
        print(colored("[VORR-MOCK]: Simulating scenario: Normal -> Mismatch -> Hazard", "magenta"))

    async def send_frame(self, image_date: bytes, metadata: dict, timestamp: float) -> None:
        if not self.is_connected: return
        
        # Simulate latency
        await asyncio.sleep(0.1)
        
        elapsed = time.time() - self.mock_start_time
        
        # Scenario Timeline (Lineman Hot Stick Context)
        # Scenario Timeline (Lineman Hot Stick Context)
        # 0-5s: Safe Operation (Focus on Fuse/Stick)
        # 5-9s: Distraction (Looking at Ground/Truck)
        # 9-14s: Hazard (Stick approach limit breach during inattention)
        # 14s+: CORRECTED (Operator heeds warning, returns focus to task)
        
        response_data = {
            "operator_state": {
                "focus_object": "Hot Stick / Fuse Cutout",
                "attention_score": 0.95
            },
            "safety_evaluation": {
                "current_hazard": "High Voltage Line (14.4kV)",
                "is_hazard_perceived": True,
                "sop_step_compliance": True
            },
            "decision": {
                "intervention_required": False,
                "alert_type": "INFO",
                "voice_string": ""
            }
        }
        
        if elapsed > 14:
            # RESOLUTION: Operator corrects behavior
            response_data["operator_state"]["focus_object"] = "Hot Stick / Fuse Cutout"
            response_data["operator_state"]["attention_score"] = 0.98
            response_data["safety_evaluation"]["current_hazard"] = "High Voltage Line (14.4kV)"
            response_data["safety_evaluation"]["is_hazard_perceived"] = True
            response_data["safety_evaluation"]["sop_step_compliance"] = True
            
            response_data["decision"]["intervention_required"] = False
            response_data["decision"]["alert_type"] = "SUCCESS" # Custom type for green flash
            response_data["decision"]["voice_string"] = "CORRECTION VERIFIED. PROCEED."

        elif elapsed > 9:
            # Critical State - Approach Violation
            response_data["operator_state"]["focus_object"] = "Ground Crew / Traffic"
            response_data["operator_state"]["attention_score"] = 0.2
            response_data["safety_evaluation"]["current_hazard"] = "MAD VIOLATION: PHASE B"
            response_data["safety_evaluation"]["is_hazard_perceived"] = False
            response_data["safety_evaluation"]["sop_step_compliance"] = False
            
            response_data["decision"]["intervention_required"] = True
            response_data["decision"]["alert_type"] = "CRITICAL"
            response_data["decision"]["voice_string"] = "STOP. MINIMUM APPROACH DISTANCE."
            
        elif elapsed > 5:
            # Warning State - Drift
            response_data["operator_state"]["focus_object"] = "Trees / Horizon"
            response_data["operator_state"]["attention_score"] = 0.5
            response_data["decision"]["alert_type"] = "WARNING"
        
        # Emit response via callback
        if self.on_json_response:
            self.on_json_response(response_data)

    async def disconnect(self) -> None:
        self.is_connected = False
        print(colored("[VORR-MOCK]: Disconnected.", "magenta"))


if __name__ == "__main__":
    asyncio.run(test_api_connection())
