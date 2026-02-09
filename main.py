#!/usr/bin/env python3
"""
VÖRR (Visual Oversight & Risk Reasoning)
=========================================
Real-time Epistemic Safety Engine

This is the main entry point. It orchestrates:
1. Webcam capture with OpenCV
2. Gaze tracking with MediaPipe
3. Frame streaming to Gemini Multimodal Live API
4. Native audio intervention playback

Usage:
    python main.py              # Run full VÖRR system
    python main.py --test-gaze  # Test gaze overlay only
    python main.py --test-api   # Test Gemini API connection

Requirements:
    - Set GOOGLE_API_KEY environment variable
    - Webcam connected
"""

import argparse
import asyncio
import cv2
import numpy as np
import time
import sys
from pathlib import Path
from termcolor import colored
import os

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    FACE_CAMERA_INDEX,
    WORLD_CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TARGET_FPS,
    SAMPLE_RATE_FPS,
    RETICLE_OUTER_RADIUS,
    RETICLE_INNER_RADIUS,
    RETICLE_COLOR_OUTER,
    RETICLE_COLOR_INNER,
    RISK_THRESHOLD,
    GOOGLE_API_KEY,
    HUD_COLOR_BG,
    HUD_COLOR_BORDER,
    HUD_COLOR_ACCENT,
    HUD_COLOR_TEXT_MAIN,
    HUD_COLOR_WARNING,
    HUD_COLOR_CRITICAL
)
from gaze.overlay import GazeTracker, overlay_vorr_reticle, get_gaze_zone
from gemini.live_client import VORRLiveClient
from core.state_machine import StateMachine, SafetyState
from core.schemas import EpistemicResponse
from core.demo_manager import DemoManager


class VORRSystem:
    """
    Main VÖRR system orchestrator.
    Implements the closed-loop feedback model.
    """
    
    def __init__(self, demo_video=None, gaze_script=None):
        self.gaze_tracker = GazeTracker(FRAME_WIDTH, FRAME_HEIGHT)
        self.state_machine = StateMachine()
        self.gemini_client = VORRLiveClient(on_json_response=self._on_epistemic_response)
        
        # Demo Mode Config
        self.demo_video_path = demo_video
        self.demo_manager = None
        if gaze_script:
            self.demo_manager = DemoManager(gaze_script)
            print(colored(f"[VORR-LOG]: Demo Mode Active. Script: {gaze_script}", "magenta"))
            
        # Video capture
        self.cap_face = None
        self.cap_world = None
        self.is_dual_cam = False
        self.is_running = False
        self.video_start_time = 0 # For syncing gaze script
        
        # Dynamic resolution (set after video capture starts)
        self.frame_width = FRAME_WIDTH
        self.frame_height = FRAME_HEIGHT
        
        # Timing
        self.frame_count = 0
        self.last_sample_time = 0
        
        # Animation state for fluid UI
        self.shield_pulse_phase = 0  # For pulsing animation
        self.last_state = SafetyState.GREEN
        self.state_transition_alpha = 1.0  # For fade transitions
        self.sample_interval = 1.0 / SAMPLE_RATE_FPS  # 0.5s for 2 FPS
        
        # Session reset tracking
        self.session_start_time = time.time()
        self.session_reset_interval = 60.0  # Reset every 60s to prevent context drift
        
    def _on_epistemic_response(self, data: dict) -> None:
        """Callback for Gemini JSON responses (v2.0 Schema)."""
        response = EpistemicResponse.from_dict(data)
        
        # Save last response for UI
        self.last_response = response

        # Update state machine
        self.state_machine.update(
            # Map v2.0 Decision to Risk Level logic
            # High risk if intervention required OR critical alert
            risk_level=1.0 if response.decision.intervention_required else 0.0,
            mismatch_detected=not response.safety_evaluation.sop_step_compliance,
            gaze_zone=response.operator_state.focus_object,
            hazard_visible=response.safety_evaluation.current_hazard != "None"
        )
        
        # Audio Intervention is handled by live_client natively via Gemini
        
    async def _start_video_capture(self) -> bool:
        """Initialize video capture (Dual, Single, or Demo File)."""
        
        # DEMO MODE: File Input
        if self.demo_video_path:
            print(colored(f"[VORR-LOG]: Opening Demo Video: {self.demo_video_path}", "magenta"))
            if not os.path.exists(self.demo_video_path):
                print(colored(f"[VORR-LOG]: Error - Video file not found!", "red"))
                return False
                
            self.cap_face = cv2.VideoCapture(self.demo_video_path)
            if self.cap_face.isOpened():
                # Get actual video dimensions
                self.frame_width = int(self.cap_face.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.frame_height = int(self.cap_face.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(colored(f"[VORR-LOG]: Video Resolution: {self.frame_width}x{self.frame_height}", "cyan"))
                
            self.video_start_time = time.time()
            return self.cap_face.isOpened()

        print(colored("[VORR-LOG]: Initializing Cameras...", "cyan"))
        
        # 1. Try Face Camera
        self.cap_face = cv2.VideoCapture(FACE_CAMERA_INDEX)
        if not self.cap_face.isOpened():
            print(colored(f"[VORR-LOG]: Error - Face Camera {FACE_CAMERA_INDEX} failed.", "red"))
            return False
            
        self.cap_face.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap_face.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap_face.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        
        # 2. Try World Camera
        # If FACE and WORLD are same index, we are in MVP Mirror Mode
        if FACE_CAMERA_INDEX == WORLD_CAMERA_INDEX:
             print(colored(f"[VORR-LOG]: MVP Mirror Mode (Single Cam {FACE_CAMERA_INDEX}).", "yellow"))
             self.is_dual_cam = False
             return True
             
        self.cap_world = cv2.VideoCapture(WORLD_CAMERA_INDEX)
        if self.cap_world.isOpened():
            print(colored(f"[VORR-LOG]: Dual Camera Mode Active.", "green"))
            print(colored(f"   - Cam {FACE_CAMERA_INDEX}: Gaze Tracking", "green"))
            print(colored(f"   - Cam {WORLD_CAMERA_INDEX}: World View", "green"))
            
            self.cap_world.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap_world.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap_world.set(cv2.CAP_PROP_FPS, TARGET_FPS)
            self.is_dual_cam = True
        else:
            print(colored(f"[VORR-LOG]: World Camera {WORLD_CAMERA_INDEX} not found. Fallback to Single Cam.", "yellow"))
            self.is_dual_cam = False
        
        return True
    
    async def _process_frame(self, frame_face, frame_world=None) -> tuple:
        """Process frames through gaze pipeline (Real or Scripted)."""
        
        gaze_pt = None
        
        # 1. DEMO MODE: Scripted Gaze
        if self.demo_manager:
            # We assume frame_face IS the world video in Demo Mode
            video_time = time.time() - self.video_start_time
            gaze_pt = self.demo_manager.get_gaze(video_time)
            
            # Loop video/script logic could go here, for now just run once
            
        # 2. REAL MODE: MediaPipe Gaze
        else:
            # Get gaze point from FACE camera
            gaze_pt = self.gaze_tracker.get_gaze_point(frame_face)
        
        # If Dual Cam, we overlay reticle on WORLD frame
        # NOTE: Without calibration, we assume Gaze XY on Face Frame maps 1:1 to World Frame 
        # (This is approximate but sufficient for prototype if cameras are aligned)
        target_frame = frame_world if self.is_dual_cam and frame_world is not None else frame_face
        
        # Overlay reticle (the "Visual Ghost")
        if gaze_pt:
             target_frame = overlay_vorr_reticle(
                target_frame, gaze_pt,
                outer_radius=RETICLE_OUTER_RADIUS,
                inner_radius=RETICLE_INNER_RADIUS,
                outer_color=RETICLE_COLOR_OUTER,
                inner_color=RETICLE_COLOR_INNER,
                confidence=self.gaze_tracker.confidence
            )
        
        # Determine zone
        zone = get_gaze_zone(gaze_pt) if gaze_pt else "Unknown"
        
        return target_frame, gaze_pt, zone
    
    async def _send_frame_to_gemini(self, frame, gaze_pt, zone) -> None:
        """Encode and send frame to Gemini Live API."""
        current_time = time.time()
        
        # Sample at 2 FPS
        if current_time - self.last_sample_time < self.sample_interval:
            return
        
        self.last_sample_time = current_time
        
        # Encode frame as JPEG
        _, jpeg_buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        
        # Build metadata
        metadata = {
            "gaze_y": gaze_pt[0] if gaze_pt else None,
            "gaze_x": gaze_pt[1] if gaze_pt else None,
            "zone": zone,
            "confidence": self.gaze_tracker.confidence
        }
        
        # Send to Gemini (async)
        await self.gemini_client.send_frame(jpeg_buffer.tobytes(), metadata, current_time)
    
    async def _check_session_health(self) -> None:
        """Check if session needs reset (context drift prevention)."""
        if time.time() - self.session_start_time > self.session_reset_interval:
            print(colored("[VORR-LOG]: Session refresh triggered (preventing context drift)...", "cyan"))
            await self.gemini_client.disconnect()
            await asyncio.sleep(0.5)
            await self.gemini_client.connect()
            self.session_start_time = time.time()

    async def _run_calibration(self) -> None:
        """PRD v2.0: Startup Calibration Sequence."""
        calib_start = time.time()
        print(colored("[VORR-LOG]: Starting Calibration...", "yellow"))
        
        # Use primary camera for calibration
        cam = self.cap_face
        
        while time.time() - calib_start < 5.0:
            ret, frame = cam.read()
            if not ret: break
            
            # Gaze tracking
            gaze_pt = self.gaze_tracker.get_gaze_point(frame)
            frame = overlay_vorr_reticle(frame, gaze_pt, confidence=self.gaze_tracker.confidence)
            
            # Draw Calibration UI
            remaining = 5 - int(time.time() - calib_start)
            cv2.rectangle(frame, (0, 0), (FRAME_WIDTH, FRAME_HEIGHT), (0, 0, 0), -1)
            cv2.putText(frame, "CALIBRATION MODE", (400, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.putText(frame, "Look at the 4 corners of the screen", (350, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"Starting in {remaining}s...", (500, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            cv2.imshow("VORR - Epistemic Safety Engine", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): return
            await asyncio.sleep(0.01)

    def _draw_ui_overlay(self, frame) -> np.ndarray:
        """Draw the Cinematic Industrial HUD."""
        state = self.state_machine.current_state
        
        # Colors
        COLOR_TEXT = (220, 220, 220)  # Off-white
        COLOR_ACCENT = (0, 255, 255)  # Cyan
        COLOR_DANGER = (0, 0, 255)    # Red
        COLOR_WARN = (0, 165, 255)    # Orange
        
        # 1. Cinematic Letterboxing (2.35:1 aspect ratio)
        bar_height = int(self.frame_height * 0.12)
        
        # Draw black bars
        cv2.rectangle(frame, (0, 0), (self.frame_width, bar_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, self.frame_height - bar_height), (self.frame_width, self.frame_height), (0, 0, 0), -1)
        
        # 2. Top Bar Info
        # Use simple fonts to avoid weird character artifacts
        cv2.putText(frame, "VORR // EPISTEMIC ENGINE v2.0", (30, bar_height - 30), 
                    cv2.FONT_HERSHEY_PLAIN, 1.2, COLOR_ACCENT, 1)
        
        avg_latency = self.gemini_client.get_average_latency()
        cv2.putText(frame, f"LATENCY: {avg_latency:.0f}ms", (self.frame_width - 250, bar_height - 30), 
                    cv2.FONT_HERSHEY_PLAIN, 1.2, COLOR_TEXT, 1)

        # 3. Bottom Bar Info
        # Stack information to prevent overlap
        y_bottom_start = self.frame_height - bar_height + 40
        
        if self.last_response:
            # Line 1: Gaze Focus (White)
            focus = self.last_response.operator_state.focus_object
            cv2.putText(frame, f"FOCUS: {focus}", (30, y_bottom_start), 
                        cv2.FONT_HERSHEY_PLAIN, 1.5, COLOR_TEXT, 1)
            
            # Line 2: Hazard Status (Color Coded, below Focus)
            hazard = self.last_response.safety_evaluation.current_hazard
            if hazard != "None":
                 color = COLOR_DANGER if state == SafetyState.RED else COLOR_WARN
                 msg = f"[!] HAZARD: {hazard}"
                 cv2.putText(frame, msg, (30, y_bottom_start + 35), 
                             cv2.FONT_HERSHEY_PLAIN, 1.5, color, 2)
                 
            # Action/Intervention (Right aligned or Center)
            decision = self.last_response.decision.voice_string
            if decision:
                # Right align this one
                text = f"ACTION: {decision}"
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.5, 2)[0]
                x_pos = self.frame_width - text_size[0] - 30
                cv2.putText(frame, text, (x_pos, y_bottom_start + 15), 
                            cv2.FONT_HERSHEY_PLAIN, 1.5, COLOR_DANGER, 2)
        else:
             cv2.putText(frame, "ESTABLISHING LINK...", (30, y_bottom_start), 
                         cv2.FONT_HERSHEY_PLAIN, 1.2, (100, 100, 100), 1)

        # 4. Minimalist Reticle (Center)
        if state == SafetyState.RED:
             cx, cy = self.frame_width // 2, self.frame_height // 2
             # Brackets
             cv2.line(frame, (cx - 40, cy - 40), (cx - 20, cy - 40), COLOR_DANGER, 2)
             cv2.line(frame, (cx - 40, cy - 40), (cx - 40, cy - 20), COLOR_DANGER, 2)
             
             cv2.line(frame, (cx + 40, cy - 40), (cx + 20, cy - 40), COLOR_DANGER, 2)
             cv2.line(frame, (cx + 40, cy - 40), (cx + 40, cy - 20), COLOR_DANGER, 2)
             
             cv2.line(frame, (cx - 40, cy + 40), (cx - 20, cy + 40), COLOR_DANGER, 2)
             cv2.line(frame, (cx - 40, cy + 40), (cx - 40, cy + 20), COLOR_DANGER, 2)
             
             cv2.line(frame, (cx + 40, cy + 40), (cx + 20, cy + 40), COLOR_DANGER, 2)
             cv2.line(frame, (cx + 40, cy + 40), (cx + 40, cy + 20), COLOR_DANGER, 2)

        return frame

    def _draw_glass_panel(self, frame, x1, y1, x2, y2):
        """Draws a semi-transparent 'glass' panel with border."""
        sub_img = frame[y1:y2, x1:x2]
        
        # Dark overlay
        # We need a solid dark rect same size
        rect = np.full(sub_img.shape, HUD_COLOR_BG, dtype=np.uint8)
        
        # Blend: 0.7 original + 0.3 dark
        res = cv2.addWeighted(sub_img, 0.7, rect, 0.3, 0)
        frame[y1:y2, x1:x2] = res
        
        # Border
        cv2.rectangle(frame, (x1, y1), (x2, y2), HUD_COLOR_BORDER, 1)
        # Corner accents
        len_corner = 10
        cv2.line(frame, (x1, y1), (x1 + len_corner, y1), HUD_COLOR_ACCENT, 2)
        cv2.line(frame, (x1, y1), (x1, y1 + len_corner), HUD_COLOR_ACCENT, 2)
        cv2.line(frame, (x2, y2), (x2 - len_corner, y2), HUD_COLOR_ACCENT, 2)
        cv2.line(frame, (x2, y2), (x2, y2 - len_corner), HUD_COLOR_ACCENT, 2)
        
        return frame
    
    async def run(self) -> None:
        """Main VÖRR loop."""
        print(colored("""
===========================================================
           VÖRR - Visual Oversight & Risk Reasoning          
                Epistemic Safety Engine v1.0                 
===========================================================
        """, "cyan"))
        
        # Check API key
        if not GOOGLE_API_KEY:
            print(colored("[VORR-LOG]: ERROR - GOOGLE_API_KEY not set!", "red"))
            print(colored("[VORR-LOG]: Set it with: $env:GOOGLE_API_KEY='your-key'", "yellow"))
            return
        
        # Initialize video
        if not await self._start_video_capture():
            return
        
        # Connect to Gemini Live API
        try:
            await self.gemini_client.connect()
        except Exception as e:
            print(colored(f"[VORR-LOG]: Failed to connect to Gemini: {e}", "red"))
            return
        
        self.is_running = True
        print(colored("[VORR-LOG]: System active. Press 'q' to quit.", "green"))
        
        # Start response receiver as background task
        receive_task = asyncio.create_task(self.gemini_client.receive_responses())
        
        # PRD v2.0: Startup Calibration
        await self._run_calibration()
        
        try:
            while self.is_running:
                # 1. Read Frames
                ret_face, frame_face = self.cap_face.read()
                frame_world = None
                
                if self.is_dual_cam and self.cap_world:
                    ret_world, frame_world = self.cap_world.read()
                    if not ret_world:
                        frame_world = None
                        
                if not ret_face:
                    print(colored("[VORR-LOG]: Face Camera failed!", "red"))
                    break
                
                self.frame_count += 1
                
                # 2. Process Gaze & Fusion
                # If single cam, frame_world will be None, so _process_frame uses frame_face
                display_frame, gaze_pt, zone = await self._process_frame(frame_face, frame_world)
                
                # 3. Send to Gemini
                await self._send_frame_to_gemini(display_frame, gaze_pt, zone)
                
                # 4. Draw UI
                display_frame = self._draw_ui_overlay(display_frame)
                
                # 5. Display
                cv2.imshow("VORR - Epistemic Safety Engine", display_frame)
                
                # Log gaze periodically
                if self.frame_count % 30 == 0 and gaze_pt:
                    print(colored(f"[VORR-LOG]: Gaze at [{gaze_pt[0]}, {gaze_pt[1]}] ({zone})", "cyan"))
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Session health check
                if self.frame_count % 60 == 0:
                    await self._check_session_health()
                
                # Small yield
                await asyncio.sleep(0.001)
                
        except KeyboardInterrupt:
            print(colored("\n[VORR-LOG]: Shutdown requested...", "yellow"))
        finally:
            self.is_running = False
            receive_task.cancel()
            await self.gemini_client.disconnect()
            
            # Release cameras
            if self.cap_face: self.cap_face.release()
            if self.cap_world: self.cap_world.release()
            
            cv2.destroyAllWindows()
            print(colored("[VORR-LOG]: VÖRR shutdown complete.", "cyan"))


async def test_gaze_only():
    """Test gaze tracking without API."""
    from gaze.overlay import test_gaze_overlay
    test_gaze_overlay()


async def test_api_only():
    """Test API connection only."""
    from gemini.live_client import test_api_connection
    await test_api_connection()


def main():
    parser = argparse.ArgumentParser(description="VÖRR - Visual Oversight & Risk Reasoning")
    parser.add_argument("--test-gaze", action="store_true", help="Test gaze overlay only")
    parser.add_argument("--test-api", action="store_true", help="Test Gemini API connection")
    parser.add_argument("--test-system", action="store_true", help="Run short end-to-end system test (50 frames)")
    parser.add_argument("--list-models", action="store_true", help="List available Gemini models for your API Key")
    parser.add_argument("--mock", action="store_true", help="Run in Mock Mode (Simulated AI)")
    parser.add_argument("--demo-video", type=str, help="Path to video file for Demo Mode")
    parser.add_argument("--gaze-script", type=str, help="Path to JSON gaze script for Demo Mode")
    args = parser.parse_args()
    
    if args.mock:
        print(colored("[VORR-LOG]: Starting in MOCK MODE...", "magenta"))
        from gemini.live_client import MockVORRLiveClient
        # Override the system's client with the mock
        system = VORRSystem(demo_video=args.demo_video, gaze_script=args.gaze_script)
        system.gemini_client = MockVORRLiveClient(on_json_response=system._on_epistemic_response)
        asyncio.run(system.run())
        return

    if args.test_gaze:
        asyncio.run(test_gaze_only())
    elif args.list_models:
        from gemini.live_client import list_available_models
        asyncio.run(list_available_models())
    elif args.test_api:
        asyncio.run(test_api_only())
    elif args.test_system:
        # Run system for fixed duration
        print(colored("[VORR-LOG]: Starting System Integration Test...", "cyan"))
        system = VORRSystem()
        
        async def run_test():
            if not await system._start_video_capture():
                return
            
            try:
                await system.gemini_client.connect()
            except Exception as e:
                print(colored(f"[VORR-LOG]: API Connection Failed: {e}", "red"))
                return
            
            system.is_running = True
            # Start receiver
            receive_task = asyncio.create_task(system.gemini_client.receive_responses())
            
            print(colored("[VORR-LOG]: Capturing 100 frames...", "cyan"))
            for i in range(100):
                ret, frame = system.cap_face.read()
                if not ret: break
                
                system.frame_count += 1
                frame, gaze_pt, zone = await system._process_frame(frame)
                await system._send_frame_to_gemini(frame, gaze_pt, zone)
                
                # Small delay to simulate real timing
                await asyncio.sleep(0.03)
                
                if i % 10 == 0:
                    print(f".", end="", flush=True)
            
            print(colored("\n[VORR-LOG]: Frames sent. Waiting for responses...", "cyan"))
            await asyncio.sleep(5)  # Wait for latency
            
            system.is_running = False
            receive_task.cancel()
            await system.gemini_client.disconnect()
            
            if system.cap_face: system.cap_face.release()
            if system.cap_world: system.cap_world.release()
            
            # Report
            latency = system.gemini_client.get_average_latency()
            print(colored(f"[VORR-LOG]: Test Complete.", "green"))
            print(colored(f"[VORR-LOG]: Average Latency: {latency:.0f}ms", "yellow"))
            
        asyncio.run(run_test())
    else:
        # Pass Demo Arguments
        system = VORRSystem(
            demo_video=args.demo_video,
            gaze_script=args.gaze_script
        )
        asyncio.run(system.run())


if __name__ == "__main__":
    main()
