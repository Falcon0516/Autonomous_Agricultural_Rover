"""
============================================================
VISION NAVIGATOR - Real-Time VLM Guidance
============================================================

Remote vision system for the Aegis rover using Groq Llama 3.2 Vision.

Functionality:
1. Connects to IP Webcam MJPEG stream (http://PHONE_IP:8080/video).
2. Captures frames at regular intervals (e.g., every 2-3s).
3. Sends frames to Groq API (`llama-3.2-11b-vision-preview`).
4. Receives navigation advice (SAFE/UNSAFE, STEER_LEFT/RIGHT).
5. Provides this advice to the main Aegis Orchestrator.

Usage:
  navigator = VisionNavigator(api_key="...", stream_url="...")
  navigator.start()
  latest_advice = navigator.get_latest_advice()

============================================================
"""

import cv2
import base64
import time
import threading
import json
import re
import os
from typing import Optional, Dict

try:
    from groq import Groq
except ImportError:
    print("[!] groq package not installed.")
    Groq = None


# ============================================================
# CONFIG
# ============================================================

VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
ANALYSIS_INTERVAL = 3.0  # Seconds between API calls (rate limit/cost)
FRAME_WIDTH = 640        # Resize for faster upload
MAX_RETRIES = 5


# ============================================================
# VISION NAVIGATOR
# ============================================================

class VisionNavigator:
    """
    Background service that analyzes rover video feed using VLM.
    """
    
    def __init__(self, api_key: str, stream_url: str):
        if Groq is None:
            raise ImportError("groq package required")
            
        self.client = Groq(api_key=api_key)
        self.stream_url = stream_url
        self.running = False
        self.thread: Optional[threading.Thread] = None
        
        # Shared state
        self.latest_advice = {
            "status": "UNKNOWN",
            "steering": "STOP",
            "reason": "Initializing...",
            "timestamp": 0
        }
        self.last_analysis_time = 0.0
        self.frame_count = 0
        self.error_count = 0
    
    def start(self):
        """Start the background analysis thread."""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self.thread.start()
        print(f"[VISION] Started. Stream: {self.stream_url}")
    
    def stop(self):
        """Stop the background thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        print("[VISION] Stopped.")
    
    def get_latest_advice(self) -> Dict:
        """Get the most recent analysis result."""
        return self.latest_advice
    
    def _analysis_loop(self):
        """Main loop: Capture -> Encode -> Analyze -> Update."""
        cap = cv2.VideoCapture(self.stream_url)
        
        # Wait for stream to open
        retries = 0
        while not cap.isOpened() and retries < MAX_RETRIES:
            print(f"[VISION] Connecting to stream... (Attempt {retries+1})")
            time.sleep(2)
            cap.open(self.stream_url)
            retries += 1
            
        if not cap.isOpened():
            print("[VISION] Failed to connect to video stream.")
            self.latest_advice["reason"] = "Stream connection failed"
            self.running = False
            return
            
        print("[VISION] Stream connected!")
        
        while self.running:
            # 1. Capture Frame
            ret, frame = cap.read()
            if not ret:
                print("[VISION] Failed to read frame.")
                self.error_count += 1
                time.sleep(1)
                if self.error_count > 10:
                    # Reconnect
                    cap.release()
                    cap.open(self.stream_url)
                    self.error_count = 0
                continue
            
            self.frame_count += 1
            
            # 2. Check Interval
            now = time.time()
            if (now - self.last_analysis_time) >= ANALYSIS_INTERVAL:
                # 3. Analyze Frame
                try:
                    advice = self._analyze_frame(frame)
                    self.latest_advice = advice
                    self.last_analysis_time = now
                    print(f"[VISION] Update: {advice.get('status')} | {advice.get('steering')}")
                    
                except Exception as e:
                    print(f"[VISION] Analysis error: {e}")
            
            # Flush stream buffer (read quickly to avoid lag)
            # Simple way: just read in a tight loop in a separate thread, 
            # or grab multiple frames if buffer is full.
            # Here we rely on loop speed, but VLM call is blocking?
            # NO: VLM call should block THIS thread, but we create a new thread for it?
            # Actually, `_analyze_frame` is synchronous here.
            # While analyzing, the stream buffer fills up.
            # Fix: Release and re-open? Or grab 5 frames to clear buffer?
            for _ in range(5):
                cap.grab()
            
            time.sleep(0.1)
        
        cap.release()
    
    def _analyze_frame(self, frame) -> Dict:
        """Send frame to Groq Vision API."""
        # Resize
        h, w = frame.shape[:2]
        if w > FRAME_WIDTH:
            scale = FRAME_WIDTH / w
            new_h = int(h * scale)
            frame = cv2.resize(frame, (FRAME_WIDTH, new_h))
        
        # Encode to JPEG -> Base64
        _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        base64_image = base64.b64encode(buffer).decode('utf-8')
        
        # Data URL
        image_url = f"data:image/jpeg;base64,{base64_image}"
        
        # Prompt
        prompt = """
        You are driving an agricultural rover between crop rows.
        Analyze the image and provide navigation advice.
        
        Task:
        1. Identify the crop rows (obstacles) and the clear path (dirt/ground).
        2. Determine if the path is SAFE (clear for at least 2 meters).
        3. Recommend a steering action: FORWARD, LEFT, RIGHT, or STOP.
        4. Provide a very brief reason (max 10 words).
        
        Output valid JSON only:
        {
            "status": "SAFE" | "OBSTACLE" | "PATH_BLOCKED",
            "steering": "FORWARD" | "LEFT" | "RIGHT" | "STOP",
            "reason": "..."
        }
        """
        
        # API Call
        response = self.client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}}
                    ]
                }
            ],
            temperature=0.1,
            max_tokens=128
        )
        
        content = response.choices[0].message.content
        
        # Parse JSON — robust extraction handling preamble text from VLM
        result = self._extract_json(content)
        if result:
            result["timestamp"] = time.time()
            return result
        
        print(f"[VISION] JSON Parse Error. Raw: {content}")
        return {
            "status": "ERROR",
            "steering": "STOP",
            "reason": "VLM output parsing failed",
            "timestamp": time.time()
        }
    
    @staticmethod
    def _extract_json(text: str) -> Optional[Dict]:
        """Extract JSON from VLM response using multiple strategies."""
        if not text:
            return None
        
        # Strategy 1: Fenced code block (```json ... ``` or ``` ... ```)
        if "```" in text:
            try:
                if "```json" in text:
                    block = text.split("```json")[1].split("```")[0].strip()
                else:
                    block = text.split("```")[1].split("```")[0].strip()
                return json.loads(block)
            except (json.JSONDecodeError, IndexError):
                pass
        
        # Strategy 2: Find JSON object with regex (handles preamble text)
        json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Strategy 3: Find nested JSON object (for multi-line with indentation)
        json_match = re.search(r'\{.*?"status".*?"steering".*?"reason".*?\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Strategy 4: Raw parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            return None
