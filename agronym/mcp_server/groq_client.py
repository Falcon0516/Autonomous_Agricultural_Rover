"""
============================================================
GROQ LLM CLIENT - Llama 3.1 70B Tool-Use Integration
============================================================

Connects to Groq API with Llama 3.1 70B for intelligent
rover navigation decisions using tool-calling.

============================================================
"""

import os
import json
import time
from typing import Dict, List, Optional
from collections import deque

try:
    from groq import Groq
except ImportError:
    print("[!] groq package not installed. Run: pip install groq")
    Groq = None


# ============================================================
# CONFIG
# ============================================================

MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1024
TEMPERATURE = 0.1          # Low temperature for deterministic decisions
MAX_HISTORY = 10            # Keep last 10 messages for context
DECISION_INTERVAL = 0.5     # Minimum seconds between LLM calls
MAX_RETRIES = 2             # Retries on tool_use_failed errors


# ============================================================
# SYSTEM PROMPT LOADER
# ============================================================

def load_system_prompt(path: str = None) -> str:
    """Load system prompt from file."""
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "system_prompt.txt")
    
    try:
        with open(path, "r") as f:
            return f.read()
    except FileNotFoundError:
        print(f"[!] System prompt not found: {path}")
        return "You are an intelligent rover navigation assistant."


# ============================================================
# GROQ CLIENT
# ============================================================

class GroqNavigator:
    """
    LLM-based navigator using Groq's Llama 3.1 70B.
    
    Flow:
    1. Receives sensor telemetry as formatted user messages
    2. Sends to LLM with tool definitions
    3. Parses tool-call responses
    4. Returns structured commands for MCP server execution
    """
    
    def __init__(self, api_key: str = None, system_prompt_path: str = None):
        if Groq is None:
            raise ImportError("groq package is required. Install with: pip install groq")
        
        self.api_key = api_key or os.environ.get("GROQ_API_KEY_LLM", "") or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY_LLM (or GROQ_API_KEY) must be set (env var or constructor arg)")
        
        self.client = Groq(api_key=self.api_key)
        self.system_prompt = load_system_prompt(system_prompt_path)
        
        # Conversation history
        self.history: deque = deque(maxlen=MAX_HISTORY)
        
        # Rate limiting
        self.last_call_time = 0.0
        self.total_calls = 0
        self.total_tokens = 0
        
        print(f"[LLM] Groq client initialized (model: {MODEL})")
    
    def get_navigation_decision(self, telemetry: dict, 
                                 tools: list,
                                 context: str = "") -> List[Dict]:
        """
        Get navigation decision from LLM based on current telemetry.
        
        Args:
            telemetry: Current sensor telemetry dict
            tools: MCP tool definitions
            context: Additional context (e.g., mission objective)
            
        Returns:
            List of tool calls to execute, each with 'name' and 'arguments'
        """
        # Rate limiting
        now = time.time()
        if (now - self.last_call_time) < DECISION_INTERVAL:
            return []
        
        # Format telemetry as user message
        user_msg = self._format_telemetry_message(telemetry, context)
        
        # Build messages
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add history
        for msg in self.history:
            messages.append(msg)
        
        # Add current telemetry
        messages.append({"role": "user", "content": user_msg})
        
        # Convert MCP tools to Groq format
        groq_tools = self._convert_tools(tools)
        
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=groq_tools,
                    tool_choice="auto",
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                )
                
                self.last_call_time = time.time()
                self.total_calls += 1
                if response.usage:
                    self.total_tokens += response.usage.total_tokens
                
                # Parse response
                tool_calls = self._parse_response(response)
                
                # Store in history
                self.history.append({"role": "user", "content": user_msg})
                if response.choices[0].message.content:
                    self.history.append({
                        "role": "assistant", 
                        "content": response.choices[0].message.content
                    })
                
                return tool_calls
                
            except Exception as e:
                error_str = str(e)
                # Retry on tool_use_failed (malformed tool call from model)
                if 'tool_use_failed' in error_str and attempt < MAX_RETRIES:
                    print(f"[LLM] Tool call format error (retry {attempt+1}/{MAX_RETRIES})")
                    # Remove last history entry to clear corrupted context
                    if self.history:
                        self.history.pop()
                    continue
                
                print(f"[LLM] Error: {e}")
                return []
    
    def report_tool_result(self, tool_name: str, result: dict):
        """
        Report tool execution result back to LLM for context.
        
        Args:
            tool_name: Name of executed tool
            result: Tool execution result
        """
        result_msg = f"Tool '{tool_name}' result: {json.dumps(result, indent=2)}"
        self.history.append({"role": "user", "content": result_msg})
    
    def _format_telemetry_message(self, telemetry: dict, context: str = "") -> str:
        """Format telemetry data into a clear user message."""
        parts = [
            "CURRENT ROVER STATUS:",
            f"  GPS: ({telemetry.get('gps', {}).get('lat', 0):.6f}, "
            f"{telemetry.get('gps', {}).get('lon', 0):.6f})",
            f"  Speed: {telemetry.get('gps', {}).get('speed_mps', 0):.2f} m/s",
            f"  Heading: {telemetry.get('heading_deg', 0):.1f}°",
            "",
            "ULTRASONIC SENSORS (cm):",
            f"  Left (-45°):  {telemetry.get('ultrasonic_cm', {}).get('left', 400)} cm",
            f"  Middle (0°):  {telemetry.get('ultrasonic_cm', {}).get('middle', 400)} cm",
            f"  Right (+45°): {telemetry.get('ultrasonic_cm', {}).get('right', 400)} cm",
            "",
            "VISION SYSTEM REPORT:",
            f"  Status: {telemetry.get('vision', {}).get('status', 'UNKNOWN')}",
            f"  Reason: {telemetry.get('vision', {}).get('reason', 'Initializing')}",
            f"  Advice: {telemetry.get('vision', {}).get('steering', 'STOP')}",
            f"  Age: {telemetry.get('vision', {}).get('age_sec', 999)} sec",
            "",
            f"Safety Active: {telemetry.get('safety_active', False)}",
            f"Mode: {telemetry.get('mode', 'IDLE')}",
        ]
        
        if context:
            parts.insert(0, f"MISSION: {context}")
            parts.insert(1, "")
        
        return "\n".join(parts)
    
    def _convert_tools(self, mcp_tools: list) -> list:
        """Convert MCP tool definitions to Groq/OpenAI function format."""
        groq_tools = []
        for tool in mcp_tools:
            groq_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"]
                }
            })
        return groq_tools
    
    def _parse_response(self, response) -> List[Dict]:
        """Parse Groq response into tool calls."""
        tool_calls = []
        
        message = response.choices[0].message
        
        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                    tool_calls.append({
                        "name": tc.function.name,
                        "arguments": args
                    })
                    print(f"[LLM] Tool call: {tc.function.name}({args})")
                except json.JSONDecodeError:
                    print(f"[LLM] Failed to parse tool args: {tc.function.arguments}")
        
        if message.content:
            print(f"[LLM] Says: {message.content[:200]}")
        
        return tool_calls
    
    def get_stats(self) -> dict:
        """Get LLM usage statistics."""
        return {
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "estimated_cost": self.total_tokens * 0.00000059,  # Groq pricing
        }
