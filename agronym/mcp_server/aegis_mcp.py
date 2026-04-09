"""
============================================================
AEGIS MCP SERVER - Model Context Protocol Tool Server
============================================================

Aggregates all rover telemetry (GPS, accelerometer, ultrasonic, vision)
and exposes MCP-compatible tools for LLM interaction.

Tools:
- get_rover_telemetry(): Full sensor snapshot
- move_rover(left, right, duration_ms): Motor control with safety
- pivot_rover(angle_degrees): Precision turn
- emergency_stop(): Immediate halt
- get_lane_status(): Crop lane detection status

============================================================
"""

import asyncio
import json
import time
import socket
from typing import Any, Dict, Optional
from dataclasses import dataclass, field


# ============================================================
# CONFIG
# ============================================================

PHONE_IP = "100.124.219.16"

# Ports (same as mac_relay.py)
MOTOR_PORT       = 8000
ACCEL_PORT       = 8001
GPS_PORT         = 8002
ULTRASONIC_PORT  = 8004

# Safety thresholds
EMERGENCY_DIST_CM = 15
MAX_SPEED = 255
MAX_DURATION_MS = 5000  # Max duration for a single move command

# Connection Stability (matches mac_relay.py to prevent app crash)
RECONNECT_EVERY  = 10.0          # Reconnect every 10 seconds
MAX_CMDS_PER_CONN = 15           # Max commands per connection
SEND_TIMEOUT     = 0.5


# ============================================================
# TELEMETRY STATE
# ============================================================

@dataclass
class AegisTelemetry:
    """Aggregated telemetry from all sensors."""
    
    # GPS
    lat: float = 0.0
    lon: float = 0.0
    alt: float = 0.0
    speed: float = 0.0
    gps_age: float = -1.0
    
    # Accelerometer
    accel_x: float = 0.0
    accel_y: float = 0.0
    accel_z: float = 0.0
    accel_age: float = -1.0
    
    # Ultrasonic
    us_left: int = 400
    us_middle: int = 400
    us_right: int = 400
    us_age: float = -1.0
    
    # Heading
    heading: float = 0.0
    heading_valid: bool = False
    
    # Vision
    vision_status: str = "UNKNOWN"
    vision_steering: str = "STOP"
    vision_reason: str = ""
    vision_age: float = -1.0
    
    # Status
    mode: str = "IDLE"
    safety_active: bool = False
    
    def to_dict(self) -> dict:
        return {
            "gps": {"lat": self.lat, "lon": self.lon, "alt": self.alt, 
                    "speed_mps": self.speed, "age_sec": round(self.gps_age, 2)},
            "accelerometer": {"x": round(self.accel_x, 3), "y": round(self.accel_y, 3), 
                             "z": round(self.accel_z, 3), "age_sec": round(self.accel_age, 2)},
            "ultrasonic_cm": {"left": self.us_left, "middle": self.us_middle, 
                             "right": self.us_right, "age_sec": round(self.us_age, 2)},
            "vision": {"status": self.vision_status, "steering": self.vision_steering,
                      "reason": self.vision_reason, "age_sec": round(self.vision_age, 2)},
            "heading_deg": round(self.heading, 1),
            "heading_valid": self.heading_valid,
            "mode": self.mode,
            "safety_active": self.safety_active,
            "timestamp": time.time()
        }


# ============================================================
# MCP TOOL DEFINITIONS
# ============================================================

MCP_TOOLS = [
    {
        "name": "get_rover_telemetry",
        "description": "Get the current state of all rover sensors: GPS position, accelerometer readings, ultrasonic distances (left/middle/right in cm), heading, and operational mode.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "move_rover",
        "description": "Move the rover by setting left and right motor speeds. Positive values = forward, negative = reverse. Max speed is 255. Duration is in milliseconds (max 5000ms). The rover will automatically stop after the duration. SAFETY: Movement is blocked if any ultrasonic sensor reads < 15cm.",
        "parameters": {
            "type": "object",
            "properties": {
                "left_speed": {
                    "type": "integer",
                    "description": "Left motor speed (-255 to 255)",
                    "minimum": -255,
                    "maximum": 255
                },
                "right_speed": {
                    "type": "integer",
                    "description": "Right motor speed (-255 to 255)",
                    "minimum": -255,
                    "maximum": 255
                },
                "duration_ms": {
                    "type": "integer",
                    "description": "Duration in milliseconds (max 5000)",
                    "minimum": 100,
                    "maximum": 5000
                }
            },
            "required": ["left_speed", "right_speed", "duration_ms"]
        }
    },
    {
        "name": "pivot_rover",
        "description": "Pivot (turn in place) the rover by the specified angle in degrees. Positive = clockwise/right, negative = counter-clockwise/left. Uses differential drive (one side forward, other reverse). Pivots at a fixed speed of 150.",
        "parameters": {
            "type": "object",
            "properties": {
                "angle_degrees": {
                    "type": "number",
                    "description": "Angle to turn (-180 to 180 degrees)",
                    "minimum": -180,
                    "maximum": 180
                }
            },
            "required": ["angle_degrees"]
        }
    },
    {
        "name": "emergency_stop",
        "description": "Immediately stop all rover motors. Use this when there is immediate danger or if the rover needs to halt. This overrides all other commands.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "get_lane_status",
        "description": "Get the crop lane detection status. Returns lane width, center offset, and whether the lane is safe for passage. Rover dimensions: 70cm length × 50cm width, minimum safe lane width is 60cm.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]


# ============================================================
# AEGIS MCP SERVER
# ============================================================

class AegisMCPServer:
    """
    MCP Tool Server for the Aegis rover navigation system.
    
    Aggregates sensor data and provides tool execution for LLM clients.
    """
    
    def __init__(self, phone_ip: str = "127.0.0.1"):
        self.phone_ip = phone_ip
        self.telemetry = AegisTelemetry()
        self.motor_sock: Optional[socket.socket] = None
        self.is_moving = False
        self.is_moving = False
        self.lane_status: Dict = {}
        
        # Connection stats
        self.connection_start = 0.0
        self.commands_sent = 0
        self.reconnect_count = 0
        self.last_cmd_sent = ""
        self.last_cmd_time = 0.0
        
        # Sensor listener tasks
        self._tasks = []
        self._running = False
    
    async def start(self):
        """Start sensor listeners and MCP server."""
        self._running = True
        print("[MCP] Starting Aegis MCP Server...")
        
        # Connect to motor port
        self._connect_motor()
        
        # Start sensor listeners
        self._tasks = [
            asyncio.create_task(self._listen_ultrasonic()),
            asyncio.create_task(self._listen_gps()),
            asyncio.create_task(self._listen_accel()),
        ]
        
        print("[MCP] Server ready. Tools available:")
        for tool in MCP_TOOLS:
            print(f"  → {tool['name']}: {tool['description'][:60]}...")
    
    async def stop(self):
        """Stop all listeners and cleanup."""
        self._running = False
        
        # Send stop command
        self._send_motor("M:0,0")
        
        # Cancel tasks
        for task in self._tasks:
            task.cancel()
        
        # Close motor socket
        if self.motor_sock:
            try:
                self.motor_sock.close()
            except:
                pass
        
        print("[MCP] Server stopped.")
    
    def get_tools(self) -> list:
        """Return MCP tool definitions."""
        return MCP_TOOLS
    
    async def execute_tool(self, tool_name: str, arguments: dict) -> dict:
        """
        Execute an MCP tool and return the result.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments
            
        Returns:
            Dict with 'success' bool and 'result' data
        """
        try:
            if tool_name == "get_rover_telemetry":
                return {"success": True, "result": self.telemetry.to_dict()}
            
            elif tool_name == "move_rover":
                return await self._do_move(
                    arguments.get("left_speed", 0),
                    arguments.get("right_speed", 0),
                    arguments.get("duration_ms", 1000)
                )
            
            elif tool_name == "pivot_rover":
                return await self._do_pivot(arguments.get("angle_degrees", 0))
            
            elif tool_name == "emergency_stop":
                return self._do_emergency_stop()
            
            elif tool_name == "get_lane_status":
                return {"success": True, "result": self.lane_status}
            
            else:
                return {"success": False, "error": f"Unknown tool: {tool_name}"}
                
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    # ----- Tool Implementations -----
    
    async def _do_move(self, left: int, right: int, duration_ms: int) -> dict:
        """Execute move_rover tool."""
        # Safety check
        min_dist = min(self.telemetry.us_left, self.telemetry.us_middle, self.telemetry.us_right)
        if min_dist < EMERGENCY_DIST_CM:
            # Only block forward motion
            if left > 0 or right > 0:
                return {
                    "success": False,
                    "error": f"SAFETY BLOCK: Obstacle at {min_dist}cm (< {EMERGENCY_DIST_CM}cm threshold). Cannot move forward."
                }
        
        # Clamp values
        left = max(-MAX_SPEED, min(MAX_SPEED, left))
        right = max(-MAX_SPEED, min(MAX_SPEED, right))
        duration_ms = max(100, min(MAX_DURATION_MS, duration_ms))
        
        # Send motor command
        cmd = f"M:{left},{right}"
        self._send_motor(cmd)
        self.is_moving = True
        
        # Wait for duration
        await asyncio.sleep(duration_ms / 1000.0)
        
        # Stop
        self._send_motor("M:0,0")
        self.is_moving = False
        
        return {
            "success": True,
            "result": {
                "moved": True,
                "left_speed": left,
                "right_speed": right,
                "duration_ms": duration_ms,
                "final_position": {
                    "lat": self.telemetry.lat,
                    "lon": self.telemetry.lon
                }
            }
        }
    
    async def _do_pivot(self, angle: float) -> dict:
        """Execute pivot_rover tool."""
        # Estimate pivot duration (rough: ~2ms per degree at speed 150)
        duration_ms = abs(angle) * 20  # 20ms per degree
        duration_ms = max(200, min(5000, duration_ms))
        
        pivot_speed = 150
        
        if angle > 0:
            # Clockwise: left forward, right backward
            self._send_motor(f"M:{pivot_speed},{-pivot_speed}")
        else:
            # Counter-clockwise: left backward, right forward
            self._send_motor(f"M:{-pivot_speed},{pivot_speed}")
        
        await asyncio.sleep(duration_ms / 1000.0)
        self._send_motor("M:0,0")
        
        return {
            "success": True,
            "result": {
                "pivoted": True,
                "angle_degrees": angle,
                "duration_ms": duration_ms,
                "heading_after": self.telemetry.heading
            }
        }
    
    def _do_emergency_stop(self) -> dict:
        """Execute emergency_stop tool."""
        self._send_motor("M:0,0")
        self._send_motor("M:0,0")
        self._send_motor("M:0,0")
        self.is_moving = False
        
        return {
            "success": True,
            "result": {"stopped": True, "reason": "LLM-triggered emergency stop"}
        }
    
    # ----- Motor Communication -----
    
    def _connect_motor(self):
        """Connect to motor TCP port with retry logic."""
        # Clean up old socket if it exists
        if self.motor_sock:
            try:
                self.motor_sock.shutdown(socket.SHUT_RDWR)
                self.motor_sock.close()
            except:
                pass
            self.motor_sock = None
            
        time.sleep(0.1)
        
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(SEND_TIMEOUT)
            sock.connect((self.phone_ip, MOTOR_PORT))
            
            self.motor_sock = sock
            self.connection_start = time.time()
            self.commands_sent = 0
            self.reconnect_count += 1
            print(f"[MCP] Motor connected (Reconnect #{self.reconnect_count})")
        except Exception as e:
            print(f"[MCP] Motor connection failed: {e}")
            self.motor_sock = None
            
    def _should_reconnect(self) -> bool:
        """Check if we should force a reconnection."""
        now = time.time()
        if (now - self.connection_start) > RECONNECT_EVERY:
            return True
        if self.commands_sent >= MAX_CMDS_PER_CONN:
            return True
        return False
    
    def _send_motor(self, cmd: str):
        """Send command to motor port with auto-reconnect."""
        now = time.time()
        
        # Skip duplicate stops to reduce traffic
        if cmd == "M:0,0" and self.last_cmd_sent == "M:0,0":
            return
            
        # Check if we need to rotate the connection
        if self.motor_sock and self._should_reconnect():
            # print("[MCP] Rotating connection...")
            self._connect_motor()
        
        if not self.motor_sock:
            self._connect_motor()
        
        if self.motor_sock:
            try:
                self.motor_sock.sendall((cmd + "\n").encode())
                
                # Update stats
                self.last_cmd_sent = cmd
                self.last_cmd_time = now
                self.commands_sent += 1
                
            except Exception as e:
                print(f"[MCP] Motor send error: {e}")
                self.motor_sock = None
    
    # ----- Sensor Listeners -----
    
    async def _listen_ultrasonic(self):
        """Listen for ultrasonic data."""
        while self._running:
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(self.phone_ip, ULTRASONIC_PORT),
                    timeout=5.0
                )
                while self._running:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data:
                        break
                    line = data.decode().strip()
                    if line.startswith("US:"):
                        parts = line[3:].split(",")
                        if len(parts) >= 3:
                            self.telemetry.us_left = int(parts[0].strip())
                            self.telemetry.us_middle = int(parts[1].strip())
                            self.telemetry.us_right = int(parts[2].strip())
                            self.telemetry.us_age = 0.0
                            
                            # Safety interlock
                            min_dist = min(self.telemetry.us_left, self.telemetry.us_middle, self.telemetry.us_right)
                            if min_dist < EMERGENCY_DIST_CM and self.is_moving:
                                self._do_emergency_stop()
                                self.telemetry.safety_active = True
                            else:
                                self.telemetry.safety_active = False
                
                writer.close()
            except (asyncio.TimeoutError, Exception) as e:
                pass
            await asyncio.sleep(1.0)
    
    async def _listen_gps(self):
        """Listen for GPS data."""
        while self._running:
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(self.phone_ip, GPS_PORT),
                    timeout=5.0
                )
                while self._running:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data:
                        break
                    line = data.decode().strip()
                    if line.startswith("GPS:"):
                        parts = line[4:].split(",")
                        if len(parts) >= 4:
                            self.telemetry.lat = float(parts[0].strip())
                            self.telemetry.lon = float(parts[1].strip())
                            self.telemetry.alt = float(parts[2].strip())
                            self.telemetry.speed = float(parts[3].strip())
                            self.telemetry.gps_age = 0.0
                
                writer.close()
            except (asyncio.TimeoutError, Exception):
                pass
            await asyncio.sleep(1.0)
    
    async def _listen_accel(self):
        """Listen for accelerometer data."""
        while self._running:
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(self.phone_ip, ACCEL_PORT),
                    timeout=5.0
                )
                while self._running:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data:
                        break
                    line = data.decode().strip()
                    if line.startswith("ACCEL:"):
                        parts = line[6:].split(",")
                        if len(parts) >= 3:
                            self.telemetry.accel_x = float(parts[0].strip())
                            self.telemetry.accel_y = float(parts[1].strip())
                            self.telemetry.accel_z = float(parts[2].strip())
                            self.telemetry.accel_age = 0.0
                
                writer.close()
            except (asyncio.TimeoutError, Exception):
                pass
            await asyncio.sleep(1.0)
    
    def update_lane_status(self, status: dict):
        """Update lane detection status from external source."""
        self.lane_status = status
