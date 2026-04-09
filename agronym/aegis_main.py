"""
============================================================
 AEGIS MAIN - UNIFIED NAVIGATION SYSTEM (v3.0)
============================================================

Combines the stability of Mac Relay (v2.0) with the intelligence of Aegis LLM.
Uses the EXACT connection logic from mac_relay.py to prevent Android app crashes.

Architecture:
- Port 8000: Motor Command Outbox (TCP) - Aggressive Reconnect
- Port 8001: Accelerometer Telemetry Inbox (TCP)
- Port 8002: GPS Telemetry Inbox (TCP)
- Port 8004: Ultrasonic Sensor Inbox (TCP)
- Port 8080: WebSocket Server (Browser UI)

Features:
- PID-based straight-line assist (from mac_relay)
- Precision 90° pivot turns (from mac_relay)
- Autonomous graph navigation (from mac_relay)
- LLM Agentic Navigation (from Aegis)
- Ultrasonic safety interlocks

============================================================
"""

import asyncio
import websockets
import socket
import sys
import time
import json
import os
from dataclasses import dataclass, field
from typing import Optional, Callable
from collections import deque
from dotenv import load_dotenv

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from navigation import (
    NavGraph, NavigationController, GPSFilter, HeadingCalculator,
    haversine_distance, haversine_bearing, angle_difference
)
from mcp_server.groq_client import GroqNavigator
from vision_navigator import VisionNavigator

# ============================================================
# CONFIG
# ============================================================
PHONE_IP         = "100.124.219.16"

# Ports
MOTOR_PORT       = 8000   # Motor commands OUT
ACCEL_PORT       = 8001   # Accelerometer data IN
GPS_PORT         = 8002   # GPS data IN
ULTRASONIC_PORT  = 8004   # Ultrasonic data IN
WEBSOCKET_PORT   = 8080   # Browser WebSocket

# Timing & Connection Stability (Copied from mac_relay.py)
MIN_CMD_INTERVAL = 0.05          # 50ms between commands
RECONNECT_EVERY  = 10.0          # Reconnect every 10 seconds
MAX_CMDS_PER_CONN = 15           # Max commands per connection
SEND_TIMEOUT     = 0.5           # Timeout for send operations
SENSOR_TIMEOUT   = 1.0           # Emergency stop if no sensor data

# Ultrasonic safety thresholds (cm)
US_EMERGENCY_DIST = 15
US_SLOW_DIST      = 50
US_SLOW_FACTOR    = 0.5

# Motor constants
BASE_SPEED       = 200
MAX_SPEED        = 255
PIVOT_SPEED      = 150

# LLM Config
LLM_LOOP_HZ = 0.5  # Slower for LLM (every 2s)
MISSION_CONTEXT = "Navigate between crop rows, staying centered in the lane. Avoid all obstacles."

# ============================================================
# PID CONTROLLER (From mac_relay.py)
# ============================================================
class PIDController:
    def __init__(self, kp: float = 2.0, ki: float = 0.0, kd: float = 0.5):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = 0.0
    
    def compute(self, error: float, current_time: float = None) -> float:
        if current_time is None:
            current_time = time.time()
        
        dt = current_time - self.last_time if self.last_time > 0 else 0.05
        dt = max(dt, 0.01)
        
        p_term = self.kp * error
        self.integral += error * dt
        self.integral = max(-50, min(50, self.integral))
        i_term = self.ki * self.integral
        derivative = (error - self.last_error) / dt
        d_term = self.kd * derivative
        
        self.last_error = error
        self.last_time = current_time
        
        return p_term + i_term + d_term
    
    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = 0.0

# ============================================================
# ACCELEROMETER FILTER (From mac_relay.py)
# ============================================================
class AccelFilter:
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.x_history: deque = deque(maxlen=window_size)
        self.y_history: deque = deque(maxlen=window_size)
        self.z_history: deque = deque(maxlen=window_size)
    
    def update(self, x: float, y: float, z: float) -> tuple:
        self.x_history.append(x)
        self.y_history.append(y)
        self.z_history.append(z)
        return (
            sum(self.x_history) / len(self.x_history),
            sum(self.y_history) / len(self.y_history),
            sum(self.z_history) / len(self.z_history)
        )

# ============================================================
# ROVER STATE (Unified)
# ============================================================
@dataclass
class RoverState:
    """Centralized state for the rover (Unified Aegis + Relay)."""
    
    # Connection state
    phone_sock: socket.socket = None
    connection_start: float = 0.0
    commands_sent: int = 0
    total_commands: int = 0
    reconnect_count: int = 0
    last_cmd_time: float = 0.0
    last_cmd_sent: str = ""
    
    # GPS data
    current_lat: float = 0.0
    current_lon: float = 0.0
    current_alt: float = 0.0
    current_speed: float = 0.0
    gps_last_update: float = 0.0
    
    # Accelerometer data
    accel_x: float = 0.0
    accel_y: float = 0.0
    accel_z: float = 0.0
    accel_last_update: float = 0.0
    
    # Ultrasonic data (cm)
    ultrasonic_l: int = 400
    ultrasonic_m: int = 400
    ultrasonic_r: int = 400
    ultrasonic_last_update: float = 0.0
    ultrasonic_safety_active: bool = False
    
    # Heading & navigation
    current_heading: float = 0.0
    heading_valid: bool = False
    target_heading: Optional[float] = None
    heading_locked: bool = False
    
    # Operating mode
    mode: str = "AEGIS"  # AEGIS (LLM) by default
    
    # Components
    pid: PIDController = field(default_factory=PIDController)
    accel_filter: AccelFilter = field(default_factory=AccelFilter)
    gps_filter: GPSFilter = field(default_factory=GPSFilter)
    heading_calc: HeadingCalculator = field(default_factory=HeadingCalculator)
    nav_graph: NavGraph = field(default_factory=NavGraph)
    nav_controller: NavigationController = None
    
    # LLM & Vision
    llm: GroqNavigator = None
    vision: VisionNavigator = None
    
    # WebSocket clients
    ws_clients: set = field(default_factory=set)
    
    def __post_init__(self):
        self.nav_controller = NavigationController(self.nav_graph)
    
    # ----- TCP CONNECTION MANAGEMENT (Copied form mac_relay.py) -----
    
    def create_connection(self) -> bool:
        """Create new TCP connection to motor port."""
        if self.phone_sock:
            try:
                self.phone_sock.shutdown(socket.SHUT_RDWR)
            except:
                pass
            try:
                self.phone_sock.close()
            except:
                pass
            self.phone_sock = None
        
        time.sleep(0.1)
        
        try:
            # print(f"[TCP] Reconnect #{self.reconnect_count + 1} to {PHONE_IP}:{MOTOR_PORT}")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(SEND_TIMEOUT)
            sock.connect((PHONE_IP, MOTOR_PORT))
            
            self.phone_sock = sock
            self.connection_start = time.time()
            self.commands_sent = 0
            self.reconnect_count += 1
            return True
        except Exception as e:
            print(f"[TCP] Connection failed: {e}")
            self.phone_sock = None
            return False
            
    def should_reconnect(self) -> bool:
        now = time.time()
        if (now - self.connection_start) > RECONNECT_EVERY:
            return True
        if self.commands_sent >= MAX_CMDS_PER_CONN:
            return True
        return False
    
    def send_motor_command(self, left: int, right: int) -> bool:
        cmd = f"M:{left},{right}"
        return self.send_command(cmd)
    
    def send_command(self, cmd: str) -> bool:
        now = time.time()
        
        if (now - self.last_cmd_time) < MIN_CMD_INTERVAL:
            return False
        
        if cmd == "M:0,0" and self.last_cmd_sent == "M:0,0":
            return False
        
        if self.should_reconnect():
            self.create_connection()
        
        if not self.phone_sock:
            if not self.create_connection():
                return False
        
        try:
            payload = (cmd + "\n").encode()
            self.phone_sock.sendall(payload)
            try:
                self.phone_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except:
                pass
            
            self.last_cmd_time = now
            self.last_cmd_sent = cmd
            self.commands_sent += 1
            self.total_commands += 1
            # print(f"[→] {cmd}")
            return True
        except socket.timeout:
            print(f"[!] TIMEOUT - forcing reconnect...")
            self.phone_sock = None
            self.create_connection()
            return False
        except Exception as e:
            print(f"[!] Send error: {e}")
            self.phone_sock = None
            return False

    # ----- MOTION CONTROL -----
    def drive_with_correction(self, base_speed: int = None) -> bool:
        if base_speed is None: base_speed = BASE_SPEED
        if not self.heading_locked or self.target_heading is None:
            return self.send_motor_command(base_speed, base_speed)
        
        error = angle_difference(self.target_heading, self.current_heading)
        correction = self.pid.compute(error)
        correction = max(-50, min(50, correction))
        left_speed = max(-MAX_SPEED, min(MAX_SPEED, int(base_speed + correction)))
        right_speed = max(-MAX_SPEED, min(MAX_SPEED, int(base_speed - correction)))
        return self.send_motor_command(left_speed, right_speed)

    def lock_heading(self):
        self.target_heading = self.current_heading
        self.heading_locked = True
        self.pid.reset()
        print(f"[NAV] Heading locked at {self.current_heading:.1f}")

    def unlock_heading(self):
        self.heading_locked = False
        self.target_heading = None

    def pivot(self, target_angle: float) -> bool:
        self.target_heading = (self.current_heading + target_angle) % 360
        self.heading_locked = True
        self.pid.reset()
        return True

    def is_pivot_complete(self) -> bool:
        if not self.heading_locked or self.target_heading is None: return True
        error = abs(angle_difference(self.target_heading, self.current_heading))
        return error < 3.0

    def execute_pivot_step(self) -> bool:
        if self.is_pivot_complete():
            self.send_motor_command(0, 0)
            self.unlock_heading()
            return True
        error = angle_difference(self.target_heading, self.current_heading)
        if error > 0: self.send_motor_command(PIVOT_SPEED, -PIVOT_SPEED)
        else: self.send_motor_command(-PIVOT_SPEED, PIVOT_SPEED)
        return False

    def emergency_stop(self, reason: str = ""):
        print(f"[!!!] EMERGENCY STOP: {reason}")
        self.mode = "STOPPED"
        self.heading_locked = False
        for _ in range(3):
            self.send_motor_command(0, 0)
            time.sleep(0.05)

    # ----- SENSOR UPDATES -----
    def update_gps(self, lat: float, lon: float, alt: float, speed: float):
        now = time.time()
        filtered_lat, filtered_lon = self.gps_filter.update(lat, lon)
        self.current_lat = filtered_lat
        self.current_lon = filtered_lon
        self.current_alt = alt
        self.current_speed = speed
        self.gps_last_update = now
        heading, valid = self.heading_calc.update(filtered_lat, filtered_lon, now, speed)
        if valid:
            self.current_heading = heading
            self.heading_valid = True

    def update_accel(self, x: float, y: float, z: float):
        now = time.time()
        fx, fy, fz = self.accel_filter.update(x, y, z)
        self.accel_x = fx
        self.accel_y = fy
        self.accel_z = fz
        self.accel_last_update = now

    def update_ultrasonic(self, l: int, m: int, r: int):
        self.ultrasonic_l = l
        self.ultrasonic_m = m
        self.ultrasonic_r = r
        self.ultrasonic_last_update = time.time()
        self.check_ultrasonic_safety()

    def check_ultrasonic_safety(self):
        min_dist = min(self.ultrasonic_l, self.ultrasonic_m, self.ultrasonic_r)
        if min_dist < US_EMERGENCY_DIST:
            if not self.ultrasonic_safety_active:
                self.ultrasonic_safety_active = True
                print(f"[SAFETY] Obstacle at {min_dist}cm! Stopping.")
                self.emergency_stop(f"Ultrasonic safety: {min_dist}cm")
        elif min_dist >= US_EMERGENCY_DIST + 10:
            if self.ultrasonic_safety_active:
                self.ultrasonic_safety_active = False
                print(f"[SAFETY] Obstacle cleared.")

    def get_speed_factor(self) -> float:
        min_dist = min(self.ultrasonic_l, self.ultrasonic_m, self.ultrasonic_r)
        if min_dist < US_EMERGENCY_DIST: return 0.0
        elif min_dist < US_SLOW_DIST:
            ratio = (min_dist - US_EMERGENCY_DIST) / (US_SLOW_DIST - US_EMERGENCY_DIST)
            return US_SLOW_FACTOR + (1.0 - US_SLOW_FACTOR) * ratio
        return 1.0

    def check_sensor_timeout(self) -> bool:
        now = time.time()
        gps_timeout = (now - self.gps_last_update) > SENSOR_TIMEOUT if self.gps_last_update > 0 else False
        accel_timeout = (now - self.accel_last_update) > SENSOR_TIMEOUT if self.accel_last_update > 0 else False
        return gps_timeout or accel_timeout

    def get_telemetry(self) -> dict:
        nav_status = self.nav_controller.get_status() if self.nav_controller else {}
        vision_info = {}
        if self.vision:
             advice = self.vision.get_latest_advice()
             vision_info = advice
        
        return {
            "type": "telemetry",
            "gps": {"lat": self.current_lat, "lon": self.current_lon, "alt": self.current_alt, "speed": self.current_speed},
            "accel": {"x": self.accel_x, "y": self.accel_y, "z": self.accel_z},
            "ultrasonic": {"l": self.ultrasonic_l, "m": self.ultrasonic_m, "r": self.ultrasonic_r, "safety_active": self.ultrasonic_safety_active},
            "heading": {"current": self.current_heading, "target": self.target_heading, "locked": self.heading_locked},
            "mode": self.mode,
            "vision": vision_info,
            "stats": {"commands_sent": self.total_commands, "reconnects": self.reconnect_count}
        }
    
    # Tool Execution for LLM
    async def execute_tool(self, tool_name: str, arguments: dict):
        if tool_name == "move_rover":
            l = arguments.get("left_speed", 0)
            r = arguments.get("right_speed", 0)
            dur = arguments.get("duration_ms", 1000)
            self.send_motor_command(l, r)
            await asyncio.sleep(dur / 1000.0)
            self.send_motor_command(0, 0)
            return {"success": True, "result": "Moved"}
        
        elif tool_name == "pivot_rover":
            deg = arguments.get("angle_degrees", 0)
            self.pivot(deg)
            # Wait for pivot
            start_t = time.time()
            while not self.is_pivot_complete():
                self.execute_pivot_step()
                await asyncio.sleep(0.05)
                if time.time() - start_t > 5.0: break
            return {"success": True, "result": "Pivoted"}
        
        elif tool_name == "emergency_stop":
            self.emergency_stop("LLM Requested")
            return {"success": True, "result": "Stopped"}
            
        return {"success": False, "error": "Unknown tool"}

# Global State
state = RoverState()

# ============================================================
# LISTENERS (AsyncIO)
# ============================================================
async def listen_accelerometer():
    print(f"[ACCEL] Starting listener on {PHONE_IP}:{ACCEL_PORT}")
    while True:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(PHONE_IP, ACCEL_PORT), timeout=5.0)
            print(f"[ACCEL] Connected!")
            while True:
                try:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data: break
                    line = data.decode().strip()
                    if line.startswith("ACCEL:"):
                        parts = line[6:].split(",")
                        if len(parts) >= 3:
                            state.update_accel(float(parts[0]), float(parts[1]), float(parts[2]))
                except asyncio.TimeoutError:
                    # Check timeout but keep connection alive
                    if state.mode != "STOPPED" and state.accel_last_update > 0:
                         if state.check_sensor_timeout():
                             state.emergency_stop("Accelerometer timeout")
                except Exception as e:
                    print(f"[ACCEL] Parse error: {e}")
            writer.close()
            await writer.wait_closed()
        except Exception as e:
            print(f"[ACCEL] Connection failed: {e}")
            await asyncio.sleep(1.0)

async def listen_gps():
    print(f"[GPS] Starting listener on {PHONE_IP}:{GPS_PORT}")
    while True:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(PHONE_IP, GPS_PORT), timeout=5.0)
            print(f"[GPS] Connected!")
            while True:
                try:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data: break
                    line = data.decode().strip()
                    if line.startswith("GPS:"):
                        parts = line[4:].split(",")
                        if len(parts) >= 4:
                            state.update_gps(float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
                except asyncio.TimeoutError:
                    if state.mode != "STOPPED" and state.gps_last_update > 0:
                        if state.check_sensor_timeout():
                             state.emergency_stop("GPS timeout")
                except Exception as e:
                    print(f"[GPS] Parse error: {e}")
            writer.close()
            await writer.wait_closed()
        except Exception as e:
            print(f"[GPS] Connection failed: {e}")
            await asyncio.sleep(1.0)

async def listen_ultrasonic():
    print(f"[US] Starting listener on {PHONE_IP}:{ULTRASONIC_PORT}")
    while True:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(PHONE_IP, ULTRASONIC_PORT), timeout=5.0)
            print(f"[US] Connected!")
            while True:
                try:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data: break
                    line = data.decode().strip()
                    if line.startswith("US:"):
                        parts = line[3:].split(",")
                        if len(parts) >= 3:
                            state.update_ultrasonic(int(parts[0]), int(parts[1]), int(parts[2]))
                except asyncio.TimeoutError:
                    pass
                except Exception as e:
                    print(f"[US] Parse error: {e}")
            writer.close()
            await writer.wait_closed()
        except Exception as e:
            print(f"[US] Connection failed: {e}")
            await asyncio.sleep(1.0)

async def broadcast_telemetry():
    while True:
        if state.ws_clients:
            telemetry = json.dumps(state.get_telemetry())
            disconnected = set()
            for ws in state.ws_clients:
                try:
                    await ws.send(telemetry)
                except:
                    disconnected.add(ws)
            state.ws_clients -= disconnected
        await asyncio.sleep(0.2)

async def sensor_watchdog():
    while True:
        if state.mode not in ["STOPPED", "MANUAL"]:
            if state.check_sensor_timeout():
                state.emergency_stop("Sensor watchdog timeout")
        await asyncio.sleep(0.5)

# ============================================================
# WEBSOCKET HANDLER
# ============================================================
async def handle_websocket(websocket):
    print(f"[WS] Client connected")
    state.ws_clients.add(websocket)
    
    # Ensure connection is active
    if not state.phone_sock:
        state.create_connection()
        
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                await process_command(data, websocket)
            except json.JSONDecodeError:
                pass
            except Exception as e:
                print(f"[WS] Error processing message: {e}")
    except Exception as e:
        print(f"[WS] Connection error: {e}")
    finally:
        state.ws_clients.discard(websocket)
        print(f"[WS] Client disconnected")

async def process_command(data: dict, websocket):
    """Process JSON commands from WebSocket (Matches mac_relay.py logic)."""
    cmd_type = data.get("type", "")
    
    if cmd_type == "motor":
        left = int(data.get("left", 0))
        right = int(data.get("right", 0))
        state.send_motor_command(left, right)
    
    elif cmd_type == "drive":
        direction = data.get("direction", "stop")
        speed = int(data.get("speed", BASE_SPEED))
        
        if direction == "forward":
            if not state.heading_locked:
                state.lock_heading()
            state.drive_with_correction(speed)
        elif direction == "reverse":
            if not state.heading_locked:
                state.lock_heading()
            state.drive_with_correction(-speed)
        elif direction == "stop":
            state.unlock_heading()
            state.send_motor_command(0, 0)
    
    elif cmd_type == "pivot":
        angle = float(data.get("angle", 90))
        state.pivot(angle)
    
    elif cmd_type == "stop":
        state.unlock_heading()
        state.send_motor_command(0, 0)
    
    elif cmd_type == "emergency_stop":
        state.emergency_stop("User triggered")
    
    elif cmd_type == "mode":
        new_mode = data.get("mode", "MANUAL")
        state.mode = new_mode
        print(f"[MODE] Switched to {new_mode}")
        
        if new_mode == "AUTONOMOUS":
            if state.nav_controller: state.nav_controller.start_navigation()
        elif new_mode == "AEGIS":
             print("[AEGIS] AI Control Activated")
        else:
            if state.nav_controller: state.nav_controller.stop_navigation()
    
    elif cmd_type == "add_node":
        lat = float(data.get("lat", 0))
        lon = float(data.get("lon", 0))
        name = data.get("name", "")
        node = state.nav_graph.add_node(lat, lon, name)
        await websocket.send(json.dumps({
            "type": "node_added",
            "node": node.to_dict()
        }))
    
    elif cmd_type == "connect_nodes":
        node1 = int(data.get("node1", 0))
        node2 = int(data.get("node2", 0))
        state.nav_graph.connect(node1, node2)
        await websocket.send(json.dumps({
            "type": "nodes_connected",
            "node1": node1,
            "node2": node2
        }))
    
    elif cmd_type == "set_path":
        path = data.get("path", [])
        state.nav_graph.set_path(path)
        await websocket.send(json.dumps({
            "type": "path_set",
            "path": path
        }))
    
    elif cmd_type == "clear_graph":
        state.nav_graph.clear()
        await websocket.send(json.dumps({"type": "graph_cleared"}))
    
    elif cmd_type == "get_state":
        await websocket.send(json.dumps(state.get_telemetry()))
    
    elif cmd_type == "get_graph":
        await websocket.send(json.dumps({
            "type": "graph",
            "data": state.nav_graph.to_dict()
        }))

# ============================================================
# LLM NAVIGATOR LOOP
# ============================================================
async def llm_navigation_loop():
    """Agentic Control Loop (The Brain)."""
    print("[AEGIS] LLM Navigator starting...")
    while True:
        if state.mode == "AEGIS":
            if not state.llm:
                print("[AEGIS] Initializing LLM...")
                try:
                    load_dotenv()
                    key = os.environ.get("GROQ_API_KEY_LLM") or os.environ.get("GROQ_API_KEY")
                    state.llm = GroqNavigator(api_key=key)
                    
                    # Vision
                    v_key = os.environ.get("GROQ_API_KEY_VISION") or key
                    if v_key:
                        stream_url = f"http://{PHONE_IP}:8080/video"
                        state.vision = VisionNavigator(api_key=v_key, stream_url=stream_url)
                        state.vision.start()
                except Exception as e:
                    print(f"[AEGIS] LLM Init Failed: {e}")
                    state.mode = "MANUAL"
                    continue

            # Sense
            telemetry = state.get_telemetry()
            
            # Plan
            try:
                # Tools definition needs to match MCP format
                tools = [
                    {"name": "move_rover", "description": "Move rover", "parameters": {"type": "object", "properties": {"left_speed": {"type": "integer"}, "right_speed": {"type": "integer"}, "duration_ms": {"type": "integer"}}}},
                    {"name": "pivot_rover", "description": "Pivot rover", "parameters": {"type": "object", "properties": {"angle_degrees": {"type": "number"}}}},
                    {"name": "emergency_stop", "description": "Stop rover", "parameters": {"type": "object", "properties": {}}}
                ]
                
                decision = state.llm.get_navigation_decision(telemetry, tools, MISSION_CONTEXT)
                
                # Act
                if decision:
                    for tool in decision:
                        print(f"[AEGIS] Executing: {tool['name']}")
                        await state.execute_tool(tool["name"], tool["arguments"])
                        state.llm.report_tool_result(tool["name"], {"success": True})
            
            except Exception as e:
                print(f"[AEGIS] Error: {e}")
                
        await asyncio.sleep(1.0 / LLM_LOOP_HZ)

# ============================================================
# MAIN
# ============================================================
async def main():
    print("="*60)
    print(" AEGIS RELAY v3.0 - UNIFIED SYSTEM")
    print("="*60)
    
    # Initial Motor Connection
    state.create_connection()
    
    async with websockets.serve(handle_websocket, "0.0.0.0", WEBSOCKET_PORT, reuse_address=True):
        print(f"[RELAY] WebSocket on {WEBSOCKET_PORT}")
        
        await asyncio.gather(
            listen_accelerometer(),
            listen_gps(),
            listen_ultrasonic(),
            broadcast_telemetry(),
            sensor_watchdog(),
            llm_navigation_loop(),
        )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        state.emergency_stop("Shutdown")
        sys.exit(0)
