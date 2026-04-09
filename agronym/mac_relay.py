"""
============================================================
MAC RELAY - CLOSED-LOOP NAVIGATION SYSTEM (v2.0 AEGIS)
============================================================

Multi-Stream Architecture:
- Port 8000: Motor Command Outbox (TCP)
- Port 8001: Accelerometer Telemetry Inbox (TCP)  
- Port 8002: GPS Telemetry Inbox (TCP)
- Port 8004: Ultrasonic Sensor Inbox (TCP)
- Port 8080: WebSocket Server (Browser UI)

Features:
- PID-based straight-line assist
- Precision 90° pivot turns
- Autonomous graph navigation
- Sensor timeout fail-safes
- GPS & accelerometer noise filtering
- Ultrasonic obstacle detection & safety interlock

============================================================
"""

import asyncio
import websockets
import socket
import sys
import time
import json
from dataclasses import dataclass, field
from typing import Optional, Callable
from collections import deque
import math

from navigation import (
    NavGraph, NavigationController, GPSFilter, HeadingCalculator,
    haversine_distance, haversine_bearing, angle_difference
)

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

# Timing
MIN_CMD_INTERVAL = 0.05          # 50ms between commands
RECONNECT_EVERY  = 10.0          # Reconnect every 10 seconds
MAX_CMDS_PER_CONN = 15           # Max commands per connection
SEND_TIMEOUT     = 0.5           # Timeout for send operations
SENSOR_TIMEOUT   = 1.0           # Emergency stop if no sensor data

# Ultrasonic safety thresholds (cm)
US_EMERGENCY_DIST = 15           # Emergency stop distance
US_SLOW_DIST      = 50           # Reduce speed distance
US_SLOW_FACTOR    = 0.5          # Speed multiplier when obstacle near

# Motor constants
BASE_SPEED       = 200           # Default forward speed
MAX_SPEED        = 255           # Maximum motor speed
PIVOT_SPEED      = 150           # Speed for pivot turns

# ============================================================
# PID CONTROLLER
# ============================================================
class PIDController:
    """PID controller for heading correction."""
    
    def __init__(self, kp: float = 2.0, ki: float = 0.0, kd: float = 0.5):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = 0.0
    
    def compute(self, error: float, current_time: float = None) -> float:
        """
        Compute PID correction value.
        

        Args:
            error: Current error (target - actual)
            current_time: Optional timestamp for delta calculation
        
        Returns:
            Correction value to apply
        """
        if current_time is None:
            current_time = time.time()
        
        dt = current_time - self.last_time if self.last_time > 0 else 0.05
        dt = max(dt, 0.01)  # Prevent division by zero
        
        # Proportional
        p_term = self.kp * error
        
        # Integral (with anti-windup)
        self.integral += error * dt
        self.integral = max(-50, min(50, self.integral))  # Clamp
        i_term = self.ki * self.integral
        
        # Derivative
        derivative = (error - self.last_error) / dt
        d_term = self.kd * derivative
        
        self.last_error = error
        self.last_time = current_time
        
        return p_term + i_term + d_term
    
    def reset(self):
        """Reset PID state."""
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = 0.0


# ============================================================
# ACCELEROMETER FILTER
# ============================================================
class AccelFilter:
    """Moving average filter for accelerometer data."""
    
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.x_history: deque = deque(maxlen=window_size)
        self.y_history: deque = deque(maxlen=window_size)
        self.z_history: deque = deque(maxlen=window_size)
    
    def update(self, x: float, y: float, z: float) -> tuple:
        """Add sample and return filtered values."""
        self.x_history.append(x)
        self.y_history.append(y)
        self.z_history.append(z)
        
        return (
            sum(self.x_history) / len(self.x_history),
            sum(self.y_history) / len(self.y_history),
            sum(self.z_history) / len(self.z_history)
        )
    
    def reset(self):
        """Clear filter history."""
        self.x_history.clear()
        self.y_history.clear()
        self.z_history.clear()


# ============================================================
# ROVER STATE
# ============================================================
@dataclass
class RoverState:
    """Centralized state for the rover."""
    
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
    ultrasonic_safety_active: bool = False  # True when obstacle triggers slowdown
    
    # Heading & navigation
    current_heading: float = 0.0
    heading_valid: bool = False
    target_heading: Optional[float] = None  # Locked heading for straight-line
    heading_locked: bool = False
    
    # Operating mode
    mode: str = "MANUAL"  # MANUAL, AUTONOMOUS, AEGIS, STOPPED
    
    # Components (initialized later)
    pid: PIDController = field(default_factory=PIDController)
    accel_filter: AccelFilter = field(default_factory=AccelFilter)
    gps_filter: GPSFilter = field(default_factory=GPSFilter)
    heading_calc: HeadingCalculator = field(default_factory=HeadingCalculator)
    nav_graph: NavGraph = field(default_factory=NavGraph)
    nav_controller: NavigationController = None
    
    # WebSocket clients
    ws_clients: set = field(default_factory=set)
    
    def __post_init__(self):
        self.nav_controller = NavigationController(self.nav_graph)
    
    # ----- TCP CONNECTION MANAGEMENT -----
    
    def create_connection(self) -> bool:
        """Create new TCP connection to motor port."""
        # Force kill old connection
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
            print(f"[TCP] Reconnect #{self.reconnect_count + 1} to {PHONE_IP}:{MOTOR_PORT}")
            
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
            
            print(f"[TCP] Connected! (Total commands: {self.total_commands})")
            return True
            
        except Exception as e:
            print(f"[TCP] Connection failed: {e}")
            self.phone_sock = None
            return False
    
    def should_reconnect(self) -> bool:
        """Check if we should force reconnect."""
        now = time.time()
        
        if (now - self.connection_start) > RECONNECT_EVERY:
            return True
        if self.commands_sent >= MAX_CMDS_PER_CONN:
            return True
        
        return False
    
    def send_motor_command(self, left: int, right: int) -> bool:
        """Send motor command with error handling."""
        cmd = f"M:{left},{right}"
        return self.send_command(cmd)
    
    def send_command(self, cmd: str) -> bool:
        """Send raw command to rover."""
        now = time.time()
        
        # Rate limiting
        if (now - self.last_cmd_time) < MIN_CMD_INTERVAL:
            return False
        
        # Skip duplicate stops
        if cmd == "M:0,0" and self.last_cmd_sent == "M:0,0":
            return False
        
        # Check reconnect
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
            
            print(f"[→] {cmd}")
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
        """Drive forward with PID heading correction."""
        if base_speed is None:
            base_speed = BASE_SPEED
        
        if not self.heading_locked or self.target_heading is None:
            # No heading lock - drive straight
            return self.send_motor_command(base_speed, base_speed)
        
        # Calculate heading error
        error = angle_difference(self.target_heading, self.current_heading)
        
        # Get PID correction
        correction = self.pid.compute(error)
        correction = max(-50, min(50, correction))  # Clamp correction
        
        # Apply differential drive
        left_speed = int(base_speed + correction)
        right_speed = int(base_speed - correction)
        
        # Clamp speeds
        left_speed = max(-MAX_SPEED, min(MAX_SPEED, left_speed))
        right_speed = max(-MAX_SPEED, min(MAX_SPEED, right_speed))
        
        return self.send_motor_command(left_speed, right_speed)
    
    def lock_heading(self):
        """Lock current heading for straight-line assist."""
        self.target_heading = self.current_heading
        self.heading_locked = True
        self.pid.reset()
        print(f"[NAV] Heading locked at {self.current_heading:.1f}°")
    
    def unlock_heading(self):
        """Release heading lock."""
        self.heading_locked = False
        self.target_heading = None
        print("[NAV] Heading unlocked")
    
    def pivot(self, target_angle: float) -> bool:
        """
        Start precision pivot turn.
        
        Args:
            target_angle: Degrees to turn (positive = right, negative = left)
        """
        self.target_heading = (self.current_heading + target_angle) % 360
        self.heading_locked = True
        self.pid.reset()
        print(f"[NAV] Pivoting {target_angle}° to heading {self.target_heading:.1f}°")
        return True
    
    def is_pivot_complete(self) -> bool:
        """Check if pivot has reached target."""
        if not self.heading_locked or self.target_heading is None:
            return True
        
        error = abs(angle_difference(self.target_heading, self.current_heading))
        return error < 3.0  # Within 3 degrees
    
    def execute_pivot_step(self) -> bool:
        """Execute one step of pivot turn."""
        if self.is_pivot_complete():
            self.send_motor_command(0, 0)
            self.unlock_heading()
            return True  # Pivot complete
        
        error = angle_difference(self.target_heading, self.current_heading)
        
        if error > 0:
            # Turn right
            self.send_motor_command(PIVOT_SPEED, -PIVOT_SPEED)
        else:
            # Turn left
            self.send_motor_command(-PIVOT_SPEED, PIVOT_SPEED)
        
        return False  # Still pivoting
    
    def emergency_stop(self, reason: str = ""):
        """Execute emergency stop."""
        print(f"[!!!] EMERGENCY STOP: {reason}")
        self.mode = "STOPPED"
        self.heading_locked = False
        
        # Send stop multiple times
        for _ in range(3):
            self.send_motor_command(0, 0)
            time.sleep(0.05)
        
        if self.nav_controller:
            self.nav_controller.stop_navigation()
    
    # ----- SENSOR UPDATES -----
    
    def update_gps(self, lat: float, lon: float, alt: float, speed: float):
        """Update GPS data with filtering."""
        now = time.time()
        
        # Apply GPS filter
        filtered_lat, filtered_lon = self.gps_filter.update(lat, lon)
        
        self.current_lat = filtered_lat
        self.current_lon = filtered_lon
        self.current_alt = alt
        self.current_speed = speed
        self.gps_last_update = now
        
        # Update heading from GPS movement
        heading, valid = self.heading_calc.update(
            filtered_lat, filtered_lon, now, speed
        )
        if valid:
            self.current_heading = heading
            self.heading_valid = True
    
    def update_accel(self, x: float, y: float, z: float):
        """Update accelerometer data with filtering."""
        now = time.time()
        
        # Apply moving average filter
        fx, fy, fz = self.accel_filter.update(x, y, z)
        
        self.accel_x = fx
        self.accel_y = fy
        self.accel_z = fz
        self.accel_last_update = now
    
    def update_ultrasonic(self, l: int, m: int, r: int):
        """Update ultrasonic sensor data and check safety."""
        self.ultrasonic_l = l
        self.ultrasonic_m = m
        self.ultrasonic_r = r
        self.ultrasonic_last_update = time.time()
        
        # Check safety interlock
        self.check_ultrasonic_safety()
    
    def check_ultrasonic_safety(self):
        """Safety interlock: emergency stop if obstacle too close."""
        min_dist = min(self.ultrasonic_l, self.ultrasonic_m, self.ultrasonic_r)
        
        if min_dist < US_EMERGENCY_DIST:
            if not self.ultrasonic_safety_active:
                self.ultrasonic_safety_active = True
                print(f"[⚠️ SAFETY] Obstacle at {min_dist}cm! L={self.ultrasonic_l} M={self.ultrasonic_m} R={self.ultrasonic_r}")
                self.emergency_stop(f"Ultrasonic safety: {min_dist}cm")
        elif min_dist >= US_EMERGENCY_DIST + 10:  # 10cm hysteresis
            if self.ultrasonic_safety_active:
                self.ultrasonic_safety_active = False
                print(f"[✓ SAFETY] Obstacle cleared. Resuming...")
    
    def get_speed_factor(self) -> float:
        """Get speed reduction factor based on ultrasonic readings."""
        min_dist = min(self.ultrasonic_l, self.ultrasonic_m, self.ultrasonic_r)
        
        if min_dist < US_EMERGENCY_DIST:
            return 0.0  # Full stop
        elif min_dist < US_SLOW_DIST:
            # Linear ramp from US_SLOW_FACTOR to 1.0
            ratio = (min_dist - US_EMERGENCY_DIST) / (US_SLOW_DIST - US_EMERGENCY_DIST)
            return US_SLOW_FACTOR + (1.0 - US_SLOW_FACTOR) * ratio
        return 1.0
    
    def check_sensor_timeout(self) -> bool:
        """Check if sensors have timed out."""
        now = time.time()
        
        gps_timeout = (now - self.gps_last_update) > SENSOR_TIMEOUT if self.gps_last_update > 0 else False
        accel_timeout = (now - self.accel_last_update) > SENSOR_TIMEOUT if self.accel_last_update > 0 else False
        
        return gps_timeout or accel_timeout
    
    # ----- TELEMETRY -----
    
    def get_telemetry(self) -> dict:
        """Get current telemetry for WebSocket broadcast."""
        nav_status = self.nav_controller.get_status() if self.nav_controller else {}
        
        return {
            "type": "telemetry",
            "gps": {
                "lat": self.current_lat,
                "lon": self.current_lon,
                "alt": self.current_alt,
                "speed": self.current_speed,
                "age": time.time() - self.gps_last_update if self.gps_last_update > 0 else -1
            },
            "accel": {
                "x": self.accel_x,
                "y": self.accel_y,
                "z": self.accel_z,
                "age": time.time() - self.accel_last_update if self.accel_last_update > 0 else -1
            },
            "ultrasonic": {
                "l": self.ultrasonic_l,
                "m": self.ultrasonic_m,
                "r": self.ultrasonic_r,
                "safety_active": self.ultrasonic_safety_active,
                "speed_factor": self.get_speed_factor(),
                "age": time.time() - self.ultrasonic_last_update if self.ultrasonic_last_update > 0 else -1
            },
            "heading": {
                "current": self.current_heading,
                "target": self.target_heading,
                "locked": self.heading_locked,
                "valid": self.heading_valid
            },
            "mode": self.mode,
            "navigation": nav_status,
            "stats": {
                "commands_sent": self.total_commands,
                "reconnects": self.reconnect_count
            }
        }
    
    def close(self):
        """Cleanup connections."""
        self.emergency_stop("Shutdown")
        if self.phone_sock:
            try:
                self.phone_sock.close()
            except:
                pass


# Global state
state = RoverState()


# ============================================================
# TELEMETRY LISTENERS
# ============================================================

async def listen_accelerometer():
    """Async listener for accelerometer data on Port 8001."""
    print(f"[ACCEL] Starting listener on {PHONE_IP}:{ACCEL_PORT}")
    
    while True:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(PHONE_IP, ACCEL_PORT),
                timeout=5.0
            )
            print(f"[ACCEL] Connected!")
            
            while True:
                try:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data:
                        break
                    
                    line = data.decode().strip()
                    
                    # Parse: ACCEL: x, y, z
                    if line.startswith("ACCEL:"):
                        parts = line[6:].split(",")
                        if len(parts) >= 3:
                            x = float(parts[0].strip())
                            y = float(parts[1].strip())
                            z = float(parts[2].strip())
                            state.update_accel(x, y, z)
                            
                except asyncio.TimeoutError:
                    # Check for sensor timeout
                    if state.mode != "STOPPED" and state.accel_last_update > 0:
                        if state.check_sensor_timeout():
                            state.emergency_stop("Accelerometer timeout")
                except Exception as e:
                    print(f"[ACCEL] Parse error: {e}")
            
            writer.close()
            await writer.wait_closed()
            
        except asyncio.TimeoutError:
            print(f"[ACCEL] Connection timeout, retrying...")
        except Exception as e:
            print(f"[ACCEL] Connection error: {e}")
        
        await asyncio.sleep(1.0)


async def listen_gps():
    """Async listener for GPS data on Port 8002."""
    print(f"[GPS] Starting listener on {PHONE_IP}:{GPS_PORT}")
    
    while True:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(PHONE_IP, GPS_PORT),
                timeout=5.0
            )
            print(f"[GPS] Connected!")
            
            while True:
                try:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data:
                        break
                    
                    line = data.decode().strip()
                    
                    # Parse: GPS: lat, lon, alt, speed
                    if line.startswith("GPS:"):
                        parts = line[4:].split(",")
                        if len(parts) >= 4:
                            lat = float(parts[0].strip())
                            lon = float(parts[1].strip())
                            alt = float(parts[2].strip())
                            speed = float(parts[3].strip())
                            state.update_gps(lat, lon, alt, speed)
                            
                except asyncio.TimeoutError:
                    if state.mode != "STOPPED" and state.gps_last_update > 0:
                        if state.check_sensor_timeout():
                            state.emergency_stop("GPS timeout")
                except Exception as e:
                    print(f"[GPS] Parse error: {e}")
            
            writer.close()
            await writer.wait_closed()
            
        except asyncio.TimeoutError:
            print(f"[GPS] Connection timeout, retrying...")
        except Exception as e:
            print(f"[GPS] Connection error: {e}")
        
        await asyncio.sleep(1.0)


async def listen_ultrasonic():
    """Async listener for ultrasonic data on Port 8004."""
    print(f"[US] Starting listener on {PHONE_IP}:{ULTRASONIC_PORT}")
    
    while True:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(PHONE_IP, ULTRASONIC_PORT),
                timeout=5.0
            )
            print(f"[US] Connected!")
            
            while True:
                try:
                    data = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not data:
                        break
                    
                    line = data.decode().strip()
                    
                    # Parse: US: L, M, R
                    if line.startswith("US:"):
                        parts = line[3:].split(",")
                        if len(parts) >= 3:
                            l = int(parts[0].strip())
                            m = int(parts[1].strip())
                            r = int(parts[2].strip())
                            state.update_ultrasonic(l, m, r)
                            
                except asyncio.TimeoutError:
                    pass  # Ultrasonic timeout is less critical
                except Exception as e:
                    print(f"[US] Parse error: {e}")
            
            writer.close()
            await writer.wait_closed()
            
        except asyncio.TimeoutError:
            print(f"[US] Connection timeout, retrying...")
        except Exception as e:
            print(f"[US] Connection error: {e}")
        
        await asyncio.sleep(1.0)


# ============================================================
# WEBSOCKET HANDLER
# ============================================================

async def handle_websocket(websocket):
    """Handle WebSocket connections from browser UI."""
    print(f"[WS] Client connected")
    state.ws_clients.add(websocket)
    
    if not state.phone_sock:
        state.create_connection()
    
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                await process_command(data, websocket)
            except json.JSONDecodeError:
                # Handle raw command strings
                message = message.strip()
                if message:
                    state.send_command(message)
    
    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception as e:
        print(f"[WS] Error: {e}")
    
    finally:
        state.ws_clients.discard(websocket)
        print(f"[WS] Client disconnected")
        
        # Emergency stop if no clients
        if not state.ws_clients:
            state.emergency_stop("All clients disconnected")


async def process_command(data: dict, websocket):
    """Process JSON commands from WebSocket."""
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
            state.nav_controller.start_navigation()
        else:
            state.nav_controller.stop_navigation()
    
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
# TELEMETRY BROADCAST
# ============================================================

async def broadcast_telemetry():
    """Periodically broadcast telemetry to all connected clients."""
    while True:
        if state.ws_clients:
            telemetry = json.dumps(state.get_telemetry())
            
            # Send to all clients
            disconnected = set()
            for ws in state.ws_clients:
                try:
                    await ws.send(telemetry)
                except:
                    disconnected.add(ws)
            
            state.ws_clients -= disconnected
        
        await asyncio.sleep(0.2)  # 5 Hz update rate


# ============================================================
# AUTONOMOUS NAVIGATION LOOP
# ============================================================

async def autonomous_navigation_loop():
    """Main loop for autonomous navigation."""
    while True:
        if state.mode in ["AUTONOMOUS", "AEGIS"] and state.nav_controller:
            # Safety check: block movement if ultrasonic detects obstacle
            if state.ultrasonic_safety_active:
                state.send_motor_command(0, 0)
                await asyncio.sleep(0.1)
                continue
            
            nav_state, action = state.nav_controller.update(
                state.current_lat,
                state.current_lon,
                state.current_heading
            )
            
            command = action.get("command", "STOP")
            speed_factor = state.get_speed_factor()
            
            if command == "STOP":
                state.send_motor_command(0, 0)
            
            elif command == "ROTATE":
                direction = action.get("direction", "RIGHT")
                pivot_spd = int(PIVOT_SPEED * speed_factor)
                if direction == "RIGHT":
                    state.send_motor_command(pivot_spd, -pivot_spd)
                else:
                    state.send_motor_command(-pivot_spd, pivot_spd)
            
            elif command == "DRIVE":
                # Lock to target bearing
                state.target_heading = state.nav_controller.target_bearing
                state.heading_locked = True
                adjusted_speed = int(BASE_SPEED * speed_factor)
                state.drive_with_correction(adjusted_speed)
            
            # Log status changes
            if nav_state in ["ARRIVED", "COMPLETE"]:
                print(f"[NAV] {nav_state}: {action.get('message', '')}")
        
        await asyncio.sleep(0.1)  # 10 Hz control loop


# ============================================================
# SENSOR WATCHDOG
# ============================================================

async def sensor_watchdog():
    """Monitor sensor health and trigger emergency stop on timeout."""
    while True:
        if state.mode not in ["STOPPED", "MANUAL"]:
            if state.check_sensor_timeout():
                state.emergency_stop("Sensor watchdog timeout")
        
        await asyncio.sleep(0.5)


# ============================================================
# MAIN
# ============================================================

async def main():
    print()
    print("=" * 70)
    print(" MAC RELAY - CLOSED-LOOP NAVIGATION (AEGIS v2.0)")
    print("=" * 70)
    print(f" Phone IP:        {PHONE_IP}")
    print(f" Motor Port:      {MOTOR_PORT} (commands OUT)")
    print(f" Accel Port:      {ACCEL_PORT} (telemetry IN)")
    print(f" GPS Port:        {GPS_PORT} (telemetry IN)")
    print(f" Ultrasonic Port: {ULTRASONIC_PORT} (sensors IN)")
    print(f" WebSocket:       ws://localhost:{WEBSOCKET_PORT}")
    print("=" * 70)
    print()
    print(" Features:")
    print("   • PID-based straight-line assist")
    print("   • Precision 90° pivot turns")
    print("   • Autonomous graph navigation")
    print("   • Ultrasonic obstacle detection")
    print("   • Safety interlock (emergency stop < 15cm)")
    print("   • Sensor timeout fail-safes")
    print()
    
    # Initial connection
    state.create_connection()
    
    # Start all tasks
    # reuse_address=True allows restarting the script immediately without waiting for TIME_WAIT
    async with websockets.serve(handle_websocket, "0.0.0.0", WEBSOCKET_PORT, reuse_address=True):
        print(f"[RELAY] WebSocket server ready on port {WEBSOCKET_PORT}")
        print("[RELAY] Open index.html to begin!")
        print()
        
        await asyncio.gather(
            listen_accelerometer(),
            listen_gps(),
            listen_ultrasonic(),
            broadcast_telemetry(),
            autonomous_navigation_loop(),
            sensor_watchdog(),
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[RELAY] Shutdown requested...")
        state.close()
        sys.exit(0)
