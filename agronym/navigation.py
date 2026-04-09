"""
============================================================
NAVIGATION MODULE - Haversine & Graph Navigation
============================================================

Provides:
- GPS coordinate calculations (distance, bearing)
- Navigation graph management
- Autonomous navigation logic

============================================================
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque

# Earth radius in meters
EARTH_RADIUS = 6371000

# ============================================================
# GPS CALCULATIONS
# ============================================================

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great-circle distance between two GPS points.
    
    Args:
        lat1, lon1: First point (degrees)
        lat2, lon2: Second point (degrees)
    
    Returns:
        Distance in meters
    """
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = (math.sin(delta_lat / 2) ** 2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    return EARTH_RADIUS * c


def haversine_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the initial bearing from point 1 to point 2.
    
    Args:
        lat1, lon1: Starting point (degrees)
        lat2, lon2: Destination point (degrees)
    
    Returns:
        Bearing in degrees (0-360, where 0 = North)
    """
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lon = math.radians(lon2 - lon1)
    
    x = math.sin(delta_lon) * math.cos(lat2_rad)
    y = (math.cos(lat1_rad) * math.sin(lat2_rad) -
         math.sin(lat1_rad) * math.cos(lat2_rad) * math.cos(delta_lon))
    
    bearing_rad = math.atan2(x, y)
    bearing_deg = math.degrees(bearing_rad)
    
    # Normalize to 0-360
    return (bearing_deg + 360) % 360


def normalize_angle(angle: float) -> float:
    """Normalize angle to -180 to +180 range."""
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def angle_difference(target: float, current: float) -> float:
    """
    Calculate the shortest angular distance from current to target.
    
    Returns:
        Positive = turn right, Negative = turn left
    """
    diff = target - current
    return normalize_angle(diff)


# ============================================================
# NAVIGATION GRAPH
# ============================================================

@dataclass
class NavNode:
    """A navigation waypoint."""
    id: int
    lat: float
    lon: float
    name: str = ""
    visited: bool = False
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "lat": self.lat,
            "lon": self.lon,
            "name": self.name,
            "visited": self.visited
        }


@dataclass
class NavGraph:
    """Graph of navigation nodes with connections."""
    nodes: Dict[int, NavNode] = field(default_factory=dict)
    edges: Dict[int, List[int]] = field(default_factory=dict)  # node_id -> [connected_node_ids]
    path: List[int] = field(default_factory=list)  # Current navigation path
    current_index: int = 0  # Index in path
    
    def add_node(self, lat: float, lon: float, name: str = "") -> NavNode:
        """Add a new node to the graph."""
        node_id = len(self.nodes) + 1
        node = NavNode(id=node_id, lat=lat, lon=lon, name=name or f"Node {node_id}")
        self.nodes[node_id] = node
        self.edges[node_id] = []
        return node
    
    def connect(self, node_id_1: int, node_id_2: int):
        """Create bidirectional connection between nodes."""
        if node_id_1 in self.edges and node_id_2 not in self.edges[node_id_1]:
            self.edges[node_id_1].append(node_id_2)
        if node_id_2 in self.edges and node_id_1 not in self.edges[node_id_2]:
            self.edges[node_id_2].append(node_id_1)
    
    def set_path(self, node_ids: List[int]):
        """Set the navigation path."""
        self.path = node_ids
        self.current_index = 0
        # Reset visited status
        for node in self.nodes.values():
            node.visited = False
    
    def get_current_target(self) -> Optional[NavNode]:
        """Get the current target node."""
        if self.current_index < len(self.path):
            node_id = self.path[self.current_index]
            return self.nodes.get(node_id)
        return None
    
    def advance_to_next(self) -> Optional[NavNode]:
        """Mark current as visited and move to next node."""
        if self.current_index < len(self.path):
            current_id = self.path[self.current_index]
            if current_id in self.nodes:
                self.nodes[current_id].visited = True
        
        self.current_index += 1
        return self.get_current_target()
    
    def is_complete(self) -> bool:
        """Check if all nodes in path have been visited."""
        return self.current_index >= len(self.path)
    
    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": self.edges,
            "path": self.path,
            "current_index": self.current_index
        }
    
    def clear(self):
        """Clear all nodes and reset."""
        self.nodes.clear()
        self.edges.clear()
        self.path.clear()
        self.current_index = 0


# ============================================================
# NAVIGATION CONTROLLER
# ============================================================

class NavigationController:
    """
    Autonomous navigation logic.
    
    States:
    - IDLE: Not navigating
    - ROTATING: Turning to face target bearing
    - DRIVING: Moving toward target
    - ARRIVED: Reached current waypoint
    - COMPLETE: All waypoints reached
    """
    
    ARRIVAL_RADIUS = 2.0  # meters - consider "arrived" within this distance
    HEADING_TOLERANCE = 5.0  # degrees - acceptable heading error
    
    def __init__(self, graph: NavGraph):
        self.graph = graph
        self.state = "IDLE"
        self.target_bearing: float = 0.0
        self.distance_to_target: float = 0.0
    
    def start_navigation(self, path: List[int] = None):
        """Start autonomous navigation."""
        if path:
            self.graph.set_path(path)
        elif not self.graph.path:
            # Use all nodes in order if no path specified
            self.graph.set_path(list(self.graph.nodes.keys()))
        
        self.state = "ROTATING"
    
    def stop_navigation(self):
        """Stop navigation immediately."""
        self.state = "IDLE"
    
    def update(self, current_lat: float, current_lon: float, 
               current_heading: float) -> Tuple[str, dict]:
        """
        Update navigation state and return action.
        
        Args:
            current_lat, current_lon: Current GPS position
            current_heading: Current heading in degrees
        
        Returns:
            Tuple of (state, action_dict)
            action_dict contains motor commands or status info
        """
        if self.state == "IDLE":
            return "IDLE", {"command": "STOP"}
        
        target = self.graph.get_current_target()
        if not target:
            self.state = "COMPLETE"
            return "COMPLETE", {"command": "STOP", "message": "Navigation complete!"}
        
        # Calculate distance and bearing to target
        self.distance_to_target = haversine_distance(
            current_lat, current_lon, target.lat, target.lon
        )
        self.target_bearing = haversine_bearing(
            current_lat, current_lon, target.lat, target.lon
        )
        
        # Check if we've arrived
        if self.distance_to_target <= self.ARRIVAL_RADIUS:
            self.graph.advance_to_next()
            next_target = self.graph.get_current_target()
            if next_target:
                self.state = "ROTATING"
                return "ARRIVED", {
                    "command": "STOP",
                    "message": f"Arrived at {target.name}, rotating to next",
                    "next_target": next_target.to_dict()
                }
            else:
                self.state = "COMPLETE"
                return "COMPLETE", {"command": "STOP", "message": "All waypoints reached!"}
        
        # Calculate heading error
        heading_error = angle_difference(self.target_bearing, current_heading)
        
        if self.state == "ROTATING":
            if abs(heading_error) <= self.HEADING_TOLERANCE:
                self.state = "DRIVING"
                return "DRIVING", {
                    "command": "DRIVE",
                    "heading_error": heading_error,
                    "distance": self.distance_to_target
                }
            else:
                # Determine rotation direction
                direction = "RIGHT" if heading_error > 0 else "LEFT"
                return "ROTATING", {
                    "command": "ROTATE",
                    "direction": direction,
                    "heading_error": heading_error,
                    "target_bearing": self.target_bearing
                }
        
        elif self.state == "DRIVING":
            # Check if we drifted too far off course
            if abs(heading_error) > self.HEADING_TOLERANCE * 3:
                self.state = "ROTATING"
                return "ROTATING", {
                    "command": "ROTATE",
                    "direction": "RIGHT" if heading_error > 0 else "LEFT",
                    "heading_error": heading_error,
                    "message": "Course correction needed"
                }
            
            return "DRIVING", {
                "command": "DRIVE",
                "heading_error": heading_error,
                "distance": self.distance_to_target,
                "target": target.to_dict()
            }
        
        return self.state, {"command": "STOP"}
    
    def get_status(self) -> dict:
        """Get current navigation status for UI."""
        target = self.graph.get_current_target()
        return {
            "state": self.state,
            "target_node": target.to_dict() if target else None,
            "target_bearing": self.target_bearing,
            "distance_to_target": self.distance_to_target,
            "progress": f"{self.graph.current_index}/{len(self.graph.path)}",
            "path_complete": self.graph.is_complete()
        }


# ============================================================
# GPS SMOOTHING (Kalman-like filter)
# ============================================================

class GPSFilter:
    """Simple GPS smoothing filter to reduce noise."""
    
    def __init__(self, window_size: int = 5, min_movement: float = 0.5):
        """
        Args:
            window_size: Number of samples for moving average
            min_movement: Minimum movement in meters to consider valid
        """
        self.window_size = window_size
        self.min_movement = min_movement
        self.lat_history: deque = deque(maxlen=window_size)
        self.lon_history: deque = deque(maxlen=window_size)
        self.last_valid_lat: float = 0.0
        self.last_valid_lon: float = 0.0
    
    def update(self, lat: float, lon: float) -> Tuple[float, float]:
        """
        Filter GPS coordinates.
        
        Returns:
            Smoothed (lat, lon) tuple
        """
        # First reading
        if not self.lat_history:
            self.lat_history.append(lat)
            self.lon_history.append(lon)
            self.last_valid_lat = lat
            self.last_valid_lon = lon
            return lat, lon
        
        # Check if movement is significant
        distance = haversine_distance(
            self.last_valid_lat, self.last_valid_lon, lat, lon
        )
        
        if distance < self.min_movement:
            # Noise - return last valid position
            return self.last_valid_lat, self.last_valid_lon
        
        # Valid movement - add to history
        self.lat_history.append(lat)
        self.lon_history.append(lon)
        
        # Calculate moving average
        avg_lat = sum(self.lat_history) / len(self.lat_history)
        avg_lon = sum(self.lon_history) / len(self.lon_history)
        
        self.last_valid_lat = avg_lat
        self.last_valid_lon = avg_lon
        
        return avg_lat, avg_lon
    
    def reset(self):
        """Clear filter history."""
        self.lat_history.clear()
        self.lon_history.clear()
        self.last_valid_lat = 0.0
        self.last_valid_lon = 0.0


# ============================================================
# HEADING CALCULATOR (from GPS movement)
# ============================================================

class HeadingCalculator:
    """Calculate heading from GPS movement vector."""
    
    MIN_SPEED_FOR_HEADING = 0.3  # m/s - minimum speed to calculate heading
    
    def __init__(self):
        self.last_lat: float = 0.0
        self.last_lon: float = 0.0
        self.last_time: float = 0.0
        self.current_heading: float = 0.0
        self.heading_valid: bool = False
    
    def update(self, lat: float, lon: float, timestamp: float, 
               speed: float = None) -> Tuple[float, bool]:
        """
        Calculate heading from GPS movement.
        
        Args:
            lat, lon: Current GPS position
            timestamp: Current time in seconds
            speed: Optional speed from GPS (m/s)
        
        Returns:
            Tuple of (heading_degrees, is_valid)
        """
        if self.last_time == 0:
            self.last_lat = lat
            self.last_lon = lon
            self.last_time = timestamp
            return 0.0, False
        
        dt = timestamp - self.last_time
        if dt <= 0:
            return self.current_heading, self.heading_valid
        
        # Calculate distance moved
        distance = haversine_distance(self.last_lat, self.last_lon, lat, lon)
        calculated_speed = distance / dt if dt > 0 else 0
        
        # Use provided speed or calculated speed
        actual_speed = speed if speed is not None else calculated_speed
        
        if actual_speed >= self.MIN_SPEED_FOR_HEADING and distance > 0.1:
            # Calculate bearing from movement
            self.current_heading = haversine_bearing(
                self.last_lat, self.last_lon, lat, lon
            )
            self.heading_valid = True
        else:
            # Too slow - heading unreliable
            self.heading_valid = False
        
        self.last_lat = lat
        self.last_lon = lon
        self.last_time = timestamp
        
        return self.current_heading, self.heading_valid
    
    def get_heading(self) -> Tuple[float, bool]:
        """Get current heading and validity."""
        return self.current_heading, self.heading_valid
