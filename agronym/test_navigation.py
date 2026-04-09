"""
============================================================
NAVIGATION MODULE - UNIT TESTS
============================================================
"""

import pytest
import math
from navigation import (
    haversine_distance,
    haversine_bearing,
    angle_difference,
    normalize_angle,
    NavNode,
    NavGraph,
    NavigationController,
    GPSFilter,
    HeadingCalculator
)


class TestHaversineDistance:
    """Tests for haversine_distance function."""
    
    def test_same_point_zero_distance(self):
        """Distance from a point to itself should be 0."""
        dist = haversine_distance(12.9716, 77.5946, 12.9716, 77.5946)
        assert dist == pytest.approx(0, abs=0.01)
    
    def test_known_distance(self):
        """Test with known distance between two cities."""
        # Bangalore to Chennai ~290 km
        bangalore = (12.9716, 77.5946)
        chennai = (13.0827, 80.2707)
        
        dist = haversine_distance(*bangalore, *chennai)
        # Should be approximately 290 km (290000 meters)
        assert 280000 < dist < 300000
    
    def test_short_distance_meters(self):
        """Test a short distance in meters."""
        # ~100m difference in latitude
        lat1 = 12.9716
        lon1 = 77.5946
        lat2 = 12.9725  # ~100m north
        lon2 = 77.5946
        
        dist = haversine_distance(lat1, lon1, lat2, lon2)
        assert 90 < dist < 110


class TestHaversineBearing:
    """Tests for haversine_bearing function."""
    
    def test_bearing_north(self):
        """Point directly north should have bearing ~0°."""
        bearing = haversine_bearing(12.0, 77.0, 13.0, 77.0)
        assert bearing == pytest.approx(0, abs=1)
    
    def test_bearing_south(self):
        """Point directly south should have bearing ~180°."""
        bearing = haversine_bearing(13.0, 77.0, 12.0, 77.0)
        assert bearing == pytest.approx(180, abs=1)
    
    def test_bearing_east(self):
        """Point directly east should have bearing ~90°."""
        bearing = haversine_bearing(12.0, 77.0, 12.0, 78.0)
        assert bearing == pytest.approx(90, abs=1)
    
    def test_bearing_west(self):
        """Point directly west should have bearing ~270°."""
        bearing = haversine_bearing(12.0, 78.0, 12.0, 77.0)
        assert bearing == pytest.approx(270, abs=1)
    
    def test_bearing_northeast(self):
        """Point to northeast should have bearing between 0 and 90."""
        bearing = haversine_bearing(12.0, 77.0, 13.0, 78.0)
        assert 0 < bearing < 90


class TestAngleDifference:
    """Tests for angle_difference function."""
    
    def test_same_angle(self):
        """Same angle should have 0 difference."""
        assert angle_difference(45, 45) == pytest.approx(0)
    
    def test_turn_right(self):
        """Turn right should be positive."""
        diff = angle_difference(90, 0)  # 0° to 90°
        assert diff == pytest.approx(90)
    
    def test_turn_left(self):
        """Turn left should be negative."""
        diff = angle_difference(0, 90)  # 90° to 0°
        assert diff == pytest.approx(-90)
    
    def test_wrap_around_right(self):
        """Shortest path across 0° going right."""
        diff = angle_difference(10, 350)  # 350° to 10°
        assert diff == pytest.approx(20)
    
    def test_wrap_around_left(self):
        """Shortest path across 0° going left."""
        diff = angle_difference(350, 10)  # 10° to 350°
        assert diff == pytest.approx(-20)


class TestNormalizeAngle:
    """Tests for normalize_angle function."""
    
    def test_positive_angle(self):
        assert normalize_angle(45) == pytest.approx(45)
    
    def test_negative_angle(self):
        assert normalize_angle(-45) == pytest.approx(-45)
    
    def test_over_180(self):
        assert normalize_angle(270) == pytest.approx(-90)
    
    def test_under_negative_180(self):
        assert normalize_angle(-270) == pytest.approx(90)


class TestNavGraph:
    """Tests for NavGraph class."""
    
    def test_add_node(self):
        """Test adding nodes to graph."""
        graph = NavGraph()
        node = graph.add_node(12.0, 77.0, "Start")
        
        assert node.id == 1
        assert node.lat == 12.0
        assert node.lon == 77.0
        assert len(graph.nodes) == 1
    
    def test_connect_nodes(self):
        """Test connecting nodes."""
        graph = NavGraph()
        n1 = graph.add_node(12.0, 77.0)
        n2 = graph.add_node(12.1, 77.1)
        
        graph.connect(n1.id, n2.id)
        
        assert n2.id in graph.edges[n1.id]
        assert n1.id in graph.edges[n2.id]
    
    def test_set_path(self):
        """Test setting navigation path."""
        graph = NavGraph()
        n1 = graph.add_node(12.0, 77.0)
        n2 = graph.add_node(12.1, 77.1)
        n3 = graph.add_node(12.2, 77.2)
        
        graph.set_path([n1.id, n2.id, n3.id])
        
        assert graph.path == [1, 2, 3]
        assert graph.current_index == 0
    
    def test_advance_path(self):
        """Test advancing through path."""
        graph = NavGraph()
        n1 = graph.add_node(12.0, 77.0)
        n2 = graph.add_node(12.1, 77.1)
        
        graph.set_path([n1.id, n2.id])
        
        target = graph.get_current_target()
        assert target.id == 1
        
        graph.advance_to_next()
        target = graph.get_current_target()
        assert target.id == 2
        
        graph.advance_to_next()
        assert graph.is_complete()


class TestNavigationController:
    """Tests for NavigationController class."""
    
    def test_initial_state_idle(self):
        """Controller starts in IDLE state."""
        graph = NavGraph()
        controller = NavigationController(graph)
        
        assert controller.state == "IDLE"
    
    def test_start_navigation(self):
        """Starting navigation changes state."""
        graph = NavGraph()
        graph.add_node(12.0, 77.0)
        graph.add_node(12.1, 77.1)
        
        controller = NavigationController(graph)
        controller.start_navigation([1, 2])
        
        assert controller.state == "ROTATING"
    
    def test_arrival_detection(self):
        """Test that arrival is detected when close to target."""
        graph = NavGraph()
        graph.add_node(12.0, 77.0)  # Target
        
        controller = NavigationController(graph)
        controller.start_navigation([1])
        
        # Update with position very close to target (within 2m)
        state, action = controller.update(12.0, 77.0, 0)
        
        # Should complete since we're at the only target
        assert state in ["ARRIVED", "COMPLETE"]


class TestGPSFilter:
    """Tests for GPSFilter class."""
    
    def test_first_reading_passthrough(self):
        """First reading should pass through unchanged."""
        f = GPSFilter()
        lat, lon = f.update(12.0, 77.0)
        
        assert lat == 12.0
        assert lon == 77.0
    
    def test_noise_rejection(self):
        """Small movements should be rejected as noise."""
        f = GPSFilter(min_movement=0.5)
        f.update(12.0, 77.0)
        
        # Tiny movement (< 0.5m)
        lat, lon = f.update(12.000001, 77.000001)
        
        # Should return original position
        assert lat == 12.0
        assert lon == 77.0


class TestHeadingCalculator:
    """Tests for HeadingCalculator class."""
    
    def test_first_reading_invalid(self):
        """First reading has no valid heading."""
        calc = HeadingCalculator()
        heading, valid = calc.update(12.0, 77.0, 0.0)
        
        assert valid is False
    
    def test_heading_from_movement(self):
        """Heading calculated from GPS movement."""
        calc = HeadingCalculator()
        calc.update(12.0, 77.0, 0.0)
        
        # Move north at 1 m/s
        heading, valid = calc.update(12.001, 77.0, 1.0, speed=1.0)
        
        if valid:
            assert heading == pytest.approx(0, abs=5)  # Should be ~0° (north)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
