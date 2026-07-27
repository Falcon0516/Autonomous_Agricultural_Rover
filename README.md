# Autonomous Agricultural Rover

This repository contains the software and firmware for an **Autonomous Agricultural Rover**, designed to assist with modern farming tasks through computer vision, automated navigation, and remote control.

## Project Structure

The project is divided into two main components:

### 1. Rover Firmware (`agro_aurd.ino`)
The low-level Arduino firmware responsible for hardware control.
- **Motor Control**: Interfaces with an L298N motor driver to control the rover's movement based on serial commands (`M:left,right`).
- **Ultrasonic Sensors**: Manages three HC-SR04 ultrasonic sensors (Left, Middle, Right) in a non-blocking round-robin fashion, sending distance data back over serial for obstacle avoidance.

### 2. High-Level Logic & Vision (`/agronym`)
The "brain" of the rover, written primarily in Python, providing advanced autonomous capabilities:
- **Vision & Navigation**: Scripts like `vision_navigator.py`, `navigation.py`, and `crop_lane_detector.py` use computer vision to detect crop lanes and navigate the field autonomously.
- **Control Interface**: Includes a web-based UI (`index.html`, `style.css`) for monitoring and controlling the rover.
- **Main Controller**: `aegis_main.py` serves as the primary entry point coordinating the high-level logic.

## Features
- **Autonomous Crop Lane Navigation**: Uses camera input to detect crop rows and stay centered within lanes.
- **Obstacle Avoidance**: Utilizes ultrasonic sensors to detect and avoid obstacles in real-time.
- **Web Interface**: Allows operators to monitor the rover's status and take manual control if needed.
- **Robust Serial Communication**: Defines a simple, reliable protocol between the high-level processing unit and the Arduino microcontroller.
