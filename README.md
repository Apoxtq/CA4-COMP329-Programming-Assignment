# CA4 COMP329 Programming Assignment

## Project Overview
This is a Webots robotics simulation project for COMP329 - Autonomous Mobile Robotics. The goal is to implement autonomous exploration and occupancy grid mapping using a Pioneer robot.

## Assignment Objectives
- Develop autonomous exploration strategies for unknown environments
- Implement occupancy grid mapping with inverse sensor model
- Generate high-quality maps with 100x100 cell resolution
- Achieve maximum coverage while avoiding obstacles

## Project Structure
```
COMP329 Programming Assignment 2025/
├── controllers/
│   ├── my_assignment_controller/     # Python controller (main implementation)
│   │   ├── my_assignment_controller.py    # Main robot controller
│   │   ├── occupancy_grid.py             # Occupancy grid mapping
│   │   ├── pioneer_clnav.py              # Navigation (Bug1 algorithm)
│   │   ├── pioneer_simpleproxsensors.py  # Proximity sensor interface
│   │   └── pose.py                       # Pose management
│   └── MyAssignmentController/       # Java controller (reference)
├── worlds/                          # Webots world files
├── libraries/                       # External libraries
├── plugins/                         # Webots plugins
└── protos/                         # Custom prototypes
```

## Key Features
- **Autonomous Exploration**: Random unknown cell targeting with Bug1 obstacle avoidance
- **Advanced Occupancy Grid**: 
  - Sophisticated inverse sensor model with geometric validation
  - Multi-stage locking mechanism to prevent noise accumulation
  - Cross-sensor validation for improved accuracy
- **Robust Navigation**: Bug1 algorithm with PID control and collision recovery
- **Real-time Visualization**: Live occupancy grid display with coverage statistics

## Technical Implementation
- **Language**: Python 3
- **Simulator**: Webots
- **Grid Resolution**: 100x100 cells (20 cells/meter)
- **Termination**: 96% coverage threshold
- **Sensor Model**: 16-sensor proximity array with max range filtering

## Current Status
This is Version 1.0 - Initial implementation with basic functionality. Known issues with sensor model precision are being addressed in future versions.

## Usage
1. Open the project in Webots
2. Select `my_assignment_controller` as the robot controller
3. Run the simulation
4. Monitor coverage progress in the display window

## Assignment Requirements
- **Programming Task (80%)**: Autonomous exploration and mapping
- **Report Task (20%)**: 500-1000 word strategy analysis
- **Deadline**: December 8, 2025

## Author
Student ID: [Your Student ID]
Course: COMP329 Autonomous Mobile Robotics
University of Liverpool

---
*This project is part of the COMP329 coursework and follows the university's academic integrity policies.*
