# OccupancyGrid Class Definition
# File: occupancy_grid.py
# Date: 30th Jan 2022
# Description: Occupancy Grid in Python for COMP329 (2022)
# Author: Terry Payne (trp@liv.ac.uk)
#
#          Updated to include pose by the map method
#          Stores the arena value to check if it set set up, and returns if failure

# ==============================================================
# COMP329 2024 Programming Assignment
# ==============================================================
# 
# The aim of the assignment is to move the robot around the arena
# in such a way as to generate an occupancy grid map of the arena
# itself.  Full details can be found on CANVAS for COMP329
#
# This occupancy grid class constructs an array corresponding to the
# size of the arena and the number of cells specified in the constructor.
# This is done by looking for object ARENA from the scene tree.  It also
# checks the size of the display attached to the robot (as specified
# in the constructor arguments) and scales the resulting map onto the
# display.
#
# The constructor is called with the following arguments:
#  - an instance of a Supervisor robot object
#  - the number of cells per meter.  The higher the number, the higher
#    the resolution of the map.  I recommend between 5-20.
#  - the name of the display object on the robot where the map appears
#  - the initial pose of the robot
#  - an instance of the PioneerSimpleProxSensors object
#
# To update the occupancy grid, the map() method is called with the current Pose
# To draw the occupancy grid, the paint() method is called.
#
# If an ARENA object is not defined, then a warning message on the
# console will appear.  You should ensure that the DEF field of the
# Rectangle Arena is filled with this string "ARENA"
#
#
# THIS IS WHAT YOU NEED TO DO
# ===========================
# The one thing missing in this class is the code to generate the
# log-odds value for each cell, depending on whether it is occupied,
# free, or unknown (for this return lprior, which is defined below).
# This should be done in the method
#
#     private double invSensorModel(Pose p, double x, double y);
# 
# This method takes the position of the current pose, and the (x,y)
# location of a cell based on a real coordinate point (i.e. the
# same coordinate system as a pose).
# Currently the method returns the value of the variable logodds; a
# good approach would be to set this to be the appropriate value 
# for the cell.
# 
# The method is called at the end of the map() method, which
# iterates through every cell in the occupancy grid.
#
# Details of the inverse sensor model can be found in Part 3 of
# the lecture notes (pages 51-66).
#
#    COMP329 7 Occupancy Grids and Mapping with Known Poses 2024-25.pdf
# 
# There is no need to implement the more advanced sensor model, but some
# thought should be given as to the choice of values for the occupied and
# empty log odds values.  See the definition of 'lprior' below.
# ==============================================================

import sys
import math
import pioneer_simpleproxsensors as psps

import pose


class OccupancyGrid:
    """ A custom class to model an occupancy grid with optional display """

    # --------------------------------
    # define the display constants
    DARKGRAY = 0x3C3C3C
    GRAY = 0xABABAB
    BLACK = 0x000000
    WHITE = 0xFFFFFF
        
    # --------------------------------
    # Fixed log odds values (found empirically)  
    lprior = math.log(0.5/(1-0.5))

    # Constants for the inverse sensor model (values are halved to optimise performance)
    # 修复墙壁穿透：更精确的参数设置
    HALFALPHA = 0.03               # Thickness of any wall found - 减小到3厘米提高墙壁边界精度
    HALFBETA = math.pi/18.0          # sensor cone opening angle - 保持10°平衡范围和精度
    
    # 修复墙壁穿透：平衡传感器强度参数
    LOCCUPIED_STRENGTH = 4.0               # 增强墙体检测，防止被空地覆盖
    LFREE_STRENGTH = 2.5                   # 降低空地检测强度，避免穿透
    SIDE_SENSOR_BOOST = 1.3                # 侧方传感器增强，提高边缘检测
    CONVERGENCE_BOOST = 1.0                # 收敛加速因子（仅用于墙体） 


    # ==================================================================================
    # Constructor
    # ==================================================================================

    def __init__(self, robot, grid_scale, display_name, robot_pose, prox_sensors):
        
        self.robot = robot
        self.robot_pose = robot_pose
        self.prox_sensors = prox_sensors
        self.radius = self.prox_sensors.get_radius()
        
        # Store Arena state instance variables
        self.arena = robot.getFromDef("ARENA")
        if self.arena is None:
            print("COMP329 >>>Please define the DEF parameter of the RectangleArena as ARENA in the scene tree.<<<", file=sys.stderr)
            return
            
           
        floorSize_field = self.arena.getField("floorSize")
        floorSize = floorSize_field.getSFVec2f()
        self.arena_width = floorSize[0]
        self.arena_height = floorSize[1]

        # ---------------------------------------------------------------------------
        # Initialise grid - 强制使用100x100网格以符合任务要求
        # 注意：虽然竞技场实际尺寸可能是6x6米，但任务要求100x100网格
        self.num_row_cells = 100  # 强制设置为100行
        self.num_col_cells = 100  # 强制设置为100列
        
        # 新增：多阶段锁定机制
        self.locked_cells = [0] * (self.num_row_cells * self.num_col_cells)  # 0=解锁, 1=软锁定, 2=硬锁定
        self.update_counts = [0] * (self.num_row_cells * self.num_col_cells)
        self.prob_variance = [0.0] * (self.num_row_cells * self.num_col_cells)  # 概率方差
        self.locked_count = 0  # 统计硬锁定单元格数量
        
        # 增强参数
        self.MIN_UPDATES_SOFT_LOCK = 50        # 50次后软锁定
        self.MIN_UPDATES_HARD_LOCK = 100       # 100次后可能硬锁定
        self.VARIANCE_THRESHOLD = 0.001         # 方差阈值（5次稳定）
        self.WEIGHT_DECAY_RATE = 0.02           # 权重衰减率
        self.PROB_CONFIDENCE_MARGIN = 0.05      # 置信度边界
        self.SENSOR_NOISE_MARGIN = 0.05         # 噪声缓冲带
        
        # 新增：再查看功能（动态修正机制）
        # 记录每个单元格的观察历史：最近N次观察时，传感器是否检测到障碍物
        self.observation_history = [[] for _ in range(self.num_row_cells * self.num_col_cells)]  # 每个单元格的观察历史
        self.MAX_OBSERVATION_HISTORY = 5  # 最多记录5次观察历史
        self.REOBSERVATION_DISTANCE = 0.3  # 机器人距离单元格0.3米内时，认为是"再查看"
        self.CONSISTENCY_THRESHOLD = 0.7  # 一致性阈值：70%的观察结果一致才认为是可靠的
        self.CORRECTION_STRENGTH = 2.0  # 修正强度：发现不一致时的修正力度
        

        self.grid = [self.lprior]*(self.num_row_cells * self.num_col_cells)

        #self.loop_count = 0
            
        # ------------------------------------------
        # If provided, set up the display
        self.display = robot.getDevice(display_name)
        if self.display is not None:
            self.device_width = self.display.getWidth()
            self.device_height = self.display.getHeight()
            
            #Determine the rendering scale factor           
            wsf = self.device_width / self.arena_width
            hsf = self.device_height / self.arena_height
            self.scalefactor = min(wsf, hsf)
            
            self.cell_width = int(self.device_width / self.num_row_cells)
            self.cell_height = int(self.device_height / self.num_col_cells)
        else:
            self.device_width = 0
            self.device_height = 0
            self.scalefactor = 0.0
        
        # Initialize coverage
        self.coverage = 0.0

    # ================================================================================== 
    # Getters / Setters
    # ================================================================================== 
    # The following can be used externally to check the status of the grid map,
    # for example, to develop an exploration strategy.  
    def get_num_row_cells(self):
        return self.num_row_cells    
    def get_num_col_cells(self):
        return self.num_col_cells
    # UPDATE - Corrected error in arguments for get_grid_size
    def get_grid_size(self):
        return len(self.grid)
    # UPDATE - call to cell_probability not scoped with "self"
    def get_cell_probability(self, i):
        return self.cell_probability(self.grid[i])

    def get_cell_probability_at_pose(self, p):
        # determine the cell at pose p
        x_orig_offset = self.arena_width / 2
        y_orig_offset = self.arena_height / 2
        x_inc = self.arena_width / self.num_row_cells
        y_inc = self.arena_height / self.num_col_cells
        
        cell_x_idx = int((p.x + x_orig_offset) / x_inc)
        cell_y_idx = int((p.y + y_orig_offset) / y_inc)
        
        if (cell_x_idx < 0 or cell_x_idx >= self.num_row_cells or
            cell_y_idx < 0 or cell_y_idx >= self.num_col_cells):
            return 0.5  # Return prior if out of bounds
        
        cell_idx = cell_y_idx * self.num_row_cells + cell_x_idx
        return self.cell_probability(self.grid[cell_idx])
    
    def get_arena_width(self):
        return self.arena_width
    
    def get_arena_height(self):
        return self.arena_height
    
    def get_coverage(self):
        return self.coverage

    # ================================================================================== 
    # helper methods for mapping to the display
    # Map the real coordinates to screen coordinates assuming
    #   the origin is in the center and y axis is inverted

    def scale(self, l):
        return int(l * self.scalefactor)
    def mapx(self, x):
        return int((self.device_width / 2.0) + self.scale(x))
    def mapy(self, y):
        return int((self.device_height / 2.0) - self.scale(y))

    def set_pose(self, p):
        self.robot_pose.set_pose_position(p)
        
    #Convert log odds into a probability
    #Update - handle overflow
    def cell_probability(self, lodds):
        # Handle overflow properly
        try:
            exp = math.exp(lodds)
        except:
            exp = math.inf
        return 1 - (1 / (1 + exp))
        

    # ---------------------------------------------------------------------------
    # UPDATE WITH A FULLY WORKING SENSOR MODEL HERE
    # ---------------------------------------------------------------------------  
    def _is_path_blocked_by_other_sensors(self, robot_pose, current_sensor, target_x, target_y):
        """
        Pure geometric cross-sensor validation:
        Check if other sensors also detect obstacles at the target location
        This provides independent verification without querying the contaminated map
        """
        sensor_num = self.prox_sensors.get_number_of_sensors()
        
        for other_sensor in range(sensor_num):
            if other_sensor == current_sensor:
                continue
            
            # Get other sensor's global position
            other_pose_rel = self.prox_sensors.get_relative_sensor_pose(other_sensor)
            cos_theta = math.cos(robot_pose.theta)
            sin_theta = math.sin(robot_pose.theta)
            other_x = robot_pose.x + other_pose_rel.x * cos_theta - other_pose_rel.y * sin_theta
            other_y = robot_pose.y + other_pose_rel.x * sin_theta + other_pose_rel.y * cos_theta
            
            # Calculate distance from other sensor to target point
            dx_other = target_x - other_x
            dy_other = target_y - other_y
            range_other = math.sqrt(dx_other**2 + dy_other**2)
            
            # Check if other sensor also detects obstacle at similar distance
            other_value = self.prox_sensors.get_value(other_sensor)
            if (other_value < self.prox_sensors.get_maxRange() and 
                abs(range_other - other_value) < self.HALFALPHA * 2):
                # Other sensor corroborates obstacle detection
                return True
        
        return False

    # 新增：再查看功能 - 检查单元格是否被传感器直接观察到
    def _is_cell_directly_observed(self, p, x, y):
        """
        检查单元格(x,y)是否被任何传感器直接观察到
        返回: (is_observed, is_occupied)
        - is_observed: 单元格是否在传感器视野内
        - is_occupied: 如果被观察到，传感器是否检测到障碍物
        """
        # Helper function to normalize angle to [-π, π]
        def normalize_angle(angle):
            while angle > math.pi:
                angle -= 2 * math.pi
            while angle < -math.pi:
                angle += 2 * math.pi
            return angle
        
        sensor_num = self.prox_sensors.get_number_of_sensors()
        max_range = self.prox_sensors.get_maxRange()
        
        cos_theta = math.cos(p.theta)
        sin_theta = math.sin(p.theta)
        
        for sensor in range(sensor_num):
            sensor_pose_rel = self.prox_sensors.get_relative_sensor_pose(sensor)
            sensor_x = p.x + sensor_pose_rel.x * cos_theta - sensor_pose_rel.y * sin_theta
            sensor_y = p.y + sensor_pose_rel.x * sin_theta + sensor_pose_rel.y * cos_theta
            
            dx = x - sensor_x
            dy = y - sensor_y
            r = math.sqrt(dx**2 + dy**2)
            
            if r < 0.1:  # 太近，忽略
                continue
            
            # 计算角度
            sensor_theta_global = normalize_angle(p.theta + sensor_pose_rel.theta)
            phi_sensor = normalize_angle(math.atan2(dy, dx) - sensor_theta_global)
            
            value = self.prox_sensors.get_value(sensor)
            
            # 检查单元格是否在传感器视野内
            if abs(phi_sensor) <= self.HALFBETA:
                # 单元格在传感器视野内
                if value < max_range:
                    # 传感器检测到障碍物
                    # 检查单元格是否在障碍物位置（距离正好等于检测值）
                    if abs(r - value) <= self.HALFALPHA:
                        return (True, True)  # 被观察到，且是障碍物
                    elif r < (value - self.HALFALPHA):
                        return (True, False)  # 被观察到，且是空地
                else:
                    # 传感器没有检测到障碍物
                    if r < max_range:
                        return (True, False)  # 被观察到，且是空地
        
        return (False, False)  # 没有被观察到

    # Get log odds value for cell x,y given the current pose
    def inv_sensor_model(self, p, x, y):

        # Takes the position of the current pose, and the (x,y) location of a cell
        # based on a real coordinate point (i.e. the same coordinate system as a pose)
        # Add code here to implement the inverse sensor model
        # Some initial code is provided to get the range, and bearing, and then
        # ensure that if the location is inside the robot, we set the range to zero
    
        max_range = self.prox_sensors.get_maxRange()
        sensor_num = self.prox_sensors.get_number_of_sensors()
        logodds = self.lprior  # default return value
        
        # Helper function to normalize angle to [-π, π]
        def normalize_angle(angle):
            while angle > math.pi:
                angle -= 2 * math.pi
            while angle < -math.pi:
                angle += 2 * math.pi
            return angle
        
        # Helper function to compute angle difference
        def angle_diff(a1, a2):
            diff = normalize_angle(a1 - a2)
            return abs(diff)
        
        # Find the closest sensor based on bearing from robot center
        # First compute bearing from robot center to cell
        dx = x - p.x
        dy = y - p.y
        r_robot = math.sqrt(dx**2 + dy**2)  # range from robot center
        
        # If cell is inside robot, return unknown
        if r_robot <= self.radius:
            return self.lprior
        
        phi = math.atan2(dy, dx) - p.theta  # bearing relative to robot heading
        phi = normalize_angle(phi)
        
        # Find the sensor with the closest bearing
        sensor = 0
        min_angle_diff = angle_diff(self.prox_sensors.get_relative_sensor_pose(0).theta, phi)
        for j in range(1, sensor_num):
            sensor_theta = self.prox_sensors.get_relative_sensor_pose(j).theta
            diff = angle_diff(sensor_theta, phi)
            if diff < min_angle_diff:
                sensor = j
                min_angle_diff = diff
        
        # Get sensor pose relative to robot center
        sensor_pose_rel = self.prox_sensors.get_relative_sensor_pose(sensor)
        
        # Transform sensor pose to global coordinates
        # Rotate sensor position by robot heading, then translate
        cos_theta = math.cos(p.theta)
        sin_theta = math.sin(p.theta)
        sensor_x = p.x + sensor_pose_rel.x * cos_theta - sensor_pose_rel.y * sin_theta
        sensor_y = p.y + sensor_pose_rel.x * sin_theta + sensor_pose_rel.y * cos_theta
        sensor_theta_global = p.theta + sensor_pose_rel.theta
        sensor_theta_global = normalize_angle(sensor_theta_global)
        
        # Compute range and bearing from sensor position (not robot center)
        dx_sensor = x - sensor_x
        dy_sensor = y - sensor_y
        r = math.sqrt(dx_sensor**2 + dy_sensor**2)  # range from sensor
        phi_sensor = math.atan2(dy_sensor, dx_sensor) - sensor_theta_global
        phi_sensor = normalize_angle(phi_sensor)
        
        # Get sensor reading
        value = self.prox_sensors.get_value(sensor)
        
        # Sensor noise filtering: check consistency with neighboring sensors
        # This helps filter out isolated erroneous readings
        # 改进：在墙角处，相邻传感器检测到不同距离是正常的，不应该降低置信度
        sensor_confidence_factor = 1.0  # Default confidence
        
        if value < max_range:  # Only check when sensor detects something
            neighbor_values = []
            neighbor_angles = []
            for offset in [-2, -1, 1, 2]:  # Check adjacent sensors
                neighbor = sensor + offset
                if 0 <= neighbor < sensor_num:
                    neighbor_val = self.prox_sensors.get_value(neighbor)
                    if neighbor_val < max_range:  # Only consider detecting sensors
                        neighbor_values.append(neighbor_val)
                        # 获取相邻传感器的角度
                        neighbor_pose_rel = self.prox_sensors.get_relative_sensor_pose(neighbor)
                        neighbor_angles.append(neighbor_pose_rel.theta)
            
            if neighbor_values:
                avg_neighbor = sum(neighbor_values) / len(neighbor_values)
                # 改进：检查是否为墙角情况
                # 在墙角处，相邻传感器角度差异大，检测到不同距离是正常的
                is_corner_case = False
                if len(neighbor_angles) >= 2:
                    # 检查传感器角度是否跨越较大范围（可能检测到墙角）
                    angle_range = max(neighbor_angles) - min(neighbor_angles)
                    if angle_range > math.pi / 3:  # 超过60度，可能是墙角
                        is_corner_case = True
                
                # 只有在非墙角情况下，且读数差异很大时才降低置信度
                if not is_corner_case and abs(value - avg_neighbor) > 0.5:  # 50cm difference threshold
                    sensor_confidence_factor = 0.3  # Reduce confidence by 70%
        
        # Apply confidence factor to sensor strengths
        original_occupied_strength = self.LOCCUPIED_STRENGTH
        original_free_strength = self.LFREE_STRENGTH
        self.LOCCUPIED_STRENGTH *= sensor_confidence_factor
        self.LFREE_STRENGTH *= sensor_confidence_factor
        
        # Check if cell is in sensor field of view
        if (r > min(max_range, (value + self.HALFALPHA)) or 
            abs(phi_sensor) > self.HALFBETA or
            value == max_range):
            # Cell is out of range, outside sensor cone, or sensor didn't detect obstacle
            self.LOCCUPIED_STRENGTH = original_occupied_strength
            self.LFREE_STRENGTH = original_free_strength
            return self.lprior
        
        # Pure geometric ray casting: Check if path from sensor to cell is blocked
        # based on sensor measurements, NOT querying the already contaminated map
        # This breaks the self-validation error loop
        
        if value < max_range:
            # Sensor detected obstacle at distance 'value'
            # Geometric validation: if cell is behind the detected obstacle, it should be unknown
            if r > (value + self.HALFALPHA):
                # Cell is behind the detected obstacle - sensor cannot see it
                self.LOCCUPIED_STRENGTH = original_occupied_strength
                self.LFREE_STRENGTH = original_free_strength
                return self.lprior
            elif r < (value - self.HALFALPHA):
                # Cell is in front of detected obstacle - path should be clear
                # Cross-sensor validation: check if other sensors support blocking
                if self._is_path_blocked_by_other_sensors(p, sensor, x, y):
                    self.LOCCUPIED_STRENGTH = original_occupied_strength
                    self.LFREE_STRENGTH = original_free_strength
                    return self.lprior  # Other sensors corroborate obstacle
                # Otherwise, continue to free space processing
            # If cell is within HALFALPHA of detected distance, continue to occupancy check
        else:
            # Sensor returned max range - no obstacle detected, continue processing
            pass
        
        # Path is clear, apply optimized inverse sensor model
        # 优先检测墙体：确保任何距离的墙体第一次探测就变黑
        sensor_angle = sensor_pose_rel.theta
        is_side_sensor = abs(abs(sensor_angle) - math.pi/2) < math.pi/6  # 约90°±30°
        
        # 优先级1: 检查是否为墙体位置 (OCCUPIED region) - 最高优先级
        # 根本修复：消除扇形黑色区域的根源
        # 问题根源：同时检查角度范围和距离范围会形成扇形区域
        # 正确做法：只标记距离正好等于检测值的点（在HALFALPHA范围内），且这些点必须在传感器视野内
        # 关键：不要同时放宽角度和距离，只放宽距离（因为墙壁有厚度），角度必须严格限制
        # phi_sensor 已经计算好了：从传感器到单元格的角度相对于传感器方向的偏差
        # 标准传感器模型：只有当距离正好等于value（在HALFALPHA范围内）时，才标记为占用
        # 进一步优化：使用更严格的角度限制，只标记传感器射线上的点（缩小到70%的角度范围）
        if (value < max_range and 
            abs(phi_sensor) <= self.HALFBETA * 0.7 and  # 更严格的角度限制：缩小到70%（约7度），只标记射线上的点
            abs(r - value) <= self.HALFALPHA):    # 距离限制：只标记距离正好等于检测值的点（考虑墙壁厚度）
            
            # 额外检查：是否有其他传感器检测到更近的障碍物
            # 如果有，说明当前单元格可能在墙角外，不应该标记为墙
            has_closer_obstacle = False
            for other_sensor in range(sensor_num):
                if other_sensor == sensor:
                    continue
                other_value = self.prox_sensors.get_value(other_sensor)
                if other_value < max_range:
                    # 计算其他传感器到单元格的距离
                    other_pose_rel = self.prox_sensors.get_relative_sensor_pose(other_sensor)
                    other_x = p.x + other_pose_rel.x * cos_theta - other_pose_rel.y * sin_theta
                    other_y = p.y + other_pose_rel.x * sin_theta + other_pose_rel.y * cos_theta
                    dx_other = x - other_x
                    dy_other = y - other_y
                    r_other = math.sqrt(dx_other**2 + dy_other**2)
                    
                    # 计算其他传感器到单元格的角度
                    other_theta_global = normalize_angle(p.theta + other_pose_rel.theta)
                    phi_other = normalize_angle(math.atan2(dy_other, dx_other) - other_theta_global)
                    
                    # 如果其他传感器检测到更近的障碍物，且单元格在该障碍物附近
                    # 且单元格在该传感器的视野内
                    if (other_value < value and 
                        abs(r_other - other_value) < self.HALFALPHA * 2 and
                        abs(phi_other) <= self.HALFBETA):
                        has_closer_obstacle = True
                        break
            
            # 只有在没有更近障碍物的情况下才标记为墙
            if not has_closer_obstacle:
                base_logodds = math.log(0.85 / (1 - 0.85))  # l_occ
                
                # 强力增强：确保第一次探测就变黑
                if is_side_sensor:
                    logodds = base_logodds * self.LOCCUPIED_STRENGTH * self.SIDE_SENSOR_BOOST * self.CONVERGENCE_BOOST
                else:
                    logodds = base_logodds * self.LOCCUPIED_STRENGTH * self.CONVERGENCE_BOOST
            else:
                # 有更近的障碍物，返回未知
                logodds = self.lprior
                
        # 优先级2: 检查是否为空地区域 (FREE region) - 较低优先级
        # 修复墙角问题：在标记为空地之前，检查是否有其他传感器检测到更近的障碍物
        # 这样可以防止墙角被误判为空地
        elif (value < max_range and 
              r < (value - self.HALFALPHA) and  # 单元格在墙壁前方（超过HALFALPHA）
              r > 0.1 and  # 避免过近区域的误判
              abs(phi_sensor) < self.HALFBETA * 0.8):  # 缩小空闲检测锥角
            # 关键修复：检查是否有其他传感器检测到更近的障碍物
            # 如果有，说明单元格可能在墙角处，不应该标记为空地
            has_closer_obstacle = False
            for other_sensor in range(sensor_num):
                if other_sensor == sensor:
                    continue
                other_value = self.prox_sensors.get_value(other_sensor)
                if other_value < max_range and other_value < value:
                    # 计算其他传感器到单元格的距离
                    other_pose_rel = self.prox_sensors.get_relative_sensor_pose(other_sensor)
                    other_x = p.x + other_pose_rel.x * cos_theta - other_pose_rel.y * sin_theta
                    other_y = p.y + other_pose_rel.x * sin_theta + other_pose_rel.y * cos_theta
                    dx_other = x - other_x
                    dy_other = y - other_y
                    r_other = math.sqrt(dx_other**2 + dy_other**2)
                    
                    # 计算其他传感器到单元格的角度
                    other_theta_global = normalize_angle(p.theta + other_pose_rel.theta)
                    phi_other = normalize_angle(math.atan2(dy_other, dx_other) - other_theta_global)
                    
                    # 如果其他传感器检测到更近的障碍物，且单元格在该障碍物附近
                    # 且单元格在该传感器的视野内
                    if (abs(r_other - other_value) < self.HALFALPHA * 2 and 
                        abs(phi_other) < self.HALFBETA):
                        has_closer_obstacle = True
                        break
            
            # 只有在没有更近障碍物的情况下才标记为空地
            if not has_closer_obstacle:
                # Sensor detected obstacle and cell is between sensor and obstacle
                base_logodds = math.log(0.475 / (1 - 0.475))  # l_free
                
                # 修复墙壁穿透：降低空地检测强度，移除全局加速
                if is_side_sensor:
                    logodds = base_logodds * self.LFREE_STRENGTH * self.SIDE_SENSOR_BOOST
                else:
                    logodds = base_logodds * self.LFREE_STRENGTH
            else:
                # 有更近的障碍物，返回未知（可能是墙角）
                logodds = self.lprior
        else:
            # Default: unknown
            logodds = self.lprior
        
        # Restore original sensor strengths before returning
        self.LOCCUPIED_STRENGTH = original_occupied_strength
        self.LFREE_STRENGTH = original_free_strength
        
        return logodds


    # ==================================================================================
    # External Methods  
    # ==================================================================================
    # Update the occupancy grid based on the current pose

    def map(self, p):
        if self.arena is None:
            print("COMP329 >>>Please define the DEF parameter of the RectangleArena as ARENA in the scene tree.<<<", file=sys.stderr)
            return
        x_orig_offset = self.arena_width / 2
        y_orig_offset = self.arena_height / 2
        
        x_inc = self.arena_width / self.num_row_cells
        y_inc = self.arena_height / self.num_col_cells
        
        x_cell_offset = x_inc / 2
        y_cell_offset = y_inc / 2
        self.robot_pose.set_pose_position(p)
        
        newly_hard_locked = 0  # 本轮新硬锁定的单元格计数
        
        for i in range(len(self.grid)):
            # **硬锁定检查：完全跳过**
            if self.locked_cells[i] == 2:
                continue
            
            # Convert cell into a coordinate.  Recall that the arena is dimensions -n..+n
            x = x_inc * int(i % self.num_row_cells) - x_orig_offset + x_cell_offset
            y = -(y_inc * int(i / self.num_row_cells) - y_orig_offset + y_cell_offset)

            # **再查看功能：检查单元格是否被直接观察到**
            distance_to_cell = math.sqrt((p.x - x)**2 + (p.y - y)**2)
            is_reobservation = distance_to_cell < self.REOBSERVATION_DISTANCE
            
            if is_reobservation:
                # 机器人距离单元格很近，认为是"再查看"
                is_observed, is_occupied_observed = self._is_cell_directly_observed(p, x, y)
                
                if is_observed:
                    # 记录观察历史
                    self.observation_history[i].append(is_occupied_observed)
                    # 保持历史记录在限制范围内
                    if len(self.observation_history[i]) > self.MAX_OBSERVATION_HISTORY:
                        self.observation_history[i].pop(0)
                    
                    # 检查一致性：如果历史记录足够多，检查是否与当前地图一致
                    if len(self.observation_history[i]) >= 3:
                        current_prob = self.cell_probability(self.grid[i])
                        current_is_occupied = current_prob > 0.5
                        
                        # 计算历史记录中占多数的观察结果
                        occupied_count = sum(self.observation_history[i])
                        total_count = len(self.observation_history[i])
                        majority_is_occupied = occupied_count > total_count * 0.5
                        
                        # 检查一致性：如果历史记录与当前地图不一致，进行修正
                        if current_is_occupied != majority_is_occupied:
                            # 不一致：进行修正
                            if majority_is_occupied:
                                # 历史记录显示是障碍物，但地图显示是空地 -> 修正为障碍物
                                correction_value = math.log(0.85 / (1 - 0.85)) - self.lprior
                                self.grid[i] += correction_value * self.CORRECTION_STRENGTH
                            else:
                                # 历史记录显示是空地，但地图显示是障碍物 -> 修正为空地
                                correction_value = math.log(0.15 / (1 - 0.15)) - self.lprior
                                self.grid[i] += correction_value * self.CORRECTION_STRENGTH

            # **动态权重计算**
            update_count = self.update_counts[i]
            if update_count < self.MIN_UPDATES_SOFT_LOCK:
                # 探索期：高权重
                current_weight = 2.5
            elif self.locked_cells[i] == 1:
                # 软锁定期：极低权重（只允许微调）
                current_weight = 0.1
            else:
                # 评估期：正常权重
                current_weight = max(0.3, 2.5 - update_count * self.WEIGHT_DECAY_RATE)
            
            # **执行更新**
            # Monitor for fundamental errors: check if hard-locked cells change unexpectedly
            old_prob = None
            if self.locked_cells[i] == 2:
                old_prob = self.cell_probability(self.grid[i])
            
            update_value = self.inv_sensor_model(self.robot_pose, x, y) - self.lprior
            self.grid[i] += update_value * current_weight
            
            # **更新统计**
            self.update_counts[i] += 1
            prob = self.cell_probability(self.grid[i])
            
            # **错误监控：检测硬锁定单元格的异常变化**
            if old_prob is not None and old_prob < 0.1 and prob > 0.9:
                # Force revert to prevent error propagation
                self.grid[i] = math.log(0.1 / 0.9)  # Set back to low probability
            
            # **阶段晋升检查**
            self._update_lock_stage(i, prob, update_count)
            if self.locked_cells[i] == 2:
                newly_hard_locked += 1
        


    # ==================================================================================
    # Update the display using a grayscale to represent the different probabilities
    # Note that a percentage of coverage is generated, based on counting the number of
    # cells have have a probability < 0.1 (empty) or > 0.9 (occupied)

    def paint(self):

        if self.arena is None:
            print("COMP329 >>>Please define the DEF parameter of the RectangleArena as ARENA in the scene tree.<<<", file=sys.stderr)
            return

        if self.display is None:
            return

        # draw a backgound
        self.display.setColor(0xF0F0F0)
        self.display.fillRectangle(0, 0, self.device_width, self.device_height)
        
        # draw values for occupancy grid  
        self.coverage = 0.0  
        for i in range(len(self.grid)):
            p = self.cell_probability(self.grid[i])
            x = self.cell_width * int(i % self.num_row_cells)
            y = self.cell_height * int(i / self.num_row_cells)
                        
            if (p < 0.1):
                self.display.setColor(self.WHITE)
            elif (p < 0.2):
                self.display.setColor(0xDDDDDD)
            elif (p < 0.3):
                self.display.setColor(0xBBBBBB)
            elif (p < 0.4):
                self.display.setColor(0x999999)
            elif (p > 0.9):
                self.display.setColor(self.BLACK)
            elif (p > 0.8):
                self.display.setColor(0x222222)
            elif (p > 0.7):
                self.display.setColor(0x444444)
            elif (p > 0.6):
                self.display.setColor(0x666666)
            else:
                self.display.setColor(self.GRAY)
                
            self.display.fillRectangle(x, y, self.cell_width, self.cell_height)
            
            if(p < 0.1) or (p > 0.9):
                self.coverage += 1.0
        
        # normalise coverage
        self.coverage = self.coverage / len(self.grid)
        
        self.display.setColor(self.GRAY)
        # vertical lines
        x=0
        for i in range(self.num_row_cells):
            self.display.drawLine(x, 0, x, self.device_height)
            x += self.cell_width

        # horizontal lines
        y=0
        for j in range(self.num_col_cells):
            self.display.drawLine(0, y, self.device_width, y)
            y += self.cell_height
                
        # draw robot body - 修复几何锚定和比例问题
        # 将机器人的世界坐标转换为网格单元格坐标，然后转换为像素坐标
        x_orig_offset = self.arena_width / 2
        y_orig_offset = self.arena_height / 2
        x_inc = self.arena_width / self.num_row_cells
        y_inc = self.arena_height / self.num_col_cells
        
        # 计算机器人在网格中的位置（使用与网格绘制相同的逻辑）
        # 机器人世界坐标转换为相对于原点的坐标
        robot_world_x = self.robot_pose.x + x_orig_offset
        robot_world_y = self.arena_height / 2 - self.robot_pose.y
        
        # 转换为网格单元格索引（浮点数，表示在网格中的精确位置）
        robot_grid_x_float = robot_world_x / x_inc
        robot_grid_y_float = robot_world_y / y_inc
        
        # 转换为像素坐标（精确计算，使用round避免截断误差，然后转换为整数确保一致性）
        # 网格单元格从(0,0)开始，每个单元格宽度为cell_width，高度为cell_height
        # 机器人位置对应的像素坐标 = 网格索引 * 单元格大小
        robot_pixel_x = int(round(robot_grid_x_float * self.cell_width))
        robot_pixel_y = int(round(robot_grid_y_float * self.cell_height))
        
        # 方向线的起始点坐标（保持原位置不变）
        direction_start_x = robot_pixel_x
        direction_start_y = robot_pixel_y
        
        # 计算机器人主体（椭圆）的圆心坐标
        # 向右移动3格，向下移动3格（向下在屏幕坐标系中是增加y值）
        center_x = robot_pixel_x + 3 * self.cell_width
        center_y = robot_pixel_y + 3 * self.cell_height
        
        # 机器人半径（像素）- 基于网格单元格大小计算，确保与网格比例一致
        # 机器人实际半径：self.radius 米
        # 每个单元格代表的实际尺寸：x_inc 米
        # 机器人半径应该占据的单元格数：self.radius / x_inc
        # 转换为像素：robot_radius_pixels = (self.radius / x_inc) * cell_width
        # 简化：robot_radius_pixels = self.radius * cell_width / x_inc
        robot_radius_pixels = self.radius * self.cell_width / x_inc
        
        # 根据实际对比调整比例：如果当前直径为4，目标直径为3，比例因子为 3/4 = 0.75
        robot_radius_pixels = robot_radius_pixels * 0.75
        
        # 转换为整数（四舍五入）
        robot_radius_pixels = int(round(robot_radius_pixels))
        
        # 确保最小可见性（至少1像素，对应直径至少2像素）
        robot_radius_pixels = max(1, robot_radius_pixels)
        
        # 计算椭圆的左上角锚点（fillOval的参数）
        oval_left = center_x - robot_radius_pixels
        oval_top = center_y - robot_radius_pixels
        oval_width = robot_radius_pixels * 2
        oval_height = robot_radius_pixels * 2
        
        # 绘制机器人主体（白色填充）
        self.display.setColor(self.WHITE)
        self.display.fillOval(oval_left, oval_top, oval_width, oval_height)
        
        # 绘制机器人轮廓（深灰色边框）
        self.display.setColor(self.DARKGRAY)
        self.display.drawOval(oval_left, oval_top, oval_width, oval_height)
        
        # 绘制方向线 - 从原位置开始（direction_start_x, direction_start_y），长度为直径
        direction_length = robot_radius_pixels * 2  # 直径长度
        end_x = int(direction_start_x + math.cos(self.robot_pose.theta) * direction_length)
        end_y = int(direction_start_y - math.sin(self.robot_pose.theta) * direction_length)
        
        self.display.drawLine(direction_start_x, direction_start_y, end_x, end_y)                             
        
        # Provide coverage percentage
        self.display.setColor(0xF0F0F0)  # Off White
        self.display.fillRectangle(self.device_width-80, self.device_height-18, self.device_width-20, self.device_height)
        self.display.setColor(0x000000)  # Black
        self.display.drawRectangle(self.device_width-80, self.device_height-18, self.device_width-20, self.device_height)


        self.display.setFont("Arial", 10, True)
        self.display.drawText(f"{self.coverage * 100:.2f}%", self.device_width-60, self.device_height-14);

        # 显示锁定状态
        self.display.setColor(0x000000)
        self.display.drawText(f"Locked: {self.locked_count}/{len(self.grid)}", 
                             self.device_width-150, self.device_height-30)

    # ==================================================================================
    # 三阶段锁定机制核心方法
    # ==================================================================================
    
    def _update_lock_stage(self, cell_index, probability, update_count):
        """根据更新次数和稳定性晋升锁定阶段"""
        
        # 阶段0→1：软锁定（可修正但权重极低）
        if update_count >= self.MIN_UPDATES_SOFT_LOCK and self.locked_cells[cell_index] == 0:
            # 检查是否持续在阈值外（允许噪声缓冲带）
            is_stable_empty = probability < (0.1 + self.SENSOR_NOISE_MARGIN)
            is_stable_occupied = probability > (0.9 - self.SENSOR_NOISE_MARGIN)
            
            if is_stable_empty or is_stable_occupied:
                self.locked_cells[cell_index] = 1
        
        # 阶段1→2：硬锁定（永久冻结）
        elif update_count >= self.MIN_UPDATES_HARD_LOCK and self.locked_cells[cell_index] == 1:
            # 更严格的稳定性检查（需更极端的概率）
            is_confidently_empty = probability < (0.1 - self.PROB_CONFIDENCE_MARGIN)
            is_confidently_occupied = probability > (0.9 + self.PROB_CONFIDENCE_MARGIN)
            
            if is_confidently_empty or is_confidently_occupied:
                self.locked_cells[cell_index] = 2
                self.locked_count += 1

    # ==================================================================================
    # 辅助方法：支持锁定机制自测
    # ==================================================================================
    
    def get_grid_size(self):
        """获取网格总大小"""
        return len(self.grid)
    
    def get_locked_count(self):
        """获取硬锁定单元格数量"""
        return self.locked_count
    
    def get_soft_locked_count(self):
        """获取软锁定单元格数量"""
        return sum(1 for cell in self.locked_cells if cell == 1)
    
    def get_hard_locked_count(self):
        """获取硬锁定单元格数量"""
        return sum(1 for cell in self.locked_cells if cell == 2)
    
    def get_locked_ratio(self):
        """获取硬锁定比例"""
        return self.locked_count / len(self.grid)
    
    def is_cell_locked(self, index):
        """检查指定单元格锁定状态：0=解锁, 1=软锁定, 2=硬锁定"""
        return self.locked_cells[index]
    
    def get_update_count(self, cell_index):
        """获取指定单元格的更新次数"""
        return self.update_counts[cell_index]
    
    def get_cell_probability(self, cell_index):
        """获取指定单元格的概率"""
        return self.cell_probability(self.grid[cell_index])
    
    def get_num_row_cells(self):
        """获取网格行数"""
        return self.num_row_cells

 