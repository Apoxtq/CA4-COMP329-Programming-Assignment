# pioneer_clnav Class Definition
# File: pioneer_clnav.py
# Date: 12th Nov 2024
# Description: 
# Author: Terry Payne (trp@liv.ac.uk)

# ==============================================================
# COMP329 2024 Programming Assignment
# ==============================================================
# 
# The aim of the assignment is to move the robot around the arena
# in such a way as to generate an occupancy grid map of the arena
# itself.  Full details can be found on CANVAS for COMP329
#
# This copy of the navigator class is the same as that downloaded from
# COMP329 Lab Tutorial 6.  If you have completed the lab, then replace this
# file with your completed version.
#
# You can also develop a completely different implementation of the
# navigator class; however, ensure that it implements the method
#
#      get_real_pose(self):
#
# The easiest thing is to reuse the implementation of this method
# from this class.
# ==============================================================


import math
import pose
import pioneer_simpleproxsensors as psps

class PioneerCLNav:
    """ A custom class to demonstrate a closed loop controller with bug1 """

    WALLFOLLOWING = True
    GOALSEEKING = False
    WF_HIT = 0
    WF_SEARCH = 1
    WF_LEAVE = 2
    WF_ROTATE = 3

    BUG_RADIUS = 0.4    # For wall following, allow a greater distance to hit/leave points
    GOAL_RADIUS = 0.2   # If the robot is this dist from goal, then success (参考项目使用0.2)
    GOAL_VEL = 1        # min velocity when robot reaches goal before stopping
    START_VEL = 3       # Initial move velocity
    ACCEL_DIST = 0.4    # Accelerate up to distance away from the start  
    DECEL_DIST = 0.8    # Decelerate when this distance away from the goal  
    ACCEL_ANGLE = 0.524 # Decelerate rotation when this angle (rads) from goal
    WF_AHEAD_DIST = 0.4 # Distance when starting wall following
    WF_DIST = 0.25      # Distance when wall following (参考项目使用0.25)
    WF_VEL = 5          # Default velocity when wall following
    BEARING_ERROR = math.pi / 64.0  # error for bearing from start
    MIN_DIST = 0.2      # minimum distance

    # ==================================================================================
    # Constructor
    # ==================================================================================
    def __init__(self, robot, prox_sensors):
        
        self.robot = robot
        self.robot_node = self.robot.getSelf()    # reference to the robot node
        self.pps = prox_sensors                   # reference to the sensor model
        self.goal = self.get_real_pose()          # assume the goal is our current position
        self.start = self.get_real_pose()         # retain our initial position
        self.state = self.GOALSEEKING

        self.prev_error = 0              # Reset values used by the PID controller
        self.total_error = 0             # Reset values used by the PID controller
        self.pid_counter = 0
        self.pid_diff = 0.0
    
        # enable motors
        self.left_motor = self.robot.getDevice('left wheel')
        self.right_motor = self.robot.getDevice('right wheel')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        
        self.max_vel = self.left_motor.getMaxVelocity()
        
        # Bumper sensor and timing
        self.ts = self.robot.getDevice('touch sensor')
        self.time_step = int(round(self.robot.getBasicTimeStep()))
        if self.ts:
            self.ts.enable(self.time_step)
        self.movement_counter = 0
        self.timer = 0
        self.decel_counter = 0
        
        # Navigation state variables
        self.bearing = 0.0
        self.goal_distance = 0.0
        self.goal_reachable = False
        self.reachable = True
        self.wf_state = self.WF_HIT
        self.hit_point = None
        self.leave_point = None
        self.leave_dist = 0.0
                
        # Initialise motor velocity
        self.stop()
        #self.left_motor.setVelocity(0.0)
        #self.right_motor.setVelocity(0.0)       

    # ==================================================================================
    # Internal (helper) methods
    # ==================================================================================
    def set_velocity(self, lv, rv):
        self.left_motor.setVelocity(lv)
        self.right_motor.setVelocity(rv)       

    # returns the range to an obstacle in front of the robot
    # up to max_range. Used to trigger wall following
    def range_to_frontobstacle(self):
        range = min(self.pps.get_maxRange(),
                    self.pps.get_value(2),
                    self.pps.get_value(3),
                    self.pps.get_value(4),
                    self.pps.get_value(5))
        return range

    def range_to_frontcornerobstacle(self):
        range = min(self.pps.get_maxRange(),
                    self.pps.get_value(1),
                    self.pps.get_value(2),
                    self.pps.get_value(5),
                    self.pps.get_value(6))
        return range

    def range_to_leftobstacle(self):
        range = min(self.pps.get_maxRange(),
                    self.pps.get_value(0),
                    self.pps.get_value(15),
                    self.pps.get_value(14))
        return range

    # ==================================================================================
    # Internal (navigation) methods
    # ==================================================================================

    def pid(self, error):
        """PID控制器"""
        kp = 10.0  # proportional weight
        kd = 30.0  # differential weight
        ki = 0.0   # integral weight
        
        prop = error
        self.total_error += error
        
        if (self.pid_counter % 4) == 0:
            self.pid_diff = error - self.prev_error
            self.prev_error = error
        self.pid_counter += 1
        
        return (kp * prop) + (ki * self.total_error) + (kd * self.pid_diff)

    # ==================================================================================
    def adjust_velocity(self, angle, velocity):
        """根据角度调整速度以跟踪目标方向"""
        rotate_vel = min(self.max_vel, abs(angle * self.max_vel / self.ACCEL_ANGLE))
        
        # 确定转向方向
        if angle < 0:
            rotate_vel = -rotate_vel
        
        lv = min(self.max_vel, velocity - rotate_vel)
        rv = min(self.max_vel, velocity + rotate_vel)
        self.set_velocity(lv, rv)
        
    # ==================================================================================
    def rotate(self, angle, velocity):
        """旋转到指定角度"""
        # 检查是否已经到达正确的方向
        if abs(angle) < 0.1:
            return True
        self.adjust_velocity(angle, self.WF_VEL)
        return False

    # ==================================================================================
    def track_leave_point(self, p):
        """追踪离开点（距离目标最近的点）"""
        dist = p.get_range(self.goal)
        if dist < self.leave_dist:
            self.leave_dist = dist
            self.leave_point = pose.Pose(p.x, p.y, p.theta)

    # ==================================================================================
    # Main logic for the Bug 1 Algorithm
    # ==================================================================================
    # Note we don't handle unaccessible goals
    def bug1(self, p):
        """Bug1算法主逻辑"""
        hit_dist = p.get_range(self.hit_point) if self.hit_point else float('inf')
        
        if self.wf_state == self.WF_ROTATE:
            # 准备离开，需要旋转到目标方向
            self.bearing = p.get_bearing(self.goal)
            if self.rotate(self.bearing, self.WF_VEL):
                self.state = self.GOALSEEKING
                self.start = self.get_real_pose()  # 重置起点
            return
        
        if self.wf_state == self.WF_LEAVE:
            # 检查是否穿过m-line（起点到目标的直线）
            if (abs(self.start.get_bearing(p) - self.bearing) < self.BEARING_ERROR and
                p.get_range(self.goal) < self.goal_distance and
                p.get_range(self.goal) > self.MIN_DIST):
                self.goal_reachable = True
            
            # 找到离开点，现在需要旋转到目标
            if p.get_range(self.leave_point) < self.BUG_RADIUS and self.goal_reachable:
                self.start = pose.Pose(p.x, p.y, p.theta)
                
                delta_x = self.goal.x - self.start.x
                delta_y = self.goal.y - self.start.y
                self.goal_distance = math.sqrt(delta_x**2 + delta_y**2)
                
                self.wf_state = self.WF_ROTATE
            return
        
        if self.wf_state == self.WF_SEARCH:
            # 检查是否穿过m-line
            if (abs(self.start.get_bearing(p) - self.bearing) < self.BEARING_ERROR and
                p.get_range(self.goal) < self.goal_distance):
                self.goal_reachable = True
            
            # 追踪距离目标，检查是否回到hit point
            if hit_dist < self.BUG_RADIUS:
                if self.goal_reachable:
                    self.wf_state = self.WF_LEAVE
                else:
                    self.reachable = False
            else:
                self.track_leave_point(p)
        
        if self.wf_state == self.WF_HIT:
            # 不想在移动之前检查hit point
            self.start = pose.Pose(p.x, p.y, p.theta)
            self.goal_distance = p.get_range(self.goal)
            self.goal_reachable = False
            
            if hit_dist > self.BUG_RADIUS:
                self.wf_state = self.WF_SEARCH
            self.track_leave_point(p)
        
        self.wall_following(p)
           
    # ==================================================================================
    def wall_following(self, p):
        """沿墙跟随算法"""
        self.decel_counter = 0
        
        # 前方是否有障碍物？如果有，向右旋转（绕右轮）
        front_range = min(self.range_to_frontobstacle(),
                         self.range_to_frontcornerobstacle())
        if front_range <= self.WF_AHEAD_DIST:
            self.set_velocity(self.WF_VEL, 0.0)
        else:
            left_range = self.range_to_leftobstacle()
            if left_range < self.pps.get_maxRange():
                error = left_range - self.WF_DIST
                control = self.pid(error)
                
                # 保持控制在一定范围内
                control = min(control, self.WF_VEL)
                control = max(control, -self.WF_VEL)
                self.set_velocity(self.WF_VEL, self.WF_VEL + control)
            else:
                # 没有墙，转向
                self.set_velocity(self.WF_VEL * 0.25, self.WF_VEL * 0.75)

    # ==================================================================================
    def goal_seeking(self, p):
        """目标寻找算法"""
        accel_rate = (self.max_vel - self.START_VEL) / self.ACCEL_DIST
        decel_rate = (self.max_vel - self.GOAL_VEL) / (self.DECEL_DIST - self.GOAL_RADIUS)
        y_intercept = self.max_vel - (decel_rate * self.DECEL_DIST)
        start_dist = p.get_range(self.start)  # 距离起点的距离
        
        goal_dist = p.get_range(self.goal)   # 距离目标的距离
        self.bearing = p.get_bearing(self.goal)  # 到目标的方向
        
        obstacle_dist = self.range_to_frontobstacle()
        
        if obstacle_dist <= self.WF_DIST:
            # 遇到障碍物，切换到沿墙跟随
            self.state = self.WALLFOLLOWING
            self.wf_state = self.WF_HIT
            self.prev_error = 0
            self.total_error = 0
            self.pid_counter = 0
            self.pid_diff = 0.0
            self.hit_point = pose.Pose(p.x, p.y, p.theta)
            self.leave_point = pose.Pose(p.x, p.y, p.theta)
            self.leave_dist = goal_dist
        else:
            # 计算离开起点时的加速速度
            accel_vel = min(self.max_vel, (start_dist * accel_rate) + self.START_VEL)
            # 计算接近目标时的减速速度
            decel_vel = min(self.max_vel, (goal_dist * decel_rate) + y_intercept)
            
            # 更新减速速度（例如接近障碍物时）
            if (obstacle_dist - self.WF_DIST) < self.DECEL_DIST:
                decel_vel = min(decel_vel,
                              ((obstacle_dist - self.WF_DIST) * decel_rate) + y_intercept)
                
                self.decel_counter += 1
                
                # 如果减速时间太长，会前进，然后开始沿墙跟随
                if self.decel_counter > 60:
                    self.set_velocity(self.max_vel / 2, self.max_vel / 6)
                    
                    self.state = self.WALLFOLLOWING
                    self.wf_state = self.WF_HIT
                    self.prev_error = 0
                    self.total_error = 0
                    self.pid_counter = 0
                    self.pid_diff = 0.0
                    self.hit_point = pose.Pose(p.x, p.y, p.theta)
                    self.leave_point = pose.Pose(p.x, p.y, p.theta)
                    self.leave_dist = goal_dist
                elif self.decel_counter > 50:
                    self.set_velocity(self.max_vel / 2, self.max_vel / 6)
            
            # 确定最终速度
            final_vel = min(decel_vel, accel_vel)
            self.adjust_velocity(self.bearing, final_vel)

    # ==================================================================================
    # External methods (Navigation)
    # ==================================================================================

    # ==================================================================================
    def stop(self):
        self.set_velocity(0.0, 0.0)

    # ==================================================================================
    # Get Real Pose - ask the supervisor where the robot is
    # ================================================================================== 
    def get_real_pose(self):
        if self.robot_node is None:
            return pose.Pose(0, 0, 0)
            
        real_pos = self.robot_node.getPosition()
        rot = self.robot_node.getOrientation()
        theta = math.atan2(-rot[0], rot[3])
        halfpi = math.pi / 2
        theta2 = theta + halfpi
        if (theta > halfpi):
            theta2 = -(3 * halfpi) + theta
        
        return pose.Pose(real_pos[0], real_pos[1], theta2)

    # ==================================================================================
    # Go to some pose
    # ==================================================================================
    # update() updates the current action of the robot in moving to the goal
    # returns false if at goal or true if moving

    def update(self):
        """更新机器人导航状态"""
        p = self.get_real_pose()
        if p.get_range(self.goal) < self.GOAL_RADIUS:
            self.stop()
            return True  # 到达目标
        
        # 处理bumper传感器碰撞
        if self.ts:
            v = self.ts.getValue()
            if v > 0:
                self.movement_counter = 31
        
        # 正常情况下，机器人遵循标准导航程序
        if self.movement_counter == 0:
            if self.state == self.GOALSEEKING:
                self.goal_seeking(p)
            else:
                self.bug1(p)
            
            self.timer += 1  # 增加计时器
        # 如果机器人撞到墙，会后退然后向左转
        elif self.movement_counter >= 23:
            self.set_velocity(-self.max_vel / 1.5, -self.max_vel / 1.5)
            self.movement_counter -= 1
        else:
            self.set_velocity(-self.max_vel / 8, -self.max_vel / 2)
            self.movement_counter -= 1
        
        # 在一定时间后放弃寻找目标，设置新目标
        if self.timer > 4000:
            return True
        else:
            if self.reachable:
                return False  # 尚未找到目标
            else:
                return True   # 目标不可达，设置新目标
    
    def set_goal(self, p):
        """设置目标位置"""
        self.goal = pose.Pose(p.x, p.y, p.theta)
        self.start = self.get_real_pose()
        self.state = self.GOALSEEKING
        
        # 设置起点和目标之间的距离、方向，以及目标是否可达
        delta_x = self.goal.x - self.start.x
        delta_y = self.goal.y - self.start.y
        self.goal_distance = math.sqrt(delta_x**2 + delta_y**2)
        self.bearing = self.start.get_bearing(self.goal)
        self.goal_reachable = False
        self.reachable = True
        
        # 初始化wall following状态
        self.wf_state = self.WF_HIT
        self.hit_point = pose.Pose(self.start.x, self.start.y, self.start.theta)
        self.leave_point = pose.Pose(self.start.x, self.start.y, self.start.theta)
        self.leave_dist = self.goal_distance
        
        self.update()
    
    def reset_timer(self):
        """重置计时器（当设置新目标时）"""
        self.timer = 0
