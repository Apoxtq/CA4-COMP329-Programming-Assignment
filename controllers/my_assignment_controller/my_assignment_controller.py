"""my_assignment_controller controller."""

# ==============================================================
# COMP329 2024 Programming Assignment
# ==============================================================
# 
# The aim of the assignment is to move the robot around the arena
# in such a way as to generate an occupancy grid map of the arena
# itself.  Full details can be found on CANVAS for COMP329
#
# This controller file simply creates a controller and initialises
# the occupancy grid class.  You will need to complete the code in
# the occupancy grid class to implement the inverse sensor model
# and complete the update method.
#
# Note that the size of the occupancy grid can be changed (see below)
# as well as the update frequency of the map, and whether or not a
# map is generated. Changing these values may be useful during the
# debugging phase, but ensure that the solution you submit generates
# an occupancy grid map of size 100x100 cells.
#
# Note that this class makes the following assumptions:
#
#	PioneerCLNav
#	============
#	You have a navigator class called PioneerCLNav that implements
#	the following methods (based on Lab Tutorial 6):
#	  - a constructor that takes two arguments, an instance of a Supervisor
#	    robot object and an instance of a PioneerSimpleProxSensors
#	  - set_goal() which defines a destination pose
#	  - update() that makes any changes necessary as part of navigation
#	You can replace these with other calls if you want to use a different
#	class or means of navigation.  Note this is NOT included.
#	Note - if you use a different class you must implement a method called
#	get_real_pose() that returns an object of type Pose representing the true
#	location of the robot.  Examples of this class are used in Lab Tutorials 3 and 6.
#
#	PioneerSimpleProxSensors
#	========================
#	You have a sensor class based on the work in Lab 5.  This is used by
#	navigator class, but could also be used by a navigator class.  Code
#	for the version used in the tutorial is included with the assignment.
#
#	Pose
#	====
#	This is the latest version of the Pose class (it includes some additional
#	methods used in Lab Tutorial 6), and is used throughout the COMP329
#	code base.  A version is included with the assignment.
#
#	OccupancyGrid
#	=============
#	You have an occupancy grid class.  The constructor takes the following
#	arguments:
#	  - an instance of a Supervisor robot object
#	  - the number of cells per meter.  The higher the number, the higher
#	    the resolution of the map.  I recommend between 5-20.
#	  - the name of the display object on the robot where the map appears
#	  - the initial pose of the robot
#	  - an instance of the PioneerSimpleProxSensors object
#
#	To update the occupancy grid, call the map() method with the current Pose
#	To draw the occupancy grid, call the paint() method
#
#
# ==============================================================

from controller import Supervisor  # type: ignore[reportMissingImports]
import pioneer_clnav as pn
import pioneer_simpleproxsensors as psps
import occupancy_grid as ogrid
import math
import pose
import random

# ==================================================================================
# Main Methods 
# ==================================================================================  

def run_robot(robot):
        
    # get the time step of the current world.
    timestep = int(robot.getBasicTimeStep())

    # ---------------------------------------------------------------------------
    # initialise other classes such as the proximity and occupancy grid classes
    # ---------------------------------------------------------------------------

    pps = psps.PioneerSimpleProxSensors(robot)
    nav = pn.PioneerCLNav(robot, pps)

    # 2nd argument determines how many cells per meter of the arena.
    # Use 10 for testing navigation, but 20 for high-quality map (slow)
    # 注意：最终提交需要使用20来生成100x100的地图
    occupancy_grid = ogrid.OccupancyGrid(robot, 20, "display", nav.get_real_pose(), pps)

    # ---------------------------------------------------------------------------
    # Initialise your exploration approach.  Here we just set an initial
    # way point as the goal.
    # 参考项目：随机选择未知单元格作为目标
    nav.set_goal(pose.Pose(0, 0, 0))
    
    # ---------------------------------------------------------------------------
    # Main loop:
    # 终止条件：覆盖率达到96%或更高
    while robot.step(timestep) != -1 and occupancy_grid.get_coverage() < 0.96:

        # ---------------------------------------------------------------------------
        # Add code to manage the movement or navigation here.  Remember not to write
        # blocking code, as the robot should loop here and update the map every cycle
        # 参考项目的探索策略：当到达目标或超时时，随机选择未知单元格作为新目标
        
        if nav.update():
            # 到达目标或超时，选择新的未知单元格作为目标
            grid_size = occupancy_grid.get_grid_size()
            cell = int(random.random() * grid_size)  # 随机选择一个单元格
            
            # 检查该单元格是否为未知区域（概率在0.1-0.9之间）
            cell_prob = occupancy_grid.get_cell_probability(cell)
            if cell_prob > 0.1 and cell_prob < 0.9:
                # 转换为世界坐标
                x_orig_offset = occupancy_grid.get_arena_width() / 2.0
                y_orig_offset = occupancy_grid.get_arena_height() / 2.0
                x_inc = occupancy_grid.get_arena_width() / occupancy_grid.get_num_row_cells()
                y_inc = occupancy_grid.get_arena_height() / occupancy_grid.get_num_col_cells()
                x_cell_offset = x_inc / 2.0
                y_cell_offset = y_inc / 2.0
                
                x = x_inc * (cell % occupancy_grid.get_num_row_cells()) - x_orig_offset + x_cell_offset
                y = -(y_inc * (cell // occupancy_grid.get_num_row_cells()) - y_orig_offset + y_cell_offset)
                
                # 设置新目标并重置计时器
                nav.set_goal(pose.Pose(x, y, 0))
                nav.reset_timer()

        # ----------------------------------------------------------------------------
        # the following two lines update the occupancy grid, and then display the grid
        # Comment out the method paint() if you don't want to see the occupancy grid

        occupancy_grid.map(nav.get_real_pose())
        occupancy_grid.paint()
        # ----------------------------------------------------------------------------
    

    nav.update()  # ensures motors come to a stop

    # Enter here exit cleanup code.
    print("Map complete! Coverage: {:.2f}%".format(occupancy_grid.get_coverage() * 100))

            
if __name__ == "__main__":
    # ---------------------------------------------------------------------------
    # create the Supervised Robot instance.
    # ---------------------------------------------------------------------------
    my_robot = Supervisor()
    run_robot(my_robot)