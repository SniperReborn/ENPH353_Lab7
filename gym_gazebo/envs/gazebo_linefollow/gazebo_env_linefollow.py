
import cv2
import gym
import math
import rospy
import roslaunch
import time
import numpy as np

from cv_bridge import CvBridge, CvBridgeError
from gym import utils, spaces
from gym_gazebo.envs import gazebo_env
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from sensor_msgs.msg import Image
from time import sleep

from gym.utils import seeding


class Gazebo_Linefollow_Env(gazebo_env.GazeboEnv):

    def __init__(self):
        # Launch the simulation with the given launchfile name
        LAUNCH_FILE = '/home/fizzer/enph353_gym-gazebo-noetic/gym_gazebo/envs/ros_ws/src/linefollow_ros/launch/linefollow_world.launch'
        gazebo_env.GazeboEnv.__init__(self, LAUNCH_FILE)
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy('/gazebo/reset_world',
                                              Empty)

        self.action_space = spaces.Discrete(3)  # F,L,R
        self.reward_range = (-np.inf, np.inf)
        self.episode_history = []

        self._seed()

        self.bridge = CvBridge()
        self.timeout = 0  # Used to keep track of images with no line detected

    def find_centroid(self, cv_image, lower_bound, upper_bound, height, width):

        x_centroid = -1
        y_centroid = -1

        ## @brief crop image to just bottom quarter
        cv_image =  cv_image[int(3*height/4):int(height), 0:int(width)]

        ## @brief Convert to HSV
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        ## @brief Removes holes in binary threshold output without introducing gradient
        cv_image = cv2.GaussianBlur(cv_image, (5,5), 15)
        
        ## @brief Threshold masking to make only the path white
        mask = cv2.inRange(cv_image, lower_bound, upper_bound)

        ## @brief Find centroid of the white path; prevents division by zero
        Moment = cv2.moments(mask, binaryImage = True)
        if (Moment['m00'] != 0):
            x_centroid = float(Moment['m10']/Moment['m00'])
            y_centroid = float(Moment['m01']/Moment['m00']) + int(3*height/4)

        return x_centroid, y_centroid

    def display_hud(self, cv_image, state, action, reward, x_centroid, y_centroid):
        '''
            @brief Overlays state, action, and reward data on the camera feed.
        '''
        font = cv2.FONT_HERSHEY_SIMPLEX
        height, width = cv_image.shape[:2]

        # 1. Draw Bin Boundaries (visualizing the 10-bin state)
        for i in range(1, 10):
            cv2.line(cv_image, (int(i * width / 10), 0), (int(i * width / 10), height), (100, 100, 100), 1)

        # 2. Draw Centroid (Target)
        if x_centroid != -1:
            cv2.circle(cv_image, (int(x_centroid), int(y_centroid)), 10, (0, 0, 255), -1)
            cv2.putText(cv_image, "LINE", (int(x_centroid) + 15, int(y_centroid)), font, 0.5, (0, 0, 255), 1)

        # 3. Draw HUD Background (Semi-transparent rectangle for readability)
        cv2.rectangle(cv_image, (0, 0), (220, 110), (0, 0, 0), -1)
        
        # 4. Draw Text: State, Action, Reward
        state_str = "".join(map(str, state))
        action_names = {0: "FORWARD", 1: "LEFT", 2: "RIGHT"}
        
        cv2.putText(cv_image, f"STATE:  {state_str}", (10, 30), font, 0.6, (255, 255, 255), 2)
        cv2.putText(cv_image, f"ACTION: {action_names.get(action, 'WAIT')}", (10, 60), font, 0.6, (0, 255, 0), 2)
        cv2.putText(cv_image, f"REWARD: {reward}", (10, 90), font, 0.6, (0, 255, 255), 2)

        # 5. Display window
        cv2.imshow("Robot Vision", cv_image)
        cv2.waitKey(1)
    
    def process_image(self, data, action=-1, reward=0):
        '''
            @brief Coverts data into a opencv image and displays it
            @param data : Image data from ROS

            @retval (state, done)
        '''
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)

        height, width, channels = cv_image.shape
        # cv2.imshow("raw", cv_image)

        NUM_BINS = 10
        state = np.zeros(NUM_BINS, dtype=int)
        done = False

        ## @var lower_bound, upper_bound colour filter
        #  @brief Lower HSV boundary for line detection [H, S, V].
        lower_bound = np.array([99, 60, 60])
        upper_bound = np.array([120, 255, 255])

        x_centroid, y_centroid = self.find_centroid(cv_image, lower_bound, upper_bound, height, width)

        if x_centroid == -1:
            self.timeout += 1
            if self.timeout > 1:
                done = True
        else:
            self.timeout = 0
            done = False
            idx = int((x_centroid * NUM_BINS) // width)
            idx = np.clip(idx, 0, NUM_BINS - 1)
            state[idx] = 1

        return state, done, cv_image, x_centroid, y_centroid

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        self.episode_history.append(action)

        vel_cmd = Twist()

        if action == 0:  # FORWARD
            vel_cmd.linear.x = 0.4
            vel_cmd.angular.z = 0.0
        elif action == 1:  # LEFT
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = 0.5
        elif action == 2:  # RIGHT
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = -0.5

        self.vel_pub.publish(vel_cmd)

        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw', Image,
                                              timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        state, done, cv_image, x_c, y_c = self.process_image(data)

        # Set the rewards for your action
        if not done:
            if action == 0:  # FORWARD
                reward = 4
            elif action == 1:  # LEFT
                reward = 2
            else:
                reward = 2  # RIGHT
        else:
            reward = -200

        self.display_hud(cv_image, state, action, reward, x_c, y_c)

        return state, reward, done, {}

    def reset(self):

        print("Episode history: {}".format(self.episode_history))
        self.episode_history = []
        print("Resetting simulation...")
        # Resets the state of the environment and returns an initial
        # observation.
        rospy.wait_for_service('/gazebo/reset_simulation')
        try:
            # reset_proxy.call()
            self.reset_proxy()
        except (rospy.ServiceException) as e:
            print ("/gazebo/reset_simulation service call failed")

        # Unpause simulation to make observation
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            # resp_pause = pause.call()
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        # read image data
        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw',
                                              Image, timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        self.timeout = 0
        state, done, cv_img, x_c, y_c = self.process_image(data)

        return state
