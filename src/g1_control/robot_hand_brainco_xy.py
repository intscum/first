from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber # dds
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_                           # idl
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

from teleop.robot_control.hand_retargeting import HandRetargeting, HandType
import numpy as np
from enum import IntEnum
import threading
import time
from multiprocessing import Process, Array

import logging_mp
logger_mp = logging_mp.getLogger(__name__)

brainco_Num_Motors = 6
kTopicbraincoLeftCommand = "rt/brainco/left/cmd"
kTopicbraincoLeftState = "rt/brainco/left/state"
kTopicbraincoRightCommand = "rt/brainco/right/cmd"
kTopicbraincoRightState = "rt/brainco/right/state"

class Brainco_Controller_ctrl:
    def __init__(self, left_gripper_trigger_in, left_gripper_squeeze_in, right_gripper_trigger_in, right_gripper_squeeze_in, 
                       dual_hand_data_lock = None, dual_hand_state_array = None, dual_hand_action_array = None, fps = 100.0, Unit_Test = False, simulation_mode = False,
                       xr_motion_data_ready_in = None):
        logger_mp.info("Initialize Brainco_Controller_ctrl...")
        self.fps = fps
        self.hand_sub_ready = False
        self.Unit_Test = Unit_Test
        self.simulation_mode = simulation_mode

        if not self.Unit_Test:
            self.hand_retargeting = HandRetargeting(HandType.BRAINCO_HAND)
        else:
            self.hand_retargeting = HandRetargeting(HandType.BRAINCO_HAND_Unit_Test)

        # initialize handcmd publisher and handstate subscriber
        self.LeftHandCmb_publisher = ChannelPublisher(kTopicbraincoLeftCommand, MotorCmds_)
        self.LeftHandCmb_publisher.Init()
        self.RightHandCmb_publisher = ChannelPublisher(kTopicbraincoRightCommand, MotorCmds_)
        self.RightHandCmb_publisher.Init()

        self.LeftHandState_subscriber = ChannelSubscriber(kTopicbraincoLeftState, MotorStates_)
        self.LeftHandState_subscriber.Init()
        self.RightHandState_subscriber = ChannelSubscriber(kTopicbraincoRightState, MotorStates_)
        self.RightHandState_subscriber.Init()

        # Shared Arrays for hand states
        self.left_hand_state_array  = Array('d', brainco_Num_Motors, lock=True)  
        self.right_hand_state_array = Array('d', brainco_Num_Motors, lock=True)

        # initialize subscribe thread
        self.subscribe_state_thread = threading.Thread(target=self._subscribe_hand_state)
        self.subscribe_state_thread.daemon = True
        self.subscribe_state_thread.start()

        while not self.hand_sub_ready:
            time.sleep(0.1)
            logger_mp.warning("[Brainco_Controller_ctrl] Waiting to subscribe dds...")
        logger_mp.info("[Brainco_Controller_ctrl] Subscribe dds ok.")

        hand_control_process = Process(target=self.control_process, args=(left_gripper_trigger_in, left_gripper_squeeze_in, right_gripper_trigger_in, right_gripper_squeeze_in, 
                                                                          self.left_hand_state_array, self.right_hand_state_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array,
                                                                          xr_motion_data_ready_in))
        hand_control_process.daemon = True
        hand_control_process.start()

        logger_mp.info("Initialize Brainco_Controller_ctrl OK!\n")

    def _subscribe_hand_state(self):
        while True:
            left_hand_msg  = self.LeftHandState_subscriber.Read()
            right_hand_msg = self.RightHandState_subscriber.Read()
            if left_hand_msg is not None and right_hand_msg is not None:
                # Update left hand state
                for idx, id in enumerate(Brainco_Left_Hand_JointIndex):
                    self.left_hand_state_array[idx] = left_hand_msg.states[id].q
                # Update right hand state
                for idx, id in enumerate(Brainco_Right_Hand_JointIndex):
                    self.right_hand_state_array[idx] = right_hand_msg.states[id].q
                self.hand_sub_ready = True
            time.sleep(0.002)

    def ctrl_dual_hand(self, left_q_target, right_q_target):
        """
        Set current left, right hand motor state target q
        """
        for idx, id in enumerate(Brainco_Left_Hand_JointIndex):             
            self.left_hand_msg.cmds[id].q = left_q_target[idx]
        for idx, id in enumerate(Brainco_Right_Hand_JointIndex):             
            self.right_hand_msg.cmds[id].q = right_q_target[idx] 

        self.LeftHandCmb_publisher.Write(self.left_hand_msg)
        self.RightHandCmb_publisher.Write(self.right_hand_msg)
        # logger_mp.debug("hand ctrl publish ok.")
    
    def control_process(self, left_gripper_trigger_in, left_gripper_squeeze_in, right_gripper_trigger_in, right_gripper_squeeze_in,
                              left_hand_state_array, right_hand_state_array, dual_hand_data_lock = None, dual_hand_state_array = None, dual_hand_action_array = None,
                              xr_motion_data_ready_in = None):
        self.running = True

        left_q_target  = np.full(brainco_Num_Motors, 0.0, dtype=float)
        right_q_target = np.full(brainco_Num_Motors, 0.0, dtype=float)

        # initialize brainco hand's cmd msg
        self.left_hand_msg  = MotorCmds_()
        self.left_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Brainco_Left_Hand_JointIndex))]
        self.right_hand_msg = MotorCmds_()
        self.right_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Brainco_Right_Hand_JointIndex))]

        for idx, id in enumerate(Brainco_Left_Hand_JointIndex):
            self.left_hand_msg.cmds[id].q = 0.0
            self.left_hand_msg.cmds[id].dq = 1.0
        for idx, id in enumerate(Brainco_Right_Hand_JointIndex):
            self.right_hand_msg.cmds[id].q = 0.0
            self.right_hand_msg.cmds[id].dq = 1.0

        try:
            while self.running:
                start_time = time.time()
                # trigger value range: [10.0, 0.0], 10.0 means no press, 0.0 means full press
                # squeeze value range: [0.0, 1.0],   0.0 means no press, 1.0 means full press
                with left_gripper_trigger_in.get_lock():
                    left_trigger_value = left_gripper_trigger_in.value
                with left_gripper_squeeze_in.get_lock():
                    left_squeeze_value = left_gripper_squeeze_in.value
                with right_gripper_trigger_in.get_lock():
                    right_trigger_value = right_gripper_trigger_in.value
                with right_gripper_squeeze_in.get_lock():
                    right_squeeze_value = right_gripper_squeeze_in.value
                if xr_motion_data_ready_in is not None:
                    with xr_motion_data_ready_in.get_lock():
                        xr_motion_data_ready = xr_motion_data_ready_in.value
                else:
                    xr_motion_data_ready = True

                state_data = np.concatenate((np.array(left_hand_state_array[:]), np.array(right_hand_state_array[:])))

                if xr_motion_data_ready:
                    # In the official document, the angles are in the range [0, 1] ==> 0.0: fully open  1.0: fully closed
                    left_triger_value = (10.0 - left_trigger_value) / 10.0
                    left_q_target[0]  = np.clip((left_triger_value - 0.5) / 0.5, 0.0, 0.98) # thumb-aux
                    left_q_target[1]  = np.clip(left_triger_value / 0.5, 0.0, 0.7) # thumb
                    left_q_target[2]  = np.clip(left_squeeze_value, 0.0, 0.98)                   # index
                    left_q_target[3]  = np.clip(left_triger_value, 0.0, 0.98)   # middle
                    left_q_target[4]  = np.clip(left_triger_value, 0.0, 0.98)   # ring
                    left_q_target[5]  = np.clip(left_triger_value, 0.0, 0.98)   # pinky

                    right_triger_value = (10.0 - right_trigger_value) / 10.0
                    right_q_target[0] = np.clip((right_triger_value - 0.5) / 0.5, 0.0, 0.98)
                    right_q_target[1] = np.clip(right_triger_value / 0.5, 0.0, 0.7)
                    right_q_target[2] = np.clip(right_squeeze_value, 0.0, 0.98)                  # index
                    right_q_target[3] = np.clip(right_triger_value, 0.0, 0.98)  # middle
                    right_q_target[4] = np.clip(right_triger_value, 0.0, 0.98)  # ring
                    right_q_target[5] = np.clip(right_triger_value, 0.0, 0.98)  # pinky

                # get dual hand state
                action_data = np.concatenate((left_q_target, right_q_target))
                if dual_hand_state_array and dual_hand_action_array:
                    with dual_hand_data_lock:
                        dual_hand_state_array[:] = state_data
                        dual_hand_action_array[:] = action_data

                self.ctrl_dual_hand(left_q_target, right_q_target)
                current_time = time.time()
                time_elapsed = current_time - start_time
                sleep_time = max(0, (1 / self.fps) - time_elapsed)
                time.sleep(sleep_time)
        finally:
            logger_mp.info("Brainco_Controller_ctrl has been closed.")


class Brainco_Controller_hand:
    def __init__(self, left_hand_array, right_hand_array, dual_hand_data_lock = None, dual_hand_state_array = None,
                       dual_hand_action_array = None, fps = 100.0, Unit_Test = False, simulation_mode = False, xr_motion_data_ready_in = None):
        logger_mp.info("Initialize Brainco_Controller_hand...")
        self.fps = fps
        self.hand_sub_ready = False
        self.Unit_Test = Unit_Test
        self.simulation_mode = simulation_mode

        if not self.Unit_Test:
            self.hand_retargeting = HandRetargeting(HandType.BRAINCO_HAND)
        else:
            self.hand_retargeting = HandRetargeting(HandType.BRAINCO_HAND_Unit_Test)


        # initialize handcmd publisher and handstate subscriber
        self.LeftHandCmb_publisher = ChannelPublisher(kTopicbraincoLeftCommand, MotorCmds_)
        self.LeftHandCmb_publisher.Init()
        self.RightHandCmb_publisher = ChannelPublisher(kTopicbraincoRightCommand, MotorCmds_)
        self.RightHandCmb_publisher.Init()

        self.LeftHandState_subscriber = ChannelSubscriber(kTopicbraincoLeftState, MotorStates_)
        self.LeftHandState_subscriber.Init()
        self.RightHandState_subscriber = ChannelSubscriber(kTopicbraincoRightState, MotorStates_)
        self.RightHandState_subscriber.Init()

        # Shared Arrays for hand states
        self.left_hand_state_array  = Array('d', brainco_Num_Motors, lock=True)  
        self.right_hand_state_array = Array('d', brainco_Num_Motors, lock=True)

        # initialize subscribe thread
        self.subscribe_state_thread = threading.Thread(target=self._subscribe_hand_state)
        self.subscribe_state_thread.daemon = True
        self.subscribe_state_thread.start()

        while not self.hand_sub_ready:
            time.sleep(0.1)
            logger_mp.warning("[Brainco_Controller_hand] Waiting to subscribe dds...")
        logger_mp.info("[Brainco_Controller_hand] Subscribe dds ok.")

        hand_control_process = Process(target=self.control_process, args=(left_hand_array, right_hand_array,  self.left_hand_state_array, self.right_hand_state_array,
                                                                          dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, xr_motion_data_ready_in))
        hand_control_process.daemon = True
        hand_control_process.start()

        logger_mp.info("Initialize Brainco_Controller_hand OK!")

    def _subscribe_hand_state(self):
        while True:
            left_hand_msg  = self.LeftHandState_subscriber.Read()
            right_hand_msg = self.RightHandState_subscriber.Read()
            if left_hand_msg is not None and right_hand_msg is not None:
                # Update left hand state
                for idx, id in enumerate(Brainco_Left_Hand_JointIndex):
                    self.left_hand_state_array[idx] = left_hand_msg.states[id].q
                # Update right hand state
                for idx, id in enumerate(Brainco_Right_Hand_JointIndex):
                    self.right_hand_state_array[idx] = right_hand_msg.states[id].q
                self.hand_sub_ready = True
            time.sleep(0.002)

    def ctrl_dual_hand(self, left_q_target, right_q_target):
        """
        Set current left, right hand motor state target q
        """
        for idx, id in enumerate(Brainco_Left_Hand_JointIndex):             
            self.left_hand_msg.cmds[id].q = left_q_target[idx]
        for idx, id in enumerate(Brainco_Right_Hand_JointIndex):             
            self.right_hand_msg.cmds[id].q = right_q_target[idx] 

        self.LeftHandCmb_publisher.Write(self.left_hand_msg)
        self.RightHandCmb_publisher.Write(self.right_hand_msg)
        # logger_mp.debug("hand ctrl publish ok.")
    
    def control_process(self, left_hand_array, right_hand_array, left_hand_state_array, right_hand_state_array,
                              dual_hand_data_lock = None, dual_hand_state_array = None, dual_hand_action_array = None, xr_motion_data_ready_in = None):
        self.running = True

        left_q_target  = np.full(brainco_Num_Motors, 0.0, dtype=float)
        right_q_target = np.full(brainco_Num_Motors, 0.0, dtype=float)

        # initialize brainco hand's cmd msg
        self.left_hand_msg  = MotorCmds_()
        self.left_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Brainco_Left_Hand_JointIndex))]
        self.right_hand_msg = MotorCmds_()
        self.right_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(len(Brainco_Right_Hand_JointIndex))]

        for idx, id in enumerate(Brainco_Left_Hand_JointIndex):
            self.left_hand_msg.cmds[id].q = 0.0
            self.left_hand_msg.cmds[id].dq = 1.0
        for idx, id in enumerate(Brainco_Right_Hand_JointIndex):
            self.right_hand_msg.cmds[id].q = 0.0
            self.right_hand_msg.cmds[id].dq = 1.0

        try:
            while self.running:
                start_time = time.time()
                # get dual hand state
                with left_hand_array.get_lock():
                    left_hand_data  = np.array(left_hand_array[:]).reshape(25, 3).copy()
                with right_hand_array.get_lock():
                    right_hand_data = np.array(right_hand_array[:]).reshape(25, 3).copy()
                if xr_motion_data_ready_in is not None:
                    with xr_motion_data_ready_in.get_lock():
                        xr_motion_data_ready = xr_motion_data_ready_in.value
                else:
                    xr_motion_data_ready = True

                # Read left and right q_state from shared arrays
                state_data = np.concatenate((np.array(left_hand_state_array[:]), np.array(right_hand_state_array[:])))

                if xr_motion_data_ready:
                    ref_left_value = left_hand_data[self.hand_retargeting.left_indices[1,:]] - left_hand_data[self.hand_retargeting.left_indices[0,:]]
                    ref_right_value = right_hand_data[self.hand_retargeting.right_indices[1,:]] - right_hand_data[self.hand_retargeting.right_indices[0,:]]

                    left_q_target  = self.hand_retargeting.left_retargeting.retarget(ref_left_value)[self.hand_retargeting.left_dex_retargeting_to_hardware]
                    right_q_target = self.hand_retargeting.right_retargeting.retarget(ref_right_value)[self.hand_retargeting.right_dex_retargeting_to_hardware]

                    # In the official document, the angles are in the range [0, 1] ==> 0.0: fully open  1.0: fully closed
                    # The q_target now is in radians, ranges:
                    #     - idx 0:   0~1.52
                    #     - idx 1:   0~1.05
                    #     - idx 2~5: 0~1.47
                    # We normalize them using (max - value) / range
                    def normalize(val, min_val, max_val):
                        return 1.0 - np.clip((max_val - val) / (max_val - min_val), 0.0, 1.0)

                    for idx in range(brainco_Num_Motors):
                        if idx == 0:
                            left_q_target[idx]  = normalize(left_q_target[idx], 0.0, 1.52)
                            right_q_target[idx] = normalize(right_q_target[idx], 0.0, 1.52)
                        elif idx == 1:
                            left_q_target[idx]  = normalize(left_q_target[idx], 0.0, 1.05)
                            right_q_target[idx] = normalize(right_q_target[idx], 0.0, 1.05)
                        elif idx >= 2:
                            left_q_target[idx]  = normalize(left_q_target[idx], 0.0, 1.47)
                            right_q_target[idx] = normalize(right_q_target[idx], 0.0, 1.47)

                # get dual hand action
                action_data = np.concatenate((left_q_target, right_q_target))    
                if dual_hand_state_array and dual_hand_action_array:
                    with dual_hand_data_lock:
                        dual_hand_state_array[:] = state_data
                        dual_hand_action_array[:] = action_data
                # logger_mp.info(f"left_q_target:{left_q_target}")
                self.ctrl_dual_hand(left_q_target, right_q_target)
                current_time = time.time()
                time_elapsed = current_time - start_time
                sleep_time = max(0, (1 / self.fps) - time_elapsed)
                time.sleep(sleep_time)
        finally:
            logger_mp.info("Brainco_Controller_hand has been closed.")

# according to the official documentation, https://www.brainco-hz.com/docs/revolimb-hand/product/parameters.html
# the motor sequence is as shown in the table below
# ┌──────┬───────┬────────────┬────────┬────────┬────────┬────────┐
# │ Id   │   0   │     1      │   2    │   3    │   4    │   5    │
# ├──────┼───────┼────────────┼────────┼────────┼────────┼────────┤
# │Joint │ thumb │ thumb-aux  |  index │ middle │  ring  │  pinky │
# └──────┴───────┴────────────┴────────┴────────┴────────┴────────┘
class Brainco_Right_Hand_JointIndex(IntEnum):
    kRightHandThumb = 0
    kRightHandThumbAux = 1
    kRightHandIndex = 2
    kRightHandMiddle = 3
    kRightHandRing = 4
    kRightHandPinky = 5

class Brainco_Left_Hand_JointIndex(IntEnum):
    kLeftHandThumb = 0
    kLeftHandThumbAux = 1
    kLeftHandIndex = 2
    kLeftHandMiddle = 3
    kLeftHandRing = 4
    kLeftHandPinky = 5



class My_Brainco_Controller:
    def __init__(self, left_hand_in, right_hand_in, dual_hand_data_lock=None,
                 dual_hand_state_out=None, dual_hand_action_out=None,
                 filter=True, fps=100.0, Unit_Test=False, simulation_mode=False):
        """
        输入为左右各 6 维 (总计 12 维) 数组，输入范围 0~1000，
        0 = 完全打开，1000 = 完全闭合，内部自动映射为硬件弧度值。
        """
        logger_mp.info("Initialize My_Brainco_Controller (Independent Finger Control)...")
        self.fps = fps
        self.hand_sub_ready = False
        self.simulation_mode = simulation_mode
        
        #(左手6 + 右手6)
        self.total_dims = 12

        # 定义硬件弧度极限 (完全闭合时的弧度值)
        self.BRAINCO_MAX = np.array([1.52, 1.05, 1.47, 1.47, 1.47, 1.47])

        # 滤波器初始化
        if filter and not self.simulation_mode:
            from teleop.utils.weighted_moving_filter import WeightedMovingFilter
            self.smooth_filter = WeightedMovingFilter(np.array([0.5, 0.3, 0.2]), self.total_dims)
        else:
            self.smooth_filter = None

        # DDS 发布/订阅初始化
        self.LeftHandCmb_publisher = ChannelPublisher(kTopicbraincoLeftCommand, MotorCmds_)
        self.LeftHandCmb_publisher.Init()
        self.RightHandCmb_publisher = ChannelPublisher(kTopicbraincoRightCommand, MotorCmds_)
        self.RightHandCmb_publisher.Init()

        self.LeftHandState_subscriber = ChannelSubscriber(kTopicbraincoLeftState, MotorStates_)
        self.LeftHandState_subscriber.Init()
        self.RightHandState_subscriber = ChannelSubscriber(kTopicbraincoRightState, MotorStates_)
        self.RightHandState_subscriber.Init()

        self.hw_left_state  = Array('d', brainco_Num_Motors, lock=True)
        self.hw_right_state = Array('d', brainco_Num_Motors, lock=True)

        self.subscribe_state_thread = threading.Thread(target=self._subscribe_hand_state)
        self.subscribe_state_thread.daemon = True
        self.subscribe_state_thread.start()

        while not self.hand_sub_ready:
            time.sleep(0.01)
            logger_mp.warning("[My_Brainco_Controller] Waiting to subscribe dds...")
        logger_mp.info("[My_Brainco_Controller] Subscribe dds ok.")

        # 启动控制循环
        self.control_thread = threading.Thread(target=self.control_process, args=(
            left_hand_in, right_hand_in, dual_hand_data_lock, dual_hand_state_out, dual_hand_action_out
        ))
        self.control_thread.daemon = True
        self.control_thread.start()
        logger_mp.info("Initialize My_Brainco_Controller OK!")

    def _subscribe_hand_state(self):
        while True:
            left_hand_msg  = self.LeftHandState_subscriber.Read()
            right_hand_msg = self.RightHandState_subscriber.Read()
            if left_hand_msg is not None and right_hand_msg is not None:
                for idx, id in enumerate(Brainco_Left_Hand_JointIndex):
                    self.hw_left_state[idx] = left_hand_msg.states[id].q
                for idx, id in enumerate(Brainco_Right_Hand_JointIndex):
                    self.hw_right_state[idx] = right_hand_msg.states[id].q
                self.hand_sub_ready = True
            time.sleep(0.002)

    def ctrl_dual_hand(self, left_q_target, right_q_target):
        for idx, id in enumerate(Brainco_Left_Hand_JointIndex):
            self.left_hand_msg.cmds[id].q = left_q_target[idx]
        for idx, id in enumerate(Brainco_Right_Hand_JointIndex):
            self.right_hand_msg.cmds[id].q = right_q_target[idx]
            
        self.LeftHandCmb_publisher.Write(self.left_hand_msg)
        self.RightHandCmb_publisher.Write(self.right_hand_msg)

    def control_process(self, left_in, right_in, lock, state_out, action_out):
        self.running = True
        # 硬件弧度极限 (完全闭合)
        BRAINCO_MAX = self.BRAINCO_MAX

        # 初始化控制指令
        self.left_hand_msg  = MotorCmds_()
        self.left_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(6)]
        self.right_hand_msg = MotorCmds_()
        self.right_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(6)]
        for i in range(6):
            self.left_hand_msg.cmds[i].dq = 1.0
            self.right_hand_msg.cmds[i].dq = 1.0

        pseudo_state = np.zeros(self.total_dims)
        MAX_DELTA = 0.2  # 单步弧度变化限幅

        try:
            while self.running:
                start_time = time.time()

                # 获取输入数据 (原始值 0~1000)
                with left_in.get_lock(): 
                    l_val_raw = np.array(left_in[:]) 
                with right_in.get_lock(): 
                    r_val_raw = np.array(right_in[:]) 

                # 安全裁剪，确保输入在 [0, 1000] 内
                l_val_raw = np.clip(l_val_raw, 0.0, 1000.0)
                r_val_raw = np.clip(r_val_raw, 0.0, 1000.0)

                # 映射到实际弧度值 (0 -> 完全打开 = 0 rad, 1000 -> 完全闭合 = BRAINCO_MAX)
                l_val = (l_val_raw / 1000.0) * BRAINCO_MAX
                r_val = (r_val_raw / 1000.0) * BRAINCO_MAX
                target_action = np.concatenate((l_val, r_val))

                # 安全限幅与滤波 (均在弧度空间进行)
                if not self.simulation_mode:
                    actual_action = np.clip(target_action, pseudo_state - MAX_DELTA, pseudo_state + MAX_DELTA)
                else:
                    actual_action = target_action

                if self.smooth_filter:
                    self.smooth_filter.add_data(actual_action)
                    actual_action = self.smooth_filter.filtered_data

                pseudo_state = actual_action  # 更新状态缓存 (弧度)

                # 数据传回上层锁 (供 control_node 抓取，仍为弧度值) 
                if state_out is not None and action_out is not None:
                    with lock:
                        state_out[:] = pseudo_state
                        action_out[:] = actual_action

                # 拆分并下发到底层硬件 (弧度值) 
                left_q = np.clip(actual_action[:6], 0.0, BRAINCO_MAX)
                right_q = np.clip(actual_action[6:], 0.0, BRAINCO_MAX)

                self.ctrl_dual_hand(left_q, right_q)
                
                # 延时保持固定频率
                time.sleep(max(0, (1 / self.fps) - (time.time() - start_time)))
        finally:
            logger_mp.info("My_Brainco_Controller closed.")

    def benchmark_control_frequency(self, duration=3.0, target_freqs=(100, 200, 300, 400, 500)):
        """
        测试能对灵巧手下发控制指令的最高频率 (DDS 发布频率)。

        包含两部分:
          1) 全速测试 : 在 duration 秒内以最快速度连续下发指令 (无 sleep),
                        统计实际可达到的最高平均/峰值频率, 以及单次下发耗时。
          2) 频率维持 : 依次尝试维持 target_freqs 中的目标频率, 报告实际达到的频率
                        与超时(无法按时下发)比例, 据此判断可稳定维持的最高控制频率。

        注意:
          - 该测试会先停止内部控制循环, 以独占 DDS 发布通道、避免争用,
            因此应在其它运动测试之后调用。
          - 测试期间持续下发一个固定的安全目标 (完全张开), 不产生额外运动变化。
        """
        # 1. 停止内部控制循环, 独占 DDS 发布通道
        self.running = False
        if hasattr(self, "control_thread"):
            self.control_thread.join(timeout=2.0)
        time.sleep(0.2)

        # 2. 确保下发指令对象已初始化 (正常情况下内部控制线程已创建)
        if not hasattr(self, "left_hand_msg"):
            self.left_hand_msg = MotorCmds_()
            self.left_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(brainco_Num_Motors)]
            self.right_hand_msg = MotorCmds_()
            self.right_hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(brainco_Num_Motors)]
            for i in range(brainco_Num_Motors):
                self.left_hand_msg.cmds[i].dq = 1.0
                self.right_hand_msg.cmds[i].dq = 1.0

        # 固定安全目标 (完全张开), 仅用于测频率
        safe_q = np.zeros(brainco_Num_Motors)

        print("\n==================================================")
        print("      灵巧手控制频率基准测试 (Frequency Benchmark)")
        print("==================================================")

        # ---------- 全速测试 ----------
        print(f"\n>>> [全速测试] 持续 {duration:.1f}s 以最快速度连续下发指令 ...")
        count = 0
        min_period = float("inf")
        max_period = 0.0
        t0 = time.perf_counter()
        t_end = t0 + duration
        last = t0
        while True:
            self.ctrl_dual_hand(safe_q, safe_q)
            now = time.perf_counter()
            period = now - last
            last = now
            count += 1
            if period < min_period:
                min_period = period
            if period > max_period:
                max_period = period
            if now >= t_end:
                break
        elapsed = now - t0

        avg_freq = count / elapsed if elapsed > 0 else 0.0
        avg_period_ms = (elapsed / count * 1000.0) if count > 0 else 0.0
        print(f"[-] 下发指令总数 : {count}")
        print(f"[-] 实际耗时     : {elapsed:.3f} s")
        print(f"[-] 平均控制频率 : {avg_freq:.1f} Hz")
        print(f"[-] 单次下发耗时 : avg={avg_period_ms:.4f} ms | "
              f"min={min_period * 1000:.4f} ms | max={max_period * 1000:.4f} ms")
        if min_period > 0:
            print(f"[-] 峰值瞬时频率 : {1.0 / min_period:.1f} Hz")

        # ---------- 频率维持测试 ----------
        print(f"\n>>> [频率维持测试] 依次尝试维持目标频率 (每个 {duration:.1f}s) ...")
        print(f"    {'目标(Hz)':>9} | {'实际(Hz)':>9} | {'超时占比':>8} | 能否稳定维持")
        print("    " + "-" * 54)
        sustainable = 0
        for target in target_freqs:
            period = 1.0 / target
            count = 0
            overruns = 0
            t0 = time.perf_counter()
            t_end = t0 + duration
            next_t = t0
            while time.perf_counter() < t_end:
                self.ctrl_dual_hand(safe_q, safe_q)
                count += 1
                next_t += period
                remaining = next_t - time.perf_counter()
                if remaining > 0:
                    # 精确等待: 先 sleep 大部分时间, 再忙等剩余部分 (规避 OS sleep 粒度)
                    if remaining > 0.001:
                        time.sleep(remaining - 0.001)
                    while time.perf_counter() < next_t:
                        pass
                else:
                    overruns += 1  # 未能按时下发, 说明该频率无法维持
            elapsed = time.perf_counter() - t0
            achieved = count / elapsed if elapsed > 0 else 0.0
            overrun_ratio = (overruns / count) if count > 0 else 1.0
            ok = (achieved >= target * 0.95) and (overrun_ratio < 0.05)
            if ok:
                sustainable = target
            print(f"    {target:>9.0f} | {achieved:>9.1f} | {overrun_ratio * 100:>7.1f}% | "
                  f"{'是' if ok else '否'}")

        print("    " + "-" * 54)
        print(f"[-] 全速可达到的平均控制频率约为 : {avg_freq:.1f} Hz")
        if sustainable > 0:
            print(f"[-] 可稳定维持的最高控制频率约为 : {sustainable} Hz")
        else:
            print(f"[-] 警告: 未能稳定维持最低目标频率, 请检查 DDS / 硬件连接状态")
        print("==================================================\n")

        return avg_freq


if __name__ == "__main__":
    import math
    from multiprocessing import Array, Lock
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    import time
    ChannelFactoryInitialize(0) 
    
    # import logging
    # logging.basicConfig(level=logging.INFO)
    # logger_mp = logging.getLogger(__name__)

    print("==================================================")
    print("      Brainco 灵巧手独立控制 Demo 测试启动      ")
    print("==================================================\n")

    left_hand_in = Array('d', 6, lock=True)
    right_hand_in = Array('d', 6, lock=True)
    dual_hand_data_lock = Lock()
    dual_hand_state_out = Array('d', 12, lock=False)
    dual_hand_action_out = Array('d', 12, lock=False)

    controller = My_Brainco_Controller(
        left_hand_in=left_hand_in,
        right_hand_in=right_hand_in,
        dual_hand_data_lock=dual_hand_data_lock,
        dual_hand_state_out=dual_hand_state_out,
        dual_hand_action_out=dual_hand_action_out,
        filter=False,           # 测试时关闭滤波，观察最直接的数据响应
        simulation_mode=True    # 开启仿真模式跳过硬件强校验
    )

    time.sleep(1.0) 

    try:
        # ---------------------------------------------------------
        # 测试动作 1：双手完全张开
        # ---------------------------------------------------------
        print("\n>>> [测试 1] 双手完全张开 (目标值全为 0.0)")
        with left_hand_in.get_lock():
            left_hand_in[:] = [0.0] * 6
        with right_hand_in.get_lock():
            right_hand_in[:] = [0.0] * 6
            
        time.sleep(1.5) # 等待控制器处理并下发
        
        with dual_hand_data_lock:
            # 打印控制器实际向底层输出的 action，验证是否正确抓取和截断
            action_list = [round(x, 3) for x in dual_hand_action_out[:]]
            print(f"[-] 控制器实际输出 Action: \n    {action_list}")

        # ---------------------------------------------------------
        # 测试动作 2：双手完全闭合 (测试边界和限幅)
        # ---------------------------------------------------------
        # 硬件极限参考: [1.52, 1.05, 1.47, 1.47, 1.47, 1.47]
        print("\n>>> [测试 2] 双手完全闭合 (故意输入超限值 2.0，测试限幅功能)")
        over_limit_pose = [300.0] * 6 
        with left_hand_in.get_lock():
            left_hand_in[:] = over_limit_pose
        with right_hand_in.get_lock():
            right_hand_in[:] = over_limit_pose
            
        time.sleep(2.5)
        
        with dual_hand_data_lock:
            # 你会看到超过极限的 2.0 被安全截断成了 1.52 / 1.05 / 1.47
            action_list = [round(x, 3) for x in dual_hand_action_out[:]]
            print(f"[-] 控制器实际输出 Action (应被限幅): \n    {action_list}")

        # ---------------------------------------------------------
        # 测试动作 3：双手完全张开
        # ---------------------------------------------------------
        print("\n>>> [测试 3] 双手完全张开 (目标值全为 0.0)")
        with left_hand_in.get_lock():
            left_hand_in[:] = [800.0] * 6
        with right_hand_in.get_lock():
            right_hand_in[:] = [800.0] * 6
            
        time.sleep(1.5) # 等待控制器处理并下发
        
        with dual_hand_data_lock:
            # 打印控制器实际向底层输出的 action，验证是否正确抓取和截断
            action_list = [round(x, 3) for x in dual_hand_action_out[:]]
            print(f"[-] 控制器实际输出 Action: \n    {action_list}")

        # ---------------------------------------------------------
        # 测试动作 4：控制频率基准测试 (测量可达到的最高控制频率)
        # ---------------------------------------------------------
        # 说明: 该测试会停止内部控制循环并独占 DDS 发布通道,
        #       因此放在所有运动测试之后执行。
        print("\n>>> [测试 4] 控制频率基准测试 (测量最高控制频率)")
        controller.benchmark_control_frequency(duration=3.0)


    except KeyboardInterrupt:
        print("\n[!] Demo 被用户手动中断 (Ctrl+C)")
    finally:
        print("\n==================================================")
        print("                 Demo 测试结束                 ")
        print("==================================================")
        # 安全退出子线程
        controller.running = False




