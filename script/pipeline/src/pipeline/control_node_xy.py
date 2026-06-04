from multiprocessing import Array, Lock, Value
import json
from queue import Queue
from threading import Thread, Event
import time
from datetime import datetime, timedelta

import numpy as np
import zenoh
from loguru import logger

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from loop_rate_limiters import RateLimiter

from g1_control.arm import G1_29_ArmController
from robot_hand_brainco import Brainco_Controller_ctrl, brainco_Num_Motors
from g1_control.robot_hand_unitree import Dex1_1_Gripper_Controller

from .utils import register_topic

from brainco_hand import Brainco_Hand

config = {
    "control_frequency": 30,
    # pickup cup
    "init_pose": 
    [
         0.2737165 ,  0.08652774 , 0.09840845, #arm
        -0.18675974, -0.07977933 ,-0.29931545,
        -0.10980459,  0.19422013 ,-0.06546361,
        -0.02694433, -0.04040231 ,-0.11040998,
        -0.42810324, -0.05356358 ,

        0.2737165 ,  0.08652774 , 0.09840845, #left hand
        -0.18675974, -0.07977933 ,-0.29931545,
        0.2737165 ,  0.08652774 , 0.09840845, #right hand
        -0.18675974, -0.07977933 ,-0.29931545,
    ],
    "arm_joint_start_idx": 0,
    "arm_joint_end_idx": 14,
    "eef_start_idx": 14,
    "eef_end_idx": 26,
}


class Action:
    def __init__(
        self,
        timestamp: datetime = None,
        value: np.ndarray = None,
        type: str = None,
    ):
        self.timestamp = timestamp
        self.value = value if isinstance(value, np.ndarray) else np.array(value)
        self.type = type  # "predict", "interpolated"

    def to_dict(self):
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "value": self.value.tolist(),
            "type": self.type,
        }

    #它的作用是反序列化，将网络传过来的字典数据（JSON）
    #快速转换成系统能够理解和使用的 Action 类的实例
    @classmethod
    def from_dict(cls, data):
        return cls(
            timestamp=(
                datetime.fromisoformat(data["timestamp"]) if data["timestamp"] else None
            ),
            value=np.array(data["value"]),
            type=data["type"],
        )


class ControlNode:
    def __init__(self):
        global config
        self.config = config

        # Init dds channel
        ChannelFactoryInitialize(0, networkInterface="eth0")

        # ------
        # Arm
        # ------
        self.arm_controller = G1_29_ArmController(motion_mode=False)
        self.arm_controller = Brainco_Hand(motion_mode=False)

        # ------
        # EEF
        # ------
        self.left_eef_pos_array = Value("d", 5.0, lock=True)  # [input]
        """
        创建一个多进程安全的共享内存变量，
        通常用于在不同进程之间传递右机械臂末端执行器（EEF）的目标位置指令
        """
        self.right_eef_pos_array = Value("d", 5.0, lock=True)  # [input]

        self.dual_eef_data_lock = Lock()
        
        self.dual_eef_state_array = Array(
            "d", 2, lock=False
        )  # [output] current left, right hand state(2) data.

        self.dual_eef_action_array = Array(
            "d", 2, lock=False
        )  # [output] current left, right hand action(2) data.
        """
        创建了一个长度为2的浮点数共享数组，
        用于在不同进程之间快速传递或读取左右机械手当前的动作执行数据
        """
        self.eef_controller = Dex1_1_Gripper_Controller(
            self.left_eef_pos_array,
            self.right_eef_pos_array,
            self.dual_eef_data_lock,
            self.dual_eef_state_array,
            self.dual_eef_action_array,
            simulation_mode=False,
        )


        # ------
        # Brainco_Hand
        # ------
        # left_hand_in = Array('d', 6, lock=True)
        # right_hand_in = Array('d', 6, lock=True)
        # dual_hand_data_lock = Lock()
        # dual_hand_state_out = Array('d', 12, lock=False)
        # dual_hand_action_out = Array('d', 12, lock=False)

        # controller = My_Brainco_Controller(
        #     left_hand_in=left_hand_in,
        #     right_hand_in=right_hand_in,
        #     dual_hand_data_lock=dual_hand_data_lock,
        #     dual_hand_state_out=dual_hand_state_out,
        #     dual_hand_action_out=dual_hand_action_out,
        #     filter=False,           
        #     simulation_mode=True    
        # )
        

        self.action_queue = Queue()
        self._reset_event = Event()
        self.reset_pose()

        # Init zenoh
        config = zenoh.Config()
        self.session = zenoh.open(config)
        self.sub_control = register_topic(
            self.session, "control/control", self.message_callback_control
        )
        self.sub_reset = register_topic(
            self.session, "control/reset", self.message_callback_reset
        )
        self.sub_keep = register_topic(
            self.session, "control/keep", self.message_callback_keep
        )
        #
        self.pub_state = self.session.declare_publisher("control/state")
        # [zenoh] publish control/pending_actions
        self.pub_pending_actions = self.session.declare_publisher(
            "control/pending_actions"
        )
        self.pub_latest_action = self.session.declare_publisher("control/latest_action")

        # Start report state
        report_state_thread = Thread(target=self.report_state, daemon=True)
        report_state_thread.start()

    #用于平滑且安全地将左右机械夹爪（EEF）复位（移动）到指定的目标位置。
    def _reset_g1d_gripper(self, target_pos):
        target_pose = np.array(target_pos)
        cur_eef_state = self.dual_eef_state_array[:]
        diff = np.abs(target_pose - cur_eef_state)
        if np.any(diff > 0.5):
            logger.info(
                f"Run gripper interpolation from {cur_eef_state} to {target_pose}"
            )
            max_delta = 0.2
            num_points = np.ceil(diff.max() / max_delta).astype(int)
            actions = np.linspace(cur_eef_state, target_pose, num_points)
        else:
            actions = [target_pose]
        rate = RateLimiter(frequency=30)
        for action in actions:
            with self.left_eef_pos_array.get_lock():
                self.left_eef_pos_array.value = action[0]
            with self.right_eef_pos_array.get_lock():
                self.right_eef_pos_array.value = action[1]
            rate.sleep()

    # 将机器人的双臂和双夹爪安全地复位到指定的初始姿态
    def reset_pose(self, init_pose=None):
        logger.info("reset robot arms")
        # Clear
        self._reset_event.set() #触发复位事件标志
                                #这会告诉控制循环（run 方法）
                                # 暂时停止处理新的动作请求，避免动作冲突。
        
        #将当前动作队列 (action_queue) 中尚未执行的动作全部清空，
        # 确保机械臂不会执行旧指令。
        while not self.action_queue.empty():
            self.action_queue.get()

        if init_pose is not None:
            self.arm_controller.reset_dual_arm(
                init_pose[
                    self.config["arm_joint_start_idx"] : self.config[
                        "arm_joint_end_idx"
                    ]
                ]
            )
            self._reset_g1d_gripper(
                init_pose[self.config["eef_start_idx"] : self.config["eef_end_idx"]]
            )
        else:
            self.arm_controller.reset_dual_arm(
                self.config["init_pose"][
                    self.config["arm_joint_start_idx"] : self.config[
                        "arm_joint_end_idx"
                    ]
                ]
            )
            self._reset_g1d_gripper(
                self.config["init_pose"][
                    self.config["eef_start_idx"] : self.config["eef_end_idx"]
                ]
            )

        # with self.left_eef_pos_array.get_lock():
        #     self.left_eef_pos_array.value = 5
        # with self.right_eef_pos_array.get_lock():
        #     self.right_eef_pos_array.value = 5
        time.sleep(1)
        self._reset_event.clear()  #清除复位事件标志

    # Message: control/control
    #接收新的外部控制指令，并用新指令覆盖掉（清空）还没来得及执行的旧指令
    def message_callback_control(self, sample):
        message = json.loads(sample.payload.to_bytes())
        # Clear
        while not self.action_queue.empty():
            self.action_queue.get()
        # Add new actions
        actions = [Action.from_dict(x) for x in message["actions"]]
        for action in actions:
            self.action_queue.put(action)

    # Message: control/reset
    def message_callback_reset(self, sample):

        #将从网络接收到的数据包（Zenoh payload）反序列化为 Python 字典
        message = json.loads(sample.payload.to_bytes())

        #直接将 action_queue 重新实例化为一个新的、空的队列。
        # 这种做法极其彻底地丢弃了之前所有的待执行动作
        self.action_queue = Queue()
        self.reset_pose(message.get("init_pose", None))

    # Message: control/keep
    def message_callback_keep(self, sample):
        message = json.loads(sample.payload.to_bytes())
        actions = message["actions"]

        #判断动作数据的格式。如果列表的第一个元素仍然是一个列表（即这是一个二维数组），
        #说明传入的是一系列连续的动作序列
        if isinstance(actions[0], list):
            for action in actions:
                self.action_queue.put(action)
        else:
            self.action_queue.put(actions)





#***************************************************************************
    def _control(self, action_value):
        arm_action = action_value[:14]
        eef_action = action_value[14:16]
        # hand_action = action_value[14:26]

        tau = self.arm_controller.calculate_tau(np.array(arm_action))
        self.arm_controller.ctrl_dual_arm(arm_action, tau)

        with self.left_eef_pos_array.get_lock():
            self.left_eef_pos_array.value = eef_action[0]
        with self.right_eef_pos_array.get_lock():
            self.right_eef_pos_array.value = eef_action[1]
        
        # with self.left_hand_pos_array.get_lock():
        #     self.left_eef_pos_array.value = hand_action[:6]
        # with self.right_hand_pos_array.get_lock():
        #     self.right_eef_pos_array.value = hand_action[6:12]
#***************************************************************************





    def run(self):
        rate = RateLimiter(frequency=self.config["control_frequency"])
        while True:
            if self._reset_event.is_set():
                rate.sleep()
                continue
            if self.action_queue.empty():
                rate.sleep()
                continue
            action = self.action_queue.get()
            start_time = time.time()
            self._control(action.value)
            end_time = time.time()
            logger.debug(f"control time: {end_time - start_time}")
            # rate.sleep()

            # ------
            # Message: control/pending_actions
            # ------
            #构建一个包含“队列中剩余待执行的动作 (pending_actions)”
            #和“刚刚执行的最新动作 (latest_action)”的字典消息
            message = {
                "pending_actions": [x.to_dict() for x in list(self.action_queue.queue)],
                "latest_action": action.to_dict(),
            }
            self.pub_pending_actions.put(json.dumps(message))
            rate.sleep()

    # ------
    # Message: control/state
    # ------
    def report_state(self):
        rate = RateLimiter(frequency=100, warn=False)
        while True:
            cur_arm_q = self.arm_controller.get_current_dual_arm_q().tolist()
            cur_eef_state = np.array(self.dual_eef_state_array[:]).tolist()
            # cur_eef_state = np.array(self.dual_hand_state_out[:]).tolist()
            joints_state = cur_arm_q + cur_eef_state
            message = {
                "joint_state": joints_state,
            }
            self.pub_state.put(json.dumps(message))
            rate.sleep()
