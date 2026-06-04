from typing import List
from pathlib import Path
from multiprocessing import Array, Lock, Value
import time
from argparse import ArgumentParser
import json
import threading
from queue import Queue
from copy import deepcopy
import math
from datetime import datetime, timedelta
import yaml

import zenoh
from loguru import logger
import numpy as np
from loop_rate_limiters import RateLimiter
from unitree_sdk2py.core.channel import ChannelFactoryInitialize


from vla_infer.pipeline.simple_pipeline import VLASimplePipeline
from g1_control.realsense_sub import RealsenseSub
from g1_control.arm import G1_29_ArmController
from g1_control.camera.unitree_camera_sub import UnitreeCameraSub
from g1_control.robot_hand_unitree import Dex1_1_Gripper_Controller
from g1_control.utils import (
    ControlRecorder,
    check_gap_is_too_large,
    cubic_spline_trajectory,
)

from .utils import register_topic

project_dir = Path(__file__).parents[4].resolve()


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

    @classmethod
    def from_dict(cls, data):
        return cls(
            timestamp=(
                datetime.fromisoformat(data["timestamp"]) if data["timestamp"] else None
            ),
            value=np.array(data["value"]),
            type=data["type"],
        )


class VLAAsyncNode:
    def __init__(self, vla_infer_pipeline, start_vla_topic, stop_vla_topic):
        # Init zenoh
        config = zenoh.Config()
        self.session = zenoh.open(config)

        self.config = yaml.load(
            open(project_dir / "config/g1d.yaml", "r"), Loader=yaml.FullLoader
        )
        self.vla_infer_pipeline = vla_infer_pipeline

        #
        self.unitree_camera_sub = UnitreeCameraSub()

        #
        self.task_desc = None
        self.step = 0
        self.execute_action_queue = Queue()
        self.predict_action_queue = Queue()
        self.need_predict_event = threading.Event()

        # self.latest_execute_action_timestamp = None
        # self.latest_execute_action = None

        self.latest_execute_action = None

        #
        self.record_predict = ControlRecorder(
            out_dir=project_dir / "out/recorded_data", prefix="predict"
        )
        self.record_predict.open()
        self.record_control = ControlRecorder(
            out_dir=project_dir / "out/recorded_data", prefix="control"
        )
        self.record_control.open()

        # Get need_new_predict_threshold
        self.need_predict_g_threshold = None
        if self.config["need_predict_g_threshold"] is not None:
            self.need_predict_g_threshold = self.config["need_predict_g_threshold"]
        else:
            # Get VLA infer delay time
            self.infer_delay_time = None
            if self.config["infer_delay_time"] is not None:
                self.infer_delay_time = self.config["infer_delay_time"]
            else:
                logger.info("Calculating VLA infer delay time...")
                self.infer_delay_time = self.callculate_vla_infer_delay()
                logger.info(
                    f"Calculated VLA infer delay time: {self.infer_delay_time:.3f} seconds"
                )
            self.need_predict_g_threshold = self._calculate_need_predict_g_threshold()

        self.control_state_queue = Queue(maxsize=2)
        self.pending_actions = []
        self._lock_pending_actions = Lock()

        # ------
        # In
        self.sub_start = register_topic(
            self.session, start_vla_topic, self.message_callback_start
        )
        self.sub_stop = register_topic(
            self.session, stop_vla_topic, self.message_callback_stop
        )
        self.sub_control_state = register_topic(
            self.session, "control/state", self.message_callback_control_state
        )
        self.sub_control_pending_actions = register_topic(
            self.session,
            "control/pending_actions",
            self.message_callback_control_pending_actions,
        )

        # Out
        self.pub_control = self.session.declare_publisher("control/control")

        self.stop_event = threading.Event()
        self.stop_event.clear()

    def set_task_desc(self, task_desc):
        self.task_desc = task_desc

    def reset(self):
        self.step = 0
        self.execute_action_queue = Queue()
        self.predict_action_queue = Queue()
        self.need_predict_event.clear()
        self.latest_execute_action = None
        self.stop_event.clear()
        with self._lock_pending_actions:
            self.pending_actions = []

    def start(self):
        # ------
        # Start thread
        # ------
        self.reset()
        self.stop_event.clear()
        # Control
        self.control_thread = threading.Thread(target=self.control_loop, daemon=True)
        self.control_thread.start()
        # Predict
        self.predict_thread = threading.Thread(target=self.predict_loop, daemon=True)
        self.predict_thread.start()

    def stop(self):
        logger.error("Stopping VLAAsyncNode...")
        self.stop_event.set()
        logger.error("Stop Event set, waiting for threads to finish...")
        self.control_thread.join()
        self.predict_thread.join()
        logger.error("VLAAsyncNode stopped.")
        self.reset()

    # ------
    # Message: vla/grasp_cup/start
    # ------
    def message_callback_start(self, sample):
        message = json.loads(sample.payload.to_bytes())
        logger.info(f"Received start message: {message}")

        if message["command"] == "start":
            self.start()
            self.task_desc = message["prompt"]

    # ------
    # Message: vla/grasp_cup/stop
    # ------
    def message_callback_stop(self, sample):
        message = json.loads(sample.payload.to_bytes())
        logger.warning(f"Received stop message: {message}")

        if message["command"] == "stop":
            self.stop()
            self.task_desc = None

    # ------
    # Message: control/state
    # ------
    def message_callback_control_state(self, sample):
        message = json.loads(sample.payload.to_bytes())
        if self.control_state_queue.full():
            self.control_state_queue.get()
        self.control_state_queue.put(message)

    # ------
    # Message: control/pending_actions
    # ------
    def message_callback_control_pending_actions(self, sample):
        message = json.loads(sample.payload.to_bytes())
        logger.info(
            f"Received pending_actions message: len={len(message['pending_actions'])}"
        )
        with self._lock_pending_actions:
            self.pending_actions = [
                Action.from_dict(x) for x in message["pending_actions"]
            ]
            self.latest_execute_action = Action.from_dict(message["latest_action"])

    # --------

    def _calculate_need_predict_g_threshold(self):
        valid_action_chunk_size = (
            self.config["valid_action_end_idx"]
            - self.config["valid_action_start_idx"]
            + 1
        )
        each_action_control_time = 1 / self.config["control_freq"]
        min_num_action = math.floor(self.infer_delay_time / each_action_control_time)
        # need_predict_g_threshold = min_num_action / valid_action_chunk_size
        need_predict_g_threshold = min_num_action
        logger.info(
            f"Calculated need_predict_g_threshold: {need_predict_g_threshold:.3f})"
        )
        return need_predict_g_threshold

    def get_obs(self):
        # _, obs_img = self.realsense_sub.get_latest()
        imgs = self.unitree_camera_sub.get_latest()
        # cur_arm_q = self.arm_controller.get_current_dual_arm_q().tolist()
        # cur_eef_state = np.array(self.dual_eef_state_array[:]).tolist()
        # joints_state = cur_arm_q + cur_eef_state
        joints_state = self.control_state_queue.queue[-1]["joint_state"]
        obs = {
            "obs_img": imgs,
            "joints_state": joints_state,
        }
        return obs

    def get_action_chunk(self) -> List[Action]:
        obs = self.get_obs()
        logger.info(
            f"Running VLA inference for step {self.step} with task_desc='{self.task_desc}, obs_img nums={len(obs['obs_img'])}, joints_state_len={len(obs['joints_state'])}'"
        )

        # # Get pending_actions
        # with self.execute_action_queue.mutex:
        #     # if self.step == 0:
        #     #     init_pose = self.config["arm_init_pose"] + [5, 5]
        #     #     pending_actions = [init_pose] * 10
        #     #     logger.error(f"123: {pending_actions}")
        #     # else:
        #     tmp = list(self.execute_action_queue.queue)
        #     pending_actions = [x.value.tolist() for x in tmp]
        with self._lock_pending_actions:
            pending_actions = [x.value.tolist() for x in self.pending_actions]
        logger.error(f"pending_actions len: {len(pending_actions)}")
        action_chunk = self.vla_infer_pipeline.get_action(
            step=self.step,
            task_desc=self.task_desc,
            obs_img=obs["obs_img"],
            joints_state=obs["joints_state"],
            robot_type=self.config["robot_type"],
            pending_actions=pending_actions,
        )
        logger.error(
            f"Got action_chunk of length {len(action_chunk)} from VLA inference"
        )

        actions = []
        for idx in range(
            self.config["valid_action_start_idx"],
            self.config["valid_action_end_idx"],
        ):
            action = Action(timestamp=None, value=action_chunk[idx], type="predict")
            actions.append(action)
        logger.info(
            f"Get valid action chunk of length {len(actions)} from full action chunk"
        )
        return actions

    def callculate_vla_infer_delay(self):
        # Warmup
        self.task_desc = "warmup"
        for _ in range(5):
            self.get_action_chunk()
        # Calculate delay
        total_infer_time = 0
        for _ in range(20):
            start_time = time.time()
            self.get_action_chunk()
            infer_time = time.time() - start_time
            total_infer_time += infer_time
        infer_delay_time = total_infer_time / 20
        logger.info(f"VLA infer time: {infer_delay_time:.3f} seconds")
        self.task_desc = None
        return infer_delay_time

    def interpolate(
        self,
        latest_execute_action: Action,
        action: Action,
    ) -> List[Action]:
        logger.warning(
            f"Interpolating between latest_execute_action and new action, last_timestamp: {latest_execute_action}, new_timestamp: {action}"
        )
        is_gap_too_large, max_diff = check_gap_is_too_large(
            # latest_execute_action, action, threshold=0.05
            latest_execute_action.value,
            action.value,
            threshold=1,
        )
        if is_gap_too_large:
            num_points = math.ceil(max_diff / 0.01 + 2)
            t, q = cubic_spline_trajectory(
                latest_execute_action.value,
                action.value,
                start_timestamp=latest_execute_action.timestamp,
                end_timestamp=action.timestamp
                + timedelta(seconds=num_points * (1 / self.config["control_freq"])),
                num_points=num_points,
            )
            t = t[1:-1]
            q = q[1:-1]
            logger.warning(
                f"is_gap_too_large, max_diff={max_diff}, num_points={num_points}"
            )
            out_actions = []
            for cur_q in q:
                action = Action(
                    timestamp=None,
                    value=cur_q,
                    type="interpolated",
                )
                out_actions.append(action)
            return out_actions
        else:
            return None

    def _fuse_action(self, action_chunk: List[Action], start_timestamp):
        execute_actions = []
        if self.step == 0:
            logger.info("Step 0, initializing execute_action_queue with action_chunk")
            self.latest_execute_action = Action()
            self.latest_execute_action.timestamp = start_timestamp - timedelta(
                seconds=1
            )
            self.latest_execute_action.value = np.zeros(14 + 2)
            self.latest_execute_action.value[:14] = self.config["arm_init_pose"]
            self.latest_execute_action.value[14:] = action_chunk[0].value[14:]

            logger.error(f"action_chunk: {action_chunk}")

            action_chunk[0].timestamp = start_timestamp
            interpolated_actions = self.interpolate(
                self.latest_execute_action,
                action_chunk[0],
            )
            if interpolated_actions is not None:
                logger.info(f"Interpolated {len(interpolated_actions)} actions.")
                action_chunk = interpolated_actions + action_chunk
            action_chunk = self._add_action_chunk_with_timestamp(
                action_chunk, self.latest_execute_action.timestamp
            )
            for action in action_chunk:
                # self.execute_action_queue.put(action)
                execute_actions.append(action)

                # Record
                record_data = {
                    "action_timestamp": action.timestamp.isoformat(),
                    "action_value": action.value.tolist(),
                    "action_type": action.type,
                }
                self.record_predict.record(record_data)
            return execute_actions
        else:
            logger.info(
                f"Step {self.step}, fusing new action_chunk with existing execute_action_queue"
            )
            action_chunk = self._add_action_chunk_with_timestamp(
                action_chunk, start_timestamp
            )
            with self._lock_pending_actions:
                if len(self.pending_actions) == 0:
                    for action in action_chunk:
                        execute_actions.append(action)
                        # Record
                        record_data = {
                            "action_timestamp": action.timestamp.isoformat(),
                            "action_value": action.value.tolist(),
                            "action_type": action.type,
                        }
                        self.record_predict.record(record_data)
                    return execute_actions
                else:
                    valid_idx = None
                    latest_execute_action = None
                    for idx, action in enumerate(action_chunk):
                        if action.timestamp <= self.latest_execute_action.timestamp:
                            # Record
                            record_data = {
                                "action_timestamp": action.timestamp.isoformat(),
                                "action_value": action.value.tolist(),
                                "action_type": "tmp",
                            }
                            self.record_predict.record(record_data)
                            continue
                        elif action.timestamp > self.latest_execute_action.timestamp:
                            valid_idx = idx
                            latest_execute_action = deepcopy(self.latest_execute_action)
                            break
                    interpolated_actions = self.interpolate(
                        latest_execute_action,
                        action_chunk[valid_idx],
                    )
                    interpolated_actions = None
                    if interpolated_actions is not None:
                        new_action_chunk = (
                            interpolated_actions + action_chunk[valid_idx:]
                        )
                    else:
                        new_action_chunk = action_chunk[valid_idx:]
                    new_action_chunk = self._add_action_chunk_with_timestamp(
                        new_action_chunk, latest_execute_action.timestamp
                    )
                    for action in new_action_chunk:
                        execute_actions.append(action)
                        # Record
                        record_data = {
                            "action_timestamp": action.timestamp.isoformat(),
                            "action_value": action.value.tolist(),
                            "action_type": action.type,
                        }
                        self.record_predict.record(record_data)
                    return execute_actions

    def _clear_execute_action_queue(self):
        while not self.execute_action_queue.empty():
            self.execute_action_queue.get()

    def _add_action_chunk_with_timestamp(
        self, action_chunk: List[Action], start_timestamp
    ):
        for idx, action in enumerate(action_chunk):
            action_timestamp = start_timestamp + timedelta(
                seconds=idx * (1 / self.config["control_freq"])
            )
            action_chunk[idx].timestamp = action_timestamp
        return action_chunk

    def predict_loop(self):
        logger.info("Start predict loop...")
        while not self.stop_event.is_set():
            if self.task_desc is None:
                time.sleep(0.1)
                continue

            self.need_predict_event.wait()
            if self.stop_event.is_set():
                break
            logger.info(
                f"New predict needed, step={self.step}, running VLA inference..."
            )
            start_timestamp = (
                deepcopy(self.latest_execute_action.timestamp)
                if self.latest_execute_action is not None
                else datetime.now()
            )

            # ------
            # Call server for predict
            # ------
            action_chunk = self.get_action_chunk()

            # action_chunk = action_chunk[
            #     self.config["valid_action_start_idx"] : self.config[
            #         "valid_action_end_idx"
            #     ]
            #     + 1
            # ]
            # action_chunk = self._add_action_chunk_with_timestamp(
            #     action_chunk, start_timestamp
            # )

            # for idx, (action_timestamp, action) in enumerate(action_chunk):
            #     record_data = {
            #         "action_timestamp": action_timestamp.isoformat(),
            #         "action": action,
            #     }
            #     self.record_predict.record(record_data)

            execute_actions = self._fuse_action(action_chunk, start_timestamp)

            # Control
            message = {
                "actions": [action.to_dict() for action in execute_actions],
            }
            self.pub_control.put(json.dumps(message))
            self.need_predict_event.clear()
            self.step += 1
        logger.error("Exiting predict loop...")

    def control_loop(self):
        logger.info("Start control loop...")
        rate = RateLimiter(frequency=50)
        while not self.stop_event.is_set():
            if self.task_desc is None:
                time.sleep(0.1)
                continue

            # if self.execute_action_queue.empty():
            if len(self.pending_actions) == 0:
                self.need_predict_event.set()
                time.sleep(0.1)
                continue
            logger.info(f"self.pending_actions={len(self.pending_actions)}")

            # if self.step >= 0:
            #     action = self.execute_action_queue.get()

            #     record_data = {
            #         "action_timestamp": action.timestamp.isoformat(),
            #         "action": action.value.tolist(),
            #     }
            #     self.record_control.record(record_data)

            #     self.latest_execute_action_timestamp = action.timestamp
            #     self.latest_execute_action = action

            # 判断是否需要启动新的预测
            # cur_g = self.execute_action_queue.qsize() / self.valid_action_chunk_size
            with self._lock_pending_actions:
                cur_g = len(self.pending_actions)
            if cur_g < self.need_predict_g_threshold:
                logger.info(
                    f"Current g: {cur_g:.3f} is below threshold {self.need_predict_g_threshold:.3f}, setting need_predict_event"
                )
                self.need_predict_event.set()

            rate.sleep()
        logger.error("Exiting control loop...")
        self.need_predict_event.set()
