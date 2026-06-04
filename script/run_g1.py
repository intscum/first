from pathlib import Path
from multiprocessing import Array, Lock
import time
from argparse import ArgumentParser
import base64
import json
import yaml

from loguru import logger
import numpy as np
import cv2
from scipy.interpolate import CubicSpline
from loop_rate_limiters import RateLimiter
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from vla_infer.rpc.client import VLAInferClient
from vla_infer.pipeline import VLASimplePipeline
from g1_control.realsense_sub import RealsenseSub
from g1_control.arm import G1_29_ArmController
from g1_control.robot_hand_inspire import Inspire_Controller_FTP

project_dir = Path(__file__).parents[1].resolve()

left_hand_pos_array = Array("d", [1] * 6, lock=True)  # [input]
right_hand_pos_array = Array("d", [1] * 6, lock=True)  # [input]
dual_hand_data_lock = Lock()
dual_hand_state_array = Array(
    "d", 12, lock=False
)  # [output] current left, right hand state(12) data.
dual_hand_action_array = Array(
    "d", 12, lock=False
)  # [output] current left, right hand action(12) data.


def reset_pose(arm_controller):
    # tau = arm_controller.calculate_tau(init_status)
    # arm_controller.ctrl_dual_arm(init_status, tau)
    arm_controller.reset_dual_arm(config["arm_init_pose"])
    with left_hand_pos_array.get_lock():
        left_hand_pos_array[:] = [1, 1, 1, 1, 1, 1]
    with right_hand_pos_array.get_lock():
        right_hand_pos_array[:] = [1, 1, 1, 1, 1, 1]
    time.sleep(0.5)


def main(args):
    logger.info(f"Task desc: {task_desc}")

    # -------
    # Init
    # -------
    # Init Camera
    realsense_sub = RealsenseSub()
    # Init controller
    arm_controller = G1_29_ArmController(motion_mode=True)
    hand_controller = Inspire_Controller_FTP(
        left_hand_pos_array,
        right_hand_pos_array,
        dual_hand_data_lock,
        dual_hand_state_array,
        dual_hand_action_array,
        simulation_mode=False,
    )
    reset_pose(arm_controller)
    # Init vla client
    if args.replay:
        service_id = "replay"  # 与 start_replay_server.py 中的 service_id 保持一致
        vla_infer = VLAInferClient(service_id=service_id)
    else:
        service_id = "model/flower_vla"
        # vla_infer_client = VLAInferClient(service_id=service_id)
        vla_infer = VLASimplePipeline(work_mode="rpc", service_id=service_id)

    # ------
    # Run
    # ------
    input("wait to start")
    rate = RateLimiter(frequency=30)
    step = 0

    # 时间统计
    infer_count = 0
    total_infer_time = 0

    while True:
        img = realsense_sub.get_latest()
        if img is not None:
            img_timestamp, img = img
        else:
            logger.error("Failed to get image from Realsense")
            continue
        cur_arm_q = arm_controller.get_current_dual_arm_q()
        logger.debug("cur_arm_q:", cur_arm_q)
        cur_hand_state = np.array(dual_hand_state_array[:])
        logger.debug("cur_hand_state:", cur_hand_state)
        # ------
        # Replay mode
        # ------
        if args.replay:
            vla_infer_result = vla_infer.infer(
                step=step,
                task_desc=task_desc,
                obs_img=img,
                joints_state=cur_arm_q.tolist() + cur_hand_state.tolist(),
                robot_type=robot_type,
            )
            for key, value in vla_infer_result.items():
                if key == "obs_img_base64":
                    logger.debug(f"{key}: (base64 image string, length={len(value)})")
                else:
                    logger.debug(f"{key}: {value}")
            logger.debug(f"action size: {len(vla_infer_result['action'])}")
            if vla_infer_result is not None:
                obs_img = vla_infer_result["obs_img_base64"]
                obs_img = base64.b64decode(obs_img)
                obs_img = np.frombuffer(obs_img, dtype=np.uint8)
                obs_img = cv2.imdecode(obs_img, cv2.IMREAD_COLOR)
                joints_state = vla_infer_result["joints_state"]
                action = vla_infer_result["action"]

                if step == vla_infer_result["total_steps"] - 1:
                    logger.info("Replay finished!")
                    break
            else:
                logger.error("Replay client infer failed!")
                continue

            arm_action = action[:14]
            # hand_action = action[14 : 14 + 12]
            hand_action = joints_state[14 : 14 + 12]
            logger.debug(f"arm_action: {arm_action}, size={len(arm_action)}")
            logger.debug(f"hand_action: {hand_action}, size={len(hand_action)}")
            tau = arm_controller.calculate_tau(np.array(arm_action))
            logger.debug("arm_action:", arm_action)
            logger.debug("tau:", tau)

            # Control arm
            arm_controller.ctrl_dual_arm(arm_action, tau)
            cur_arm_q = arm_controller.get_current_dual_arm_q()
            logger.debug("cur_arm_q:", cur_arm_q)

            with left_hand_pos_array.get_lock():
                left_hand_pos_array[:] = hand_action[:6]
            with right_hand_pos_array.get_lock():
                right_hand_pos_array[:] = hand_action[6:]
            cv2.imshow("record_img", obs_img)
            cv2.imshow("cur_img", img)
            cv2.waitKey(1)

        # ------
        # Infer mode
        # ------
        else:
            joints_state = np.concatenate((cur_arm_q, cur_hand_state)).tolist()
            start_time = time.time()
            actions = vla_infer.get_action(
                step=step,
                task_desc=task_desc,
                obs_img=img,
                joints_state=joints_state,
                robot_type=robot_type,
                pending_actions=None,
            )

            # assert (
            #     len(actions) == config["action_chunk_size"]
            # ), f"Expected action length {config['action_chunk_size']}, but got {len(actions)}"

            end_time = time.time()
            infer_count += 1
            if infer_count > 10:
                total_infer_time += end_time - start_time
                avg_infer_time = total_infer_time / (infer_count - 10)
                logger.info(f"Average inference time: {avg_infer_time:.4f} seconds")

            step = step + 1
            action_rate = RateLimiter(frequency=30)
            for action in actions:
                arm_action = action[:14]
                tau = arm_controller.calculate_tau(np.array(arm_action))
                arm_controller.ctrl_dual_arm(arm_action, tau)
                cur_arm_q = arm_controller.get_current_dual_arm_q()
                left_hand_action = action[14:20]
                right_hand_action = action[20:26]
                with left_hand_pos_array.get_lock():
                    left_hand_pos_array[:] = left_hand_action
                with right_hand_pos_array.get_lock():
                    right_hand_pos_array[:] = right_hand_action
                img_show = realsense_sub.get_latest()
                if img_show is not None:
                    img_timestamp, img_show = img_show
                # cv2.imshow("image", img_show)
                cv2.waitKey(1)
                # # cv2.waitKey(0)
                # if cv2.waitKey(1) & 0xFF == ord("q"):
                #     break
                # if cv2.waitKey(1) & 0xFF == ord("r"):
                #     # reset_pose(arm_controller)
                #     input("wait to reset")
                #     step = 0
                #     break
                action_rate.sleep()
        step += 1


if __name__ == "__main__":
    import sys

    logger.remove()  # 移除默认 handler
    logger.add(sys.stderr, level="DEBUG")  # 只输出 >= INFO

    parser = ArgumentParser(description="Model Deploy Hand Arm")
    parser.add_argument(
        "--task_desc",
        type=str,
        help="Task description",
        default="grasps the bottle of black cap on the box",
    )
    parser.add_argument("--replay", action="store_true", help="Run in replay mode")
    args = parser.parse_args()

    ChannelFactoryInitialize(0, networkInterface="enp4s0")
    task_desc = args.task_desc

    config_path = project_dir / "config/g1.yaml"
    config = yaml.safe_load(open(config_path, "r"))
    robot_type = config["robot_type"]

    main(args)
