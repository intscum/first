from pathlib import Path
from multiprocessing import Value, Array, Lock
import time
from argparse import ArgumentParser
import base64
import json
import yaml

from loguru import logger
import numpy as np
import cv2
from loop_rate_limiters import RateLimiter
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from vla_infer.rpc.client import VLAInferClient
from vla_infer.pipeline import VLASimplePipeline
from g1_control.arm import G1_29_ArmController
from g1_control.camera.unitree_camera_sub import UnitreeCameraSub
from g1_control.robot_hand_unitree import Dex1_1_Gripper_Controller

project_dir = Path(__file__).parents[2].resolve()

left_eef_pos_array = Value("d", 5.0, lock=True)
right_eef_pos_array = Value("d", 5.0, lock=True)
dual_eef_data_lock = Lock()
dual_eef_state_array = Array(
    "d", 2, lock=False
)  # [output] current left, right hand state(12) data.
dual_eef_action_array = Array(
    "d", 2, lock=False
)  # [output] current left, right hand action(12) data.


def reset_pose(arm_controller):
    # tau = arm_controller.calculate_tau(init_status)
    # arm_controller.ctrl_dual_arm(init_status, tau)
    arm_controller.reset_dual_arm(config["arm_init_pose"])
    with left_eef_pos_array.get_lock():
        left_eef_pos_array.value = 5
    with right_eef_pos_array.get_lock():
        right_eef_pos_array.value = 5
    time.sleep(0.5)


def main(args):
    logger.info(f"Task desc: {task_desc}")

    # -------
    # Init
    # -------
    # Init controller
    arm_controller = G1_29_ArmController(motion_mode=False)

    eef_controller = Dex1_1_Gripper_Controller(
        left_eef_pos_array,
        right_eef_pos_array,
        dual_eef_data_lock,
        dual_eef_state_array,
        dual_eef_action_array,
        simulation_mode=False,
    )
    logger.info("Reset pose")
    reset_pose(arm_controller)

    # Init Camera
    unitree_camera_sub = UnitreeCameraSub()

    # Init vla client
    if args.replay:
        service_id = "replay"  # 与 start_replay_server.py 中的 service_id 保持一致
        vla_infer = VLAInferClient(service_id=service_id)
    else:
        service_id = "model/flower_vla-debug"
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
        imgs = unitree_camera_sub.get_latest()
        if imgs is None:
            logger.error("Failed to get image from Realsense")
            continue
        cur_arm_q = arm_controller.get_current_dual_arm_q()
        logger.debug("cur_arm_q:", cur_arm_q)
        cur_eef_state = np.array(dual_eef_state_array[:])
        logger.debug("cur_eef_state:", cur_eef_state)

        # ------
        # Replay mode
        # ------
        if args.replay:
            vla_infer_result = vla_infer.infer(
                step=step,
                task_desc=task_desc,
                obs_img=imgs,
                joints_state=cur_arm_q.tolist() + cur_eef_state.tolist(),
                robot_type=robot_type,
            )
            for key, value in vla_infer_result.items():
                if key == "obs_img_base64":
                    logger.debug(f"{key}: (base64 image string, length={len(value)})")
                else:
                    logger.debug(f"{key}: {value}")
            logger.debug(f"action size: {len(vla_infer_result['action'])}")
            if vla_infer_result is not None:
                obs_imgs = {}
                for k, v in vla_infer_result["obs_img_base64"].items():
                    cur_img = base64.b64decode(v)
                    cur_img = np.frombuffer(cur_img, dtype=np.uint8)
                    cur_img = cv2.imdecode(cur_img, cv2.IMREAD_COLOR)
                    obs_imgs[k] = cur_img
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
            eef_action = joints_state[14 : 14 + 2]
            logger.debug(f"arm_action: {arm_action}, size={len(arm_action)}")
            logger.debug(f"eef_action: {eef_action}, size={len(eef_action)}")
            tau = arm_controller.calculate_tau(np.array(arm_action))
            logger.debug("arm_action:", arm_action)
            logger.debug("tau:", tau)

            # Control arm
            arm_controller.ctrl_dual_arm(arm_action, tau)
            cur_arm_q = arm_controller.get_current_dual_arm_q()
            logger.debug("cur_arm_q:", cur_arm_q)

            with left_eef_pos_array.get_lock():
                left_eef_pos_array.value = eef_action[0]
            with right_eef_pos_array.get_lock():
                right_eef_pos_array.value = eef_action[1]

            # Show real
            for k, v in imgs.items():
                if k in [
                    "observation.images.cam_left_high",
                    "observation.images.cam_right_high",
                ]:
                    cv2.imshow(k.replace("observation.images.", ""), v)
            # Show dataset
            for k, v in obs_imgs.items():
                if k in [
                    "observation.images.cam_left_high",
                    "observation.images.cam_right_high",
                ]:
                    cv2.imshow(k, v)
            # cv2.imshow("record_img", obs_img)
            # cv2.imshow("cur_img", img)
            cv2.waitKey(0)

        # ------
        # Infer mode
        # ------
        else:
            joints_state = np.concatenate((cur_arm_q, cur_eef_state)).tolist()
            start_time = time.time()
            actions = vla_infer.get_action(
                step=step,
                task_desc=task_desc,
                obs_img=imgs,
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
                left_eef_action = action[14]
                right_eef_action = action[15]
                with left_eef_pos_array.get_lock():
                    left_eef_pos_array.value = left_eef_action
                with right_eef_pos_array.get_lock():
                    right_eef_pos_array.value = right_eef_action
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

    config_path = project_dir / "config/g1d.yaml"
    config = yaml.safe_load(open(config_path, "r"))
    robot_type = config["robot_type"]

    main(args)
