import sys
from pathlib import Path
from multiprocessing import Array, Lock
import cv2
import numpy as np
import time
import argparse
from loop_rate_limiters import RateLimiter
from scipy.interpolate import CubicSpline

sys.path.append(Path(__file__).parents[1].as_posix())

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from g1_control.realsense_sub import RealsenseSub
from g1_control.arm import G1_29_ArmController
from g1_control.robot_hand_inspire import Inspire_Controller_FTP

# from model_client import ReplayClient, ModelClient
from vla_infer.pipeline import VLASimplePipeline

task = "grasps the bottle of black cap on the box."
robot_type = "Unitree_G1_Inspire_RightArmOnly"
# robot_type = "Unitree_G1_Inspire_RightArmOnly"

left_hand_pos_array = Array("d", 6, lock=True)  # [input]
right_hand_pos_array = Array("d", 6, lock=True)  # [input]
dual_hand_data_lock = Lock()
dual_hand_state_array = Array(
    "d", 12, lock=False
)  # [output] current left, right hand state(12) data.
dual_hand_action_array = Array(
    "d", 12, lock=False
)  # [output] current left, right hand action(12) data.


def reset_pose(arm_controller):
    #    init_status = np.array([-0.15518411993980408, 0.05237096548080444, 0.15836909413337708, 0.4420377314090729,
    #                           -0.06127065792679787, -0.8409133553504944, -0.038072071969509125, -0.31516262888908386,
    #                           -0.1505552977323532, -0.040596526116132736, 0.700635552406311, -0.35282692313194275,
    #                           -0.9857146143913269, -0.4344322681427002])
    init_status = np.array(
        [
            0.0323,
            0.8915,
            0.7804,
            0.1095,
            0.6203,
            -0.3960,
            0.6044,
            -0.4958,
            -1.0567,
            -0.3222,
            0.3484,
            -0.6698,
            -0.3158,
            -0.7585,
        ]
    )
    tau = arm_controller.calculate_tau(init_status)
    arm_controller.ctrl_dual_arm(init_status, tau)
    with left_hand_pos_array.get_lock():
        left_hand_pos_array[:] = [1, 1, 1, 1, 1, 1]
    with right_hand_pos_array.get_lock():
        right_hand_pos_array[:] = [1, 1, 1, 1, 1, 1]
    time.sleep(0.5)


def main(args):
    task = args.task
    print("Task prompt:", task)

    realsense_sub = RealsenseSub()
    arm_controller = G1_29_ArmController(motion_mode=True)
    # arm_controller.speed_gradual_max()
    # arm_controller.speed_instant_max()
    # arm_controller.ctrl_dual_arm_go_home()

    # tau = arm_controller.calculate_tau(init_status)
    # arm_controller.ctrl_dual_arm(init_status, tau)
    # time.sleep(0.5)

    # left_hand_pos_array = Array('d', 6, lock = True)      # [input]
    # right_hand_pos_array = Array('d', 6, lock = True)     # [input]
    # dual_hand_data_lock = Lock()
    # dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
    # dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
    hand_ctrl = Inspire_Controller_FTP(
        left_hand_pos_array,
        right_hand_pos_array,
        dual_hand_data_lock,
        dual_hand_state_array,
        dual_hand_action_array,
        simulation_mode=False,
    )
    # with left_hand_pos_array.get_lock():
    #     left_hand_pos_array[:] = [1,1,1,1,1,1]
    # with right_hand_pos_array.get_lock():
    #     right_hand_pos_array[:] = [1,1,1,1,1,1]

    reset_pose(arm_controller)

    input("wait to start")

    rate = RateLimiter(frequency=30)
    client = None
    # if args.replay:
    #     client = ReplayClient(debug=False)
    # else:
    #     client = ModelClient(debug=False)

    vla_infer = VLASimplePipeline(work_mode="rpc", service_id="model/flower_vla")

    step = 0
    while True:
        img = realsense_sub.get_latest()
        if img is not None:
            timestamp, img = img
        cur_arm_q = arm_controller.get_current_dual_arm_q()
        print("cur_arm_q:", cur_arm_q)
        cur_hand_state = np.array(dual_hand_state_array[:])
        print("cur_hand_state:", cur_hand_state)

        if args.replay:
            output = client.infer()
            if output is not None:
                data_img = output["image"]
                arm_action = output["arm_q"]
            else:
                print("replay client infer failed")
                continue
            t = np.zeros(14)
            print("arm_action:", arm_action)
            tau = arm_controller.calculate_tau(np.array(arm_action))
            print("arm_action:", arm_action)
            print("tau:", tau)
            arm_controller.ctrl_dual_arm(arm_action, tau)
            cur_arm_q = arm_controller.get_current_dual_arm_q()
            print("cur_arm_q:", cur_arm_q)

            hand_action = output["hand_state"]
            with left_hand_pos_array.get_lock():
                left_hand_pos_array[:] = hand_action[:6]
            with right_hand_pos_array.get_lock():
                right_hand_pos_array[:] = hand_action[6:]
            cv2.imshow("data_img", data_img)
            cv2.imshow("now_img", img)
            cv2.waitKey(0)
        else:
            joints_state = np.concatenate((cur_arm_q, cur_hand_state)).tolist()
            # actions = client.infer(
            #     step=step,
            #     joints_state=joints_state,
            #     obs_img=img,
            #     task=task,
            #     robot_type=robot_type,
            # )
            actions = vla_infer.get_action(
                step=step,
                task_desc="grasps the bottle of black cap on the box",
                obs_img=img,
                joints_state=joints_state,
                robot_type=robot_type,
                pending_actions=None,
            )
            step = step + 1
            action_rate = RateLimiter(frequency=30)
            for action in actions:
                arm_action = action[:14]
                t = np.zeros(14)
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
                    timestamp, img_show = img_show
                # cv2.imshow("image", img_show)
                # cv2.waitKey(1)
                # # cv2.waitKey(0)
                # if cv2.waitKey(1) & 0xFF == ord("q"):
                #     break
                # if cv2.waitKey(1) & 0xFF == ord("r"):
                #     reset_pose(arm_controller)
                #     input("wait to reset")
                #     step = 0
                #     break
                action_rate.sleep()

            # rate.sleep()

            # exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Deploy Hand Arm")
    parser.add_argument(
        "task",
        type=str,
        help="Task description",
        default="grasps the bottle of black cap on the table",
    )
    parser.add_argument("--replay", action="store_true", help="Run in replay mode")
    args = parser.parse_args()
    ChannelFactoryInitialize(0, networkInterface="enp4s0")
    # ChannelFactoryInitialize(0)
    main(args)
