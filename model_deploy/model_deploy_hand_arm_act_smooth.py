import sys
from pathlib import Path
from multiprocessing import Array, Lock
import cv2
import numpy as np
import time
import argparse
from loop_rate_limiters import RateLimiter

sys.path.append(Path(__file__).parents[1].as_posix())

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from g1_control.realsense_sub import RealsenseSub
from g1_control.arm import G1_29_ArmController
from g1_control.robot_hand_inspire import Inspire_Controller_FTP
from model_client import ReplayClient, ModelClient


#task = "right arm grasps the bottle of red cap on the white table"
#task = "grasps the bottle"
task = "grasps the bottle of black cap on the box."
robot_type = "Unitree_G1_Inspire_HeadOnly"
# robot_type = "Unitree_G1_Inspire_RightArmOnly"


left_hand_pos_array = Array('d', 6, lock = True)      # [input]
right_hand_pos_array = Array('d', 6, lock = True)     # [input]
dual_hand_data_lock = Lock()
dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.

def reset_pose(arm_controller):
    #init_status = np.array([-0.15518411993980408, 0.05237096548080444, 0.15836909413337708, 0.4420377314090729, 
    #                        -0.06127065792679787, -0.8409133553504944, -0.038072071969509125, -0.31516262888908386, 
    #                        -0.1505552977323532, -0.040596526116132736, 0.700635552406311, -0.35282692313194275, 
    #                        -0.9857146143913269, -0.4344322681427002])
    init_status = np.array([0.0323, 0.8915, 0.7804, 0.1095, 0.6203, -0.3960, 0.6044, 
                            -0.4958, -1.0567, -0.3222, 0.3484, -0.6698, -0.3158, -0.7585])
    tau = arm_controller.calculate_tau(init_status)
    arm_controller.ctrl_dual_arm(init_status, tau)
    with left_hand_pos_array.get_lock():
        left_hand_pos_array[:] = [1,1,1,1,1,1]
    with right_hand_pos_array.get_lock():
        right_hand_pos_array[:] = [1,1,1,1,1,1]
    time.sleep(0.5)

def main(args):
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
    hand_ctrl = Inspire_Controller_FTP(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=False)
    # with left_hand_pos_array.get_lock():
    #     left_hand_pos_array[:] = [1,1,1,1,1,1]
    # with right_hand_pos_array.get_lock():
    #     right_hand_pos_array[:] = [1,1,1,1,1,1]

    reset_pose(arm_controller)

    input("wait to start")

    # ACT temporal ensembling 初始化
    action_dim = 26
    chunk_size = 32 # chunk 大小
    execute_steps = 10 # 一次采取执行步数。
    # NOTE: 代表每个动作平均约由 chunk size / execute_steps 个动作 chunk 平滑而来。这个比例越高，动作越平滑，但响应越慢；比例过低，平滑效果不明显。
    # buffer
    ensemble_action_buffer = np.zeros((chunk_size, action_dim))
    ensemble_weight_buffer = np.zeros((chunk_size, 1))
    # a. ACT 经典指数衰减权重。离当前时间步越近的动作权重越大，指数衰减率可调。建议 chunk 越大，配合更大的衰减率
    act_weights = np.exp(-0.05 * np.arange(chunk_size))[:, None]
    # b. 线性权重。所有位置的权重从 1 线性衰减到 0.01
    # act_weights = np.linspace(1.0, 0.01, num=chunk_size)[:, None]
    # c. 汉宁窗权重。掐头去尾的汉宁窗，权重在中间位置最大，向两端逐渐减小。
    # act_weights = np.hanning(chunk_size + 2)[1:-1][:, None]

    rate = RateLimiter(frequency=30)
    client = None
    if args.replay:
        client = ReplayClient(debug=False)
    else:
        client = ModelClient(debug=False)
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
            actions = client.infer(step=step,joints_state=joints_state,obs_img=img,task=task,robot_type=robot_type)
            step = step + 1

            # === ACT 时间聚合 ===
            actions_np = np.array(actions)
            current_len = len(actions_np)
            ensemble_action_buffer[:current_len] += actions_np[:, :action_dim] * act_weights[:current_len]
            ensemble_weight_buffer[:current_len] += act_weights[:current_len]
            # 返回平滑后的，设置执行次数 execute steps 步动作
            smoothed_actions = ensemble_action_buffer[:execute_steps] / ensemble_weight_buffer[:execute_steps]
            # 滑动窗口，丢弃已执行动作，后面未执行的动作往前移动。
            ensemble_action_buffer[:-execute_steps] = ensemble_action_buffer[execute_steps:]
            ensemble_action_buffer[-execute_steps:] = 0.0
            ensemble_weight_buffer[:-execute_steps] = ensemble_weight_buffer[execute_steps:]
            ensemble_weight_buffer[-execute_steps:] = 0.0
            # ======

            action_rate = RateLimiter(frequency=30)
            for action in smoothed_actions:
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
                cv2.imshow("image", img_show)
                cv2.waitKey(1)
                # cv2.waitKey(0)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if cv2.waitKey(1) & 0xFF == ord('r'):
                    ensemble_action_buffer.fill(0.0)
                    ensemble_weight_buffer.fill(0.0)
                    reset_pose(arm_controller)
                    input("wait to reset")
                    step = 0
                    break
                action_rate.sleep()
            
            # rate.sleep()
            
            # exit()
            



            
            
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Model Deploy Hand Arm")
    parser.add_argument("--replay", action="store_true", help="Run in replay mode")
    args = parser.parse_args()
    ChannelFactoryInitialize(0, networkInterface="enp4s0")
    # ChannelFactoryInitialize(0)
    main(args)
