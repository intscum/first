import sys
from pathlib import Path

sys.path.append(Path(__file__).parents[1].as_posix())

import numpy as np
import time

from g1_control.arm import G1_29_ArmController
from unitree_sdk2py.core.channel import ChannelFactoryInitialize 

if __name__ == '__main__':
    # ChannelFactoryInitialize(0, networkInterface="enp4s0")
    ChannelFactoryInitialize(0)
    arm_controller = G1_29_ArmController(motion_mode=True)
    arm_controller.ctrl_dual_arm_go_home()

    # cur_q = arm_controller.get_current_dual_arm_q()
    # t = np.zeros(14)
    # cur_q[0] = -0.1
    # tau = arm_controller.calculate_tau(cur_q)
    # print(tau)
    # print(cur_q)
    # arm_controller.ctrl_dual_arm(cur_q, tau)

    # time.sleep(2)

