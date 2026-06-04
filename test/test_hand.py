from multiprocessing import Array, Lock
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

import sys
from pathlib import Path

sys.path.append(Path(__file__).parents[1].as_posix())

import numpy as np
import time
import logging_mp
logger_mp = logging_mp.getLogger(__name__)
from g1_control.robot_hand_inspire import Inspire_Controller_FTP



if __name__ == "__main__":
    try:
        ChannelFactoryInitialize(0, networkInterface="enp4s0")
    except Exception as e:
        logger_mp.error(f"Failed to initialize Cyclone DDS: {e}")
        sys.exit(1)



    left_hand_pos_array = Array('d', 6, lock = True)      # [input]
    right_hand_pos_array = Array('d', 6, lock = True)     # [input]
    dual_hand_data_lock = Lock()
    dual_hand_state_array = Array('d', 12, lock = False)   # [output] current left, right hand state(12) data.
    dual_hand_action_array = Array('d', 12, lock = False)  # [output] current left, right hand action(12) data.
   
    hand_ctrl = Inspire_Controller_FTP(left_hand_pos_array, right_hand_pos_array, dual_hand_data_lock, dual_hand_state_array, dual_hand_action_array, simulation_mode=False)
    logger_mp.info("Inspire_Controller_FTP has been started.")
    with left_hand_pos_array.get_lock():
        left_hand_pos_array[:] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    with right_hand_pos_array.get_lock():
        right_hand_pos_array[:] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    time.sleep(1.0)
    with left_hand_pos_array.get_lock():
        left_hand_pos_array[:] = [1, 1, 1, 1, 1, 1]
    with right_hand_pos_array.get_lock():
        right_hand_pos_array[:] = [1, 1, 1, 1, 1, 1]
    time.sleep(1.0)