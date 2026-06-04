import sys
from pathlib import Path

sys.path.append(Path(__file__).parents[1].as_posix())

import cv2

from g1_control.realsense_sub import RealsenseSub


if __name__ == '__main__':
    realsense_sub = RealsenseSub()
    while True:
        img = realsense_sub.get_latest()
        if img is not None:
            timestamp, img = img
            cv2.imshow("recv", img)
            cv2.waitKey(1)