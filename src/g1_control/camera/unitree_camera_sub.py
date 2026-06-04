from queue import Queue
from copy import deepcopy
from threading import Thread

from loguru import logger
import cv2
from loop_rate_limiters import RateLimiter

from teleimager.image_client import ImageClient


class UnitreeCameraSub:
    def __init__(self, topic_name="g1/image/head_image"):
        self.image_client = ImageClient(request_bgr=True)
        self.camera_config = self.image_client.get_cam_config()
        logger.info(f"Camera config: {self.camera_config}")
        self.imgs_queue = Queue(maxsize=2)

        self.listen_thread = Thread(target=self._listen, daemon=True)
        self.listen_thread.start()

    def _listen(self):
        rate = RateLimiter(frequency=30)
        while True:
            imgs = {}
            if self.camera_config["head_camera"]["enable_zmq"]:
                head_img = self.image_client.get_head_frame()
                if head_img.bgr is not None:
                    # head_img = cv2.cvtColor(head_img.bgr, cv2.COLOR_BGR2RGB)
                    (
                        imgs["observation.images.cam_left_high"],
                        imgs["observation.images.cam_right_high"],
                    ) = (
                        head_img.bgr[:, : head_img.bgr.shape[1] // 2, :],
                        head_img.bgr[:, head_img.bgr.shape[1] // 2 :, :],
                    )
            if self.camera_config["left_wrist_camera"]["enable_zmq"]:
                body_img = self.image_client.get_left_wrist_frame()
                if body_img.bgr is not None:
                    # imgs["observation.images.cam_left_wrist"] = cv2.cvtColor(
                    #     body_img.bgr, cv2.COLOR_BGR2RGB
                    # )
                    imgs["observation.images.cam_left_wrist"] = body_img.bgr
            if self.camera_config["right_wrist_camera"]["enable_zmq"]:
                body_img = self.image_client.get_right_wrist_frame()
                if body_img.bgr is not None:
                    # imgs["observation.images.cam_right_wrist"] = cv2.cvtColor(
                    #     body_img.bgr, cv2.COLOR_BGR2RGB
                    # )
                    imgs["observation.images.cam_right_wrist"] = body_img.bgr
            if imgs:
                if self.imgs_queue.full():
                    self.imgs_queue.get()
                self.imgs_queue.put(imgs)
            rate.sleep()

    def get_latest(self):
        if not self.imgs_queue.empty():
            return deepcopy(self.imgs_queue.queue[-1])
        else:
            return None
