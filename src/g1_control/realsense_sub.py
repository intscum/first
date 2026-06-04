from queue import Queue
import struct

import cv2
import numpy as np
import zenoh


class RealsenseSub:
    def __init__(self, topic_name="g1/image/head_image"):
        self.topic_name = topic_name

        conf = zenoh.Config()
        self.session = zenoh.open(conf)

        self.sub = self.session.declare_subscriber(
            self.topic_name, self._listen_callback
        )

        self.img_queue = Queue(maxsize=2)

    def _listen_callback(self, sample):
        payload = sample.payload.to_bytes()
        payload = sample.payload.to_bytes()
        timestamp = struct.unpack("d", sample.attachment.to_bytes())[0]

        # 转为 numpy array
        img_array = np.frombuffer(payload, dtype=np.uint8)

        # 解码
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is not None:
            if self.img_queue.full():
                self.img_queue.get()
            self.img_queue.put((timestamp, img))

    def get_latest(self):
        if not self.img_queue.empty():
            return self.img_queue.queue[-1]
        else:
            return None
