import time
import json

import requests
import zenoh
from loguru import logger


class SLAMNode:
    def __init__(self):
        # --------
        # 底盘通信
        # --------
        self.ip = "192.168.123.163"
        self.base_url = f"http://{self.ip}:1448/api/core/motion/v1/actions"

        self.request_session = requests.Session()
        self.request_session.trust_env = False  # 绕过系统代理（Windows 必须）

        # --------
        # Message
        # --------
        self.zenoh_config = zenoh.Config()
        self.session = zenoh.open(self.zenoh_config)

        self.sub_navigation = self.session.declare_subscriber(
            "slam/navigation", self.message_callback_navigation
        )

    def run_action(self, payload, timeout=120):
        """发送 action 并等待完成，返回 True/False"""
        resp = self.request_session.post(self.base_url, json=payload, timeout=5)
        if resp.status_code != 200:
            print(f"创建失败: HTTP {resp.status_code} {resp.text}")
            return False
        action_id = resp.json()["action_id"]
        print(f"已创建 action_id={action_id}")
        t0 = time.time()
        while time.time() - t0 < timeout:
            state = self.request_session.get(
                f"{self.base_url}/{action_id}", timeout=5
            ).json()["state"]
            if state["status"] == 4:
                ok = state["result"] == 0
                msg = "成功" if ok else f"失败 reason={state.get('reason', '')}"
                print(f"[完成] {msg}")
                return ok
            print(f"  执行中... status={state['status']}")
            time.sleep(1)
        print("超时")

        return False

    # Message: slam/navigation
    def message_callback_navigation(self, sample):
        message = json.loads(sample.payload.to_bytes())
        logger.info(message)

        # # TODO: 解析 message 中的坐标
        # self.run_action(
        #     {
        #         "action_name": "agent.actions.MoveToAction",
        #         "options": {
        #             "target": {"x": -0.41, "y": 6.2, "z": 0},
        #             "move_options": {
        #                 "mode": 0,
        #                 "speed_ratio": 0.5,
        #                 "flags": ["precise", "with_yaw"],
        #                 "yaw": 1.51,
        #             },
        #         },
        #     }
        # )
