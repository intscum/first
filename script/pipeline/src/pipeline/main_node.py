from pynput import keyboard
import time
import json
import zenoh

from loguru import logger

VLA_STOP_KEY = False
VLA_RESET_KEY = False
CONTINUE_KEY = False


def on_press(key):
    try:
        if key.char == "s":
            global VLA_STOP_KEY
            VLA_STOP_KEY = True
            print("[KEYBOARD]: VLA Stop key pressed.")
        elif key.char == "r":
            global VLA_RESET_KEY
            VLA_RESET_KEY = True
            print("[KEYBOARD]: VLA Reset key pressed.")
        elif key.char == "n":
            global CONTINUE_KEY
            CONTINUE_KEY = True
            print("[KEYBOARD]: Continue key pressed.")
    except:
        pass


config = {
    "control_frequency": 30,
    # grasp cup
    "grasp_cup_pose": [
        0.2737165,
        0.08652774,
        0.09840845,
        -0.18675974,
        -0.07977933,
        -0.29931545,
        -0.10980459,
        0.19422013,
        -0.06546361,
        -0.02694433,
        -0.04040231,
        -0.11040998,
        -0.42810324,
        -0.05356358,
        5,
        5,
    ],
    # put cup
    "put_cup_pose": [
        0.22285284101963043,
        0.5451428890228271,
        -0.37522298097610474,
        -0.9850533604621887,
        -0.5464686751365662,
        0.32421451807022095,
        -0.6799750924110413,
        0.30228298902511597,
        -0.04600253701210022,
        -0.06383102387189865,
        -0.27353131771087646,
        -0.006349330767989159,
        -0.2859947085380554,
        0.004848260432481766,
        4.0,
        4.0,
    ],
    # grasp apple
    "grasp_apple_pose": [
        0.1204259917140007,
        0.0507371723651886,
        0.05415287986397743,
        -0.3451879918575287,
        -0.027369171380996704,
        -0.05437193438410759,
        -0.006330317817628384,
        0.05589995160698891,
        -0.0905236229300499,
        -0.07822638005018234,
        -0.3555767834186554,
        -0.13788244128227234,
        -0.028381528332829475,
        -0.04467719793319702,
        5,
        5,
    ],
}


class MainNode:
    def __init__(self):
        # zenoh
        config = zenoh.Config()
        self.session = zenoh.open(config)
        self.pub_vla_start = self.session.declare_publisher("vla/grasp_cup/start")
        self.pub_vla_stop = self.session.declare_publisher("vla/grasp_cup/stop")
        self.pub_place_start = self.session.declare_publisher("vla/place_cup/start")
        self.pub_place_stop = self.session.declare_publisher("vla/place_cup/stop")

        self.pub_navigation = self.session.declare_publisher("slam/navigation")
        self.pub_keep_control = self.session.declare_publisher("control/keep")
        self.pub_reset_control = self.session.declare_publisher("control/reset")

        # keyboard
        self.listener = keyboard.Listener(on_press=on_press)
        self.listener.start()

        # keyboard message
        logger.info(
            "\n"
            "╔══════════════════════════════════════╗\n"
            "║           MAIN NODE CONTROL         ║\n"
            "╠══════════════════════════════════════╣\n"
            "║  [s] Stop VLA                       ║\n"
            "║  [r] Reset                          ║\n"
            "║  [n] Continue Pipeline              ║\n"
            "╚══════════════════════════════════════╝"
        )

    def navigate(self, x, y):
        message = {
            "action_name": "agent.actions.MoveToAction",
            "options": {
                "target": {"x": x, "y": y, "z": 0},
                "move_options": {
                    "mode": 0,
                    "speed_ratio": 0.5,
                    "flags": ["precise", "with_yaw"],
                    "yaw": 1.51,
                },
            },
        }
        self.pub_navigation.put(json.dumps(message))

    def vla_control(self, pub_vla_start, pub_vla_stop, prompt, use_stop_key=True):
        message = {"command": "start", "prompt": prompt}
        pub_vla_start.put(json.dumps(message))

        # wait for stop key
        global VLA_STOP_KEY
        VLA_STOP_KEY = False  # Reset the stop key before waiting
        while use_stop_key:
            if VLA_STOP_KEY:
                print("[MAIN NODE]: Received VLA Stop signal.")
                VLA_STOP_KEY = False  # Reset the flag after handling
                pub_vla_stop.put(json.dumps({"command": "stop"}))
                break
            time.sleep(0.1)  # Sleep to reduce CPU usage

    def grasp_cup_pipline(self):
        global VLA_STOP_KEY, VLA_RESET_KEY, CONTINUE_KEY

        # navigate to cup
        # cpu_location = {"x": -0.41, "y": 6.2}
        # self.navigate(cpu_location["x"], cpu_location["y"])

        # vla grasp cup
        # self.pub_reset_control.put(
        #         json.dumps({"command": "reset", "init_pose": config["grasp_cup_pose"]})
        #     )
        # time.sleep(0.5)
        self.vla_control(self.pub_vla_start, self.pub_vla_stop,
                         "left arm lifts the water cup from the water dispenser", use_stop_key=True)

        self.pub_reset_control.put(
                json.dumps({"command": "reset", "init_pose": config["put_cup_pose"]})
            )
        time.sleep(2)

        # wait for navigate to desk signal
        logger.info("Waiting for the continue signal to navigate end to the desk\n" \
        "Press [n] to continue...")
        CONTINUE_KEY = False
        while not CONTINUE_KEY:
            time.sleep(0.1)
        CONTINUE_KEY = False

        # keep this pose
        # message = {"action": "keep"}
        # self.pub_keep_control.put(json.dumps(message))

        # navigate to desk
        # desk_location = {"x": -0.41, "y": 5.5}
        # self.navigate(desk_location["x"], desk_location["y"])

        # vla put cup
        self.vla_control(self.pub_place_start, self.pub_place_stop,
                         "Left arm places the water cup onto the  coaster on the tea table", use_stop_key=True)
        self.pub_reset_control.put(
                json.dumps({"command": "reset", "init_pose": config["grasp_cup_pose"]})
            )

        # grasp basketbox
        # self.vla_control("Left arm grasps the banana in the box", use_stop_key=True)

    def vla_test(self):
        global CONTINUE_KEY, VLA_RESET_KEY
        CONTINUE_KEY = False
        VLA_RESET_KEY = False

        # grasp cup
        # prompt = "left arm lifts the water cup from the water dispenser"
        # init_pose = config["grasp_cup_pose"]

        # put cup
        prompt = "Left arm places the water cup onto the  coaster on the tea table"
        init_pose = config["put_cup_pose"]

        # grasp apple
        # prompt = "Left arm grasps the banana in the box"
        # init_pose = config["grasp_apple_pose"]

        while True:
            if CONTINUE_KEY:
                print("[MAIN NODE]: Starting the grasp cup pipeline.")
                CONTINUE_KEY = False  # Reset the flag after handling

                # self.vla_control(self.pub_vla_start, self.pub_vla_stop, prompt, use_stop_key=True)

                self.vla_control(self.pub_place_start, self.pub_place_stop, prompt, use_stop_key=True)

                self.pub_reset_control.put(
                    json.dumps({"command": "reset", "init_pose": init_pose})
                )
            if VLA_RESET_KEY:
                print("[MAIN NODE]: Resetting the Robot.")
                VLA_RESET_KEY = False  # Reset the flag after handling
                self.pub_reset_control.put(
                    json.dumps({"command": "reset", "init_pose": init_pose})
                )
            time.sleep(0.1)  # Sleep to reduce CPU usage

    def run(self):
        global CONTINUE_KEY, VLA_RESET_KEY
        CONTINUE_KEY = False
        VLA_RESET_KEY = False
        while True:
            if CONTINUE_KEY:
                print("[MAIN NODE]: Starting the grasp cup pipeline.")
                CONTINUE_KEY = False  # Reset the flag after handling
                self.grasp_cup_pipline()
            if VLA_RESET_KEY:
                print("[MAIN NODE]: Resetting the Robot.")
                VLA_RESET_KEY = False  # Reset the flag after handling
                self.pub_reset_control.put(json.dumps({"command": "reset", "init_pose": config["grasp_cup_pose"]}))
            time.sleep(0.1)  # Sleep to reduce CPU usage


if __name__ == "__main__":
    main_node = MainNode()
    main_node.vla_test()
