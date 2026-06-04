import json

from pipeline.control_node import ControlNode

import zenoh

if __name__ == "__main__":
    control_node = ControlNode()
    control_node.run()
