import json

import zenoh

from pipeline.main_node import MainNode

if __name__ == "__main__":
    config = zenoh.Config()
    session = zenoh.open(config)

    main_node = MainNode()
    main_node.run()
    # main_node.vla_test()
