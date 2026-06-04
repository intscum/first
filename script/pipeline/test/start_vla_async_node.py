import json
import argparse

from vla_infer.pipeline.simple_pipeline import VLASimplePipeline
from pipeline.vla_async_node import VLAAsyncNode

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VLA node")
    parser.add_argument("--service_id", type=str, help="service id")
    parser.add_argument("--start_topic", type=str,
                        help="start topic name for VLA control, e.g., vla/grasp_cup/start")
    parser.add_argument("--stop_topic", type=str,
                        help="stop topic name for VLA control, e.g., vla/grasp_cup/stop")
    args = parser.parse_args()

    print("[INFO]: service_id: ", args.service_id)
    print("[INFO]: start_topic: ", args.start_topic)
    print("[INFO]: stop_topic: ", args.stop_topic)

    vla_pipeline = VLASimplePipeline(work_mode="rpc", service_id=args.service_id)
    vla_async_node = VLAAsyncNode(vla_pipeline, start_vla_topic=args.start_topic, stop_vla_topic=args.stop_topic)