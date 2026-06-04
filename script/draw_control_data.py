#!/usr/bin/env python3

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ACTION_TYPES = ("predict", "interpolated")


def find_default_pair(project_root: Path) -> tuple[Path, Path]:
    base_dirs = [
        project_root / "out" / "recorded",
        project_root / "out" / "recorded_data",
    ]

    for base_dir in base_dirs:
        control_file = base_dir / "control-0000.jsonl"
        predict_file = base_dir / "predict-0000.jsonl"
        if control_file.exists() and predict_file.exists():
            return control_file, predict_file

    raise FileNotFoundError(
        "未找到 control/predict 配对文件，请通过 --control 和 --predict 指定。"
    )


def read_timestamps_and_actions(
    jsonl_file: Path,
) -> tuple[list[datetime], list[list[float]], list[str]]:
    timestamps: list[datetime] = []
    actions: list[list[float]] = []
    action_types: list[str] = []
    with jsonl_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {line_number} 行不是合法 JSON") from exc

            if "action_timestamp" not in row:
                continue

            action = row.get("action_value", row.get("action"))
            timestamp_text = row["action_timestamp"]
            action_type = row.get("action_type", "predict")
            if not isinstance(action, list):
                continue
            if not isinstance(timestamp_text, str):
                continue
            if not isinstance(action_type, str):
                action_type = str(action_type)

            try:
                action_values = [float(value) for value in action]
                timestamp_value = datetime.fromisoformat(timestamp_text)
            except (TypeError, ValueError):
                continue

            timestamps.append(timestamp_value)
            actions.append(action_values)
            action_types.append(action_type)

    if not actions:
        raise ValueError(f"{jsonl_file} 中没有可用的 action 数据")

    return timestamps, actions, action_types


def build_joint_series(
    actions: Iterable[list[float]], joint_count: int = 14
) -> list[list[float]]:
    action_list = list(actions)
    if not action_list:
        raise ValueError("动作序列为空")

    min_len = min(len(action) for action in action_list)
    if min_len < joint_count:
        raise ValueError(f"每帧 action 维度仅有 {min_len}，不足 {joint_count} 维")

    return [
        [frame[joint_index] for frame in action_list]
        for joint_index in range(joint_count)
    ]


def plot_joints(
    control_timestamps: list[datetime],
    control_joints: list[list[float]],
    predict_timestamps: list[datetime],
    predict_joints: list[list[float]],
    predict_action_types: list[str],
    output_file: Path,
    title: str,
) -> None:
    num_joints = len(control_joints)
    print(num_joints)
    # if len(control_joints) != 14 or len(predict_joints) != 14:
    #     raise ValueError("joint 数量必须为 14")
    if len(predict_timestamps) != len(predict_action_types):
        raise ValueError("predict timestamp 数量和 action_type 数量不一致")

    figure, axes = plt.subplots(num_joints, 1, figsize=(28, 34), sharex=True)
    axes_flat = list(axes)

    predict_styles = {
        "predict": {
            "color": "#ff7f0e",
            "marker": "x",
            "label": "predict/predict",
            "alpha": 0.32,
            "s": 12,
            "linewidths": 0.7,
            "zorder": 2,
        },
        "interpolated": {
            "color": "#2ca02c",
            "marker": "^",
            "label": "predict/interpolated",
            "alpha": 0.82,
            "s": 22,
            "edgecolors": "black",
            "linewidths": 0.25,
            "zorder": 4,
        },
        "tmp": {
            "color": "#9467bd",
            "marker": "D",
            "label": "predict/tmp",
            "alpha": 0.8,
            "s": 12,
            "edgecolors": "black",
            "linewidths": 0.25,
            "zorder": 3,
        },
    }
    ordered_types = [
        *[
            action_type
            for action_type in ACTION_TYPES
            if action_type in predict_action_types
        ],
        *[
            action_type
            for action_type in sorted(set(predict_action_types))
            if action_type not in ACTION_TYPES
        ],
    ]

    for joint_index in range(num_joints):
        axis = axes_flat[joint_index]
        axis.scatter(
            control_timestamps,
            control_joints[joint_index],
            color="#1f77b4",
            marker="o",
            s=6,
            label="control",
            alpha=0.28,
            linewidths=0,
            zorder=1,
        )
        for type_index, action_type in enumerate(ordered_types):
            indices = [
                index
                for index, value in enumerate(predict_action_types)
                if value == action_type
            ]
            style = predict_styles.get(
                action_type,
                {
                    "color": "#8c564b",
                    "marker": ["s", "^", "D", "v", "P", "*"][type_index % 6],
                    "label": f"predict:{action_type}",
                    "alpha": 0.75,
                    "s": 26,
                    "edgecolors": "black",
                    "linewidths": 0.25,
                    "zorder": 3,
                },
            )
            axis.scatter(
                [predict_timestamps[index] for index in indices],
                [predict_joints[joint_index][index] for index in indices],
                color=style["color"],
                marker=style["marker"],
                s=style["s"],
                label=style["label"],
                alpha=style["alpha"],
                edgecolors=style.get("edgecolors", "none"),
                linewidths=style.get("linewidths", 0),
                zorder=style.get("zorder", 2),
            )
        axis.set_title(f"Joint {joint_index}")
        axis.grid(True, alpha=0.3)

    date_locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    date_formatter = mdates.ConciseDateFormatter(date_locator)
    for axis in axes_flat:
        axis.xaxis.set_major_locator(date_locator)
        axis.xaxis.set_major_formatter(date_formatter)

    axes_flat[-1].set_xlabel("Timestamp")
    for label in axes_flat[-1].get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")
        label.set_fontstyle("italic")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=max(1, len(labels)),
        frameon=False,
    )

    figure.suptitle(title)
    figure.tight_layout(rect=[0, 0.02, 1, 0.985])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=220)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="读取 control/predict 的 jsonl，并将14个关节叠加绘制到同一张图"
    )
    parser.add_argument(
        "--control",
        type=Path,
        default=None,
        help="control jsonl 路径（默认自动查找）",
    )
    parser.add_argument(
        "--predict",
        type=Path,
        default=None,
        help="predict jsonl 路径（默认自动查找）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出图片路径（默认保存在 control 同目录，文件名 control_predict_14joints.png）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]

    if args.control is not None or args.predict is not None:
        if args.control is None or args.predict is None:
            raise ValueError("若手动指定路径，必须同时提供 --control 和 --predict")
        control_file, predict_file = args.control, args.predict
    else:
        control_file, predict_file = find_default_pair(project_root)

    if not control_file.exists():
        raise FileNotFoundError(f"control 文件不存在: {control_file}")
    if not predict_file.exists():
        raise FileNotFoundError(f"predict 文件不存在: {predict_file}")

    output_file = (
        args.output
        if args.output is not None
        else control_file.with_name("control_predict_14joints.png")
    )

    control_timestamps, control_actions, _ = read_timestamps_and_actions(control_file)
    predict_timestamps, predict_actions, predict_action_types = (
        read_timestamps_and_actions(predict_file)
    )

    control_joints = build_joint_series(control_actions, joint_count=16)
    predict_joints = build_joint_series(predict_actions, joint_count=16)

    plot_joints(
        control_timestamps,
        control_joints,
        predict_timestamps,
        predict_joints,
        predict_action_types,
        output_file,
        title=f"14 Joint Curves: {control_file.name} vs {predict_file.name}",
    )

    print(f"control 文件: {control_file}")
    print(f"predict 文件: {predict_file}")
    print(f"control 帧数: {len(control_actions)}")
    print(f"predict 帧数: {len(predict_actions)}")
    for action_type in sorted(set(predict_action_types)):
        print(
            f"predict/{action_type} 帧数: "
            f"{sum(value == action_type for value in predict_action_types)}"
        )
    print(f"已生成图像: {output_file}")


if __name__ == "__main__":
    main()
