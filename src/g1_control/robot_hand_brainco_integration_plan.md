# robot_hand_brainco.py 集成计划

## 目标

将 `xr_teleoperate-main\teleop\robot_control\robot_hand_brainco.py` 集成到当前项目 `g1_control-feature-pipeline-v2\src\g1_control\` 目录下，并添加 `main` 函数用于集成验证测试。

---

## 当前状态

两个文件的代码内容**完全一致**，文件本身已存在于目标目录。但「集成」不仅仅是复制文件，还需处理以下问题：

| 项目 | 状态 |
|------|------|
| 文件内容 | ✅ 已一致 |
| Import 路径 | ❌ 仍引用旧项目路径 |
| 依赖模块 | ❌ 需验证可用性 |
| main 测试函数 | ❌ 待添加 |

---

## 步骤一：修复 Import 路径（核心改动）

**文件**: `robot_hand_brainco.py` 第 5 行

**当前代码**（引用旧项目包路径）:
```python
from teleop.robot_control.hand_retargeting import HandRetargeting, HandType
```

**修改为**（引用当前项目包路径）:
```python
from g1_control.hand_retargeting import HandRetargeting, HandType
```

> `hand_retargeting.py` 就在 `g1_control/` 同级目录下，不需要跨包引用。

---

## 步骤二：确认 `logging_mp` 模块可用

- `logging_mp` 在两个项目中都被大量引用（当前项目有 9 处引用）
- 两个项目的源码目录中都**找不到** `logging_mp.py` 源文件
- 它可能是 pip 安装的第三方包，或在 Python `site-packages` 中

**验证方法**:
```bash
python -c "import logging_mp; print(logging_mp.__file__)"
```

如果报 `ModuleNotFoundError`，需要找到该模块并安装或复制到正确位置。

---

## 步骤三：确认 `dex_retargeting` 包可用

`hand_retargeting.py` 第一行依赖：
```python
from dex_retargeting import RetargetingConfig
```

- 两个项目的源码中都**没有** `dex_retargeting` 目录
- 这是手部重定向算法的核心依赖，应为 pip 安装包

**验证方法**:
```bash
python -c "from dex_retargeting import RetargetingConfig; print('OK')"
```

---

## 步骤四：确认 `unitree_sdk2py` 和 DDS 环境

文件头部依赖宇树 DDS 通信 SDK：
```python
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
```

**验证方法**:
```bash
python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('OK')"
```

---

## 步骤五：添加 `main` 函数（集成测试）

在 `robot_hand_brainco.py` 文件末尾添加 `if __name__ == "__main__":` 块。

### 测试内容设计

参考源项目的 `test_brainco.py`，测试流程如下：

1. **初始化 DDS 通信**
   - 调用 `ChannelFactoryInitialize(1)` 使用仿真模式（避免卡在等待真机网络）
   - 真机测试时改为 `ChannelFactoryInitialize(0)`

2. **创建共享内存变量**
   - `multiprocessing.Value('d', ...)` — 左右手 trigger / squeeze 输入
   - `multiprocessing.Array('d', ...)` — 左右手状态 + 动作输出（各 6 电机，共 12 个 float）
   - `multiprocessing.Lock()` — 数据锁
   - `multiprocessing.Value('b', ...)` — 数据就绪标志位

3. **实例化控制器**
   - 使用 `Brainco_Controller_ctrl`（基于 trigger/squeeze 的控制模式）
   - 参数: `Unit_Test=True`, `simulation_mode=True`, `fps=50.0`

4. **发送正弦波运动指令**
   - 用 `math.sin()` 生成 0~1 平滑变化的 ratio
   - 映射到 trigger (10.0→0.0) 和 squeeze (0.0→1.0)
   - 写入共享内存，控制器子进程自动读取并执行

5. **打印状态反馈**
   - 每隔 10 个周期打印左手 6 个关节的目标角度
   - 验证整个数据链路是否跑通

6. **优雅退出**
   - `try/except KeyboardInterrupt` 捕获 Ctrl+C
   - `finally` 清理日志

### main 函数伪代码

```python
if __name__ == "__main__":
    import math
    from multiprocessing import Value, Array, Lock
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    print("初始化 DDS 仿真环境...")
    ChannelFactoryInitialize(1)  # 1=仿真模式, 0=真机模式

    # 创建共享内存
    left_trigger = Value('d', 10.0, lock=True)
    left_squeeze = Value('d', 0.0, lock=True)
    right_trigger = Value('d', 10.0, lock=True)
    right_squeeze = Value('d', 0.0, lock=True)
    xr_data_ready = Value('b', True, lock=True)

    dual_hand_lock = Lock()
    dual_hand_state = Array('d', brainco_Num_Motors * 2, lock=False)
    dual_hand_action = Array('d', brainco_Num_Motors * 2, lock=False)

    print("启动 Brainco 控制器...")
    controller = Brainco_Controller_ctrl(
        left_gripper_trigger_in=left_trigger,
        left_gripper_squeeze_in=left_squeeze,
        right_gripper_trigger_in=right_trigger,
        right_gripper_squeeze_in=right_squeeze,
        dual_hand_data_lock=dual_hand_lock,
        dual_hand_state_array=dual_hand_state,
        dual_hand_action_array=dual_hand_action,
        fps=50.0,
        Unit_Test=True,
        simulation_mode=True,
        xr_motion_data_ready_in=xr_data_ready,
    )

    print("发送正弦波测试指令 (Ctrl+C 停止)...")
    try:
        for i in range(500):
            ratio = (math.sin(i * 0.1) + 1.0) / 2.0
            target_trigger = 10.0 - (ratio * 10.0)
            target_squeeze = ratio * 1.0

            with left_trigger.get_lock():
                left_trigger.value = target_trigger
            with left_squeeze.get_lock():
                left_squeeze.value = target_squeeze
            with right_trigger.get_lock():
                right_trigger.value = target_trigger
            with right_squeeze.get_lock():
                right_squeeze.value = target_squeeze

            if i % 10 == 0:
                with dual_hand_lock:
                    left_action = [round(x, 2) for x in dual_hand_action[:6]]
                print(f"[{i:03d}] ratio={ratio:.2f} | 左手关节指令: {left_action}")

            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n测试被用户手动中断")
    finally:
        print("测试结束")
```

---

## 步骤六：运行验证

### 设置 PYTHONPATH

```bash
export PYTHONPATH="c:/Users/20227/Desktop/工作代码/g1_control-feature-pipeline-v2/src:$PYTHONPATH"
```

### 运行测试

```bash
python robot_hand_brainco.py
```

### 预期结果

- 无 import 报错
- DDS 初始化成功（仿真模式）
- 控制进程正常启动
- 终端打印关节角度输出，数值随正弦波平滑变化
- Ctrl+C 可正常退出

---

## 依赖关系总览

```
robot_hand_brainco.py
├── unitree_sdk2py (宇树 DDS SDK)
│   └── core.channel (ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize)
│   └── idl.unitree_go.msg.dds_ (MotorCmds_, MotorStates_)
├── g1_control.hand_retargeting  ← 步骤一修复
│   ├── dex_retargeting (pip 包) ← 步骤三验证
│   └── logging_mp               ← 步骤二验证
├── numpy
├── logging_mp                   ← 步骤二验证
└── multiprocessing (标准库)
```

---

## 执行顺序建议

| 顺序 | 步骤 | 说明 |
|------|------|------|
| 1 | 步骤二、三、四 | 先验证所有依赖可用，发现问题及时解决 |
| 2 | 步骤一 | 修复 import 路径 |
| 3 | 步骤五 | 添加 main 测试函数 |
| 4 | 步骤六 | 运行验证，确认集成成功 |
