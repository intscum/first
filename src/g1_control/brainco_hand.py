"""BrainCo 灵巧手高层控制类封装。

本模块基于 brainco-hand-sdk (bc_stark_sdk) 提供一个易用的灵巧手控制类。
两种控制方式拆成两个独立函数，**6 个关节均逐指独立给值，不做任何联动**：

    1. :meth:`Brainco_Hand.set_hand_angles`     —— 按物理角度（°）控制；
    2. :meth:`Brainco_Hand.set_hand_normalized` —— 按 0~1000 归一化值控制。

注：类名 ``Brainco_Hand`` 按用户要求保留小写下划线风格，
其余命名遵循 PEP 8 规范。
"""

import asyncio
import sys
from pathlib import Path
from typing import Optional, Sequence, Union

# 将 python/ 目录加入 sys.path，使本文件无论放在哪个子目录下
# 都能正确 import 到仓库提供的 common_imports / SDK。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# SDK 入口（与仓库内其它示例保持一致的导入方式）
from common_imports import sdk as libstark  # noqa: E402


class Brainco_Hand:
    """BrainCo 灵巧手高层控制类。

    该类封装了 SDK 中常用的连接、配置与位置控制接口，
    提供两个独立的控制函数，6 个关节均逐指独立给值：

        * :meth:`set_hand_angles`     —— 物理角度（°）控制；
        * :meth:`set_hand_normalized` —— 归一化（0~1000）控制。

    手指顺序固定为::

        [Thumb, ThumbAux, Index, Middle, Ring, Pinky]
        [拇指,   拇指辅助,  食指,   中指,    无名指, 小指]

    Attributes:
        port (str): 串口名称，例如 ``"COM3"`` 或 ``"/dev/ttyUSB0"``。
        baudrate: SDK 的 ``Baudrate`` 枚举值。
        slave_id (int): Modbus 从机 ID，默认 1。
        client: 由 ``libstark.modbus_open`` 返回的设备上下文，
            未连接时为 ``None``。
    """

    # 手指数量（拇指 / 拇指辅助 / 食指 / 中指 / 无名指 / 小指）
    NUM_FINGERS = 6

    # 归一化值合法范围
    MIN_NORMALIZED = 0
    MAX_NORMALIZED = 1000

    # 左手
    # SLAVE_ID = 0x7e  # Left hand
    # PORT = "/dev/ttyUSB2"  # Replace with actual serial port name

    # 右手
    # SLAVE_ID = 0x7f  # Right hand
    # PORT = "/dev/ttyUSB1" # Replace with actual serial port name

    def __init__(
        self,
        port: str,
        baudrate: Optional[object] = None,
        slave_id: int = 1,
    ) -> None:
        """初始化灵巧手控制对象（此时尚未建立通信）。

        Args:
            port: 串口名称，例如 ``"/dev/ttyUSB0"``。
            baudrate: SDK 的 ``Baudrate`` 枚举值；若为 ``None``，
                默认使用 ``Baudrate.Baud460800``。
            slave_id: Modbus 从机 ID，默认 1。
        """
        self.port = port
        self.baudrate = baudrate or libstark.Baudrate.Baud460800
        self.slave_id = slave_id
        self.client = None  # 建立连接后由 connect() 赋值

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """建立与灵巧手的 Modbus 连接。

        连接成功后会读取并打印设备信息，便于确认通信正常。
        """
        self.client = await libstark.modbus_open(self.port, self.baudrate)
        # 读取一次设备信息，验证连接可用
        # 注：当前 SDK 版本下 get_device_info 是异步的，需要 await，
        # 否则打印出来会是 "<Future pending ...>"。
        device_info = self.client.get_device_info(self.slave_id)
        if asyncio.iscoroutine(device_info) or hasattr(device_info, "__await__"):
            device_info = await device_info
        print(f"[Brainco_Hand] 已连接设备: {device_info}")

    async def disconnect(self) -> None:
        """关闭与灵巧手的连接并释放资源。"""
        if self.client is not None:
            libstark.modbus_close(self.client)
            self.client = None

    # ------------------------------------------------------------------
    # 单位模式切换（内部使用）
    # ------------------------------------------------------------------

    async def _set_unit_mode(self, physical: bool) -> None:
        """切换手指控制的单位模式。

        Args:
            physical: 为 ``True`` 时切换到物理单位（角度°），
                为 ``False`` 时切换到归一化单位（0~1000）。
        """
        mode = (
            libstark.FingerUnitMode.Physical
            if physical
            else libstark.FingerUnitMode.Normalized
        )
        await self.client.set_finger_unit_mode(self.slave_id, mode)

    # ------------------------------------------------------------------
    # 控制函数 1：按关节角控制
    # ------------------------------------------------------------------

    async def set_hand_angles(
        self, joint_angles: Sequence[Union[int, float]]
    ) -> None:
        """按各手指关节角控制灵巧手（物理单位模式）。

        该方法使用 **物理单位模式**，输入为 6 个关节的目标角度（°）。
        每个关节相互独立，不做联动钳制。实际可达范围受设备出厂限位影响，
        可通过 SDK 的 ``get_finger_min/max_position`` 查询。

        SDK 的 ``set_finger_positions`` 只接受 int，
        输入若为 float 将被截断为整数（最小步长 1°）。

        Args:
            joint_angles: 长度必须为 6 的角度序列，顺序为
                ``[Thumb, ThumbAux, Index, Middle, Ring, Pinky]``。

        Raises:
            RuntimeError: 未先调用 :meth:`connect` 建立连接。
            ValueError: 输入长度不为 6 或包含非数值元素。
        """
        self._ensure_connected()

        if len(joint_angles) != self.NUM_FINGERS:
            raise ValueError(
                f"关节角数量错误：期望 {self.NUM_FINGERS} 个，"
                f"实际收到 {len(joint_angles)} 个。"
            )
        if not all(isinstance(a, (int, float)) for a in joint_angles):
            raise ValueError("关节角序列必须全部为 int 或 float 类型。")

        # 切换到物理单位模式，使下方位置值按角度（°）解释
        await self._set_unit_mode(physical=True)

        # SDK 的 set_finger_positions 仅接受 int 类型，统一转换
        int_positions = [int(a) for a in joint_angles]
        await self.client.set_finger_positions(
            self.slave_id, int_positions
        )

    # ------------------------------------------------------------------
    # 控制函数 2：按归一化值控制
    # ------------------------------------------------------------------

    async def set_hand_normalized(
        self, values: Sequence[int]
    ) -> None:
        """按归一化值逐指独立控制灵巧手（归一化单位模式）。

        该方法使用 **归一化单位模式**，输入为 6 个关节的归一化值，
        每个关节相互独立，不做任何联动钳制：

            * ``0``    —— 该关节完全张开；
            * ``1000`` —— 该关节完全闭合。

        ⚠️ 注意：由于不再对拇指 (Thumb) 与拇指辅助 (ThumbAux) 做
        机械限位钳制，使用时应自行确保这两个关节的取值不会触发
        机械冲突（一般建议二者均 ≤ 500）。

        Args:
            values: 长度必须为 6 的整数序列，顺序为
                ``[Thumb, ThumbAux, Index, Middle, Ring, Pinky]``，
                每个值范围 [0, 1000]。

        Raises:
            RuntimeError: 未先调用 :meth:`connect` 建立连接。
            ValueError: 输入长度不为 6、含非 int 元素或元素越界。
        """
        self._ensure_connected()

        if len(values) != self.NUM_FINGERS:
            raise ValueError(
                f"归一化值数量错误：期望 {self.NUM_FINGERS} 个，"
                f"实际收到 {len(values)} 个。"
            )
        # 排除 bool（bool 是 int 子类，避免被误传入）
        if not all(
            isinstance(v, int) and not isinstance(v, bool) for v in values
        ):
            raise ValueError("归一化值序列必须全部为 int 类型。")
        # 逐项校验范围
        for i, v in enumerate(values):
            if not (self.MIN_NORMALIZED <= v <= self.MAX_NORMALIZED):
                raise ValueError(
                    f"第 {i} 个归一化值越界：应为 "
                    f"[{self.MIN_NORMALIZED}, {self.MAX_NORMALIZED}]，"
                    f"实际为 {v}。"
                )

        # 切换到归一化单位模式
        await self._set_unit_mode(physical=False)

        # 逐指独立下发
        await self.client.set_finger_positions(
            self.slave_id, list(values)
        )

    # ------------------------------------------------------------------
    # 状态读取
    # ------------------------------------------------------------------

    def _ensure_connected(self) -> None:
        """检查连接是否已建立，未建立则抛出异常。"""
        if self.client is None:
            raise RuntimeError(
                "尚未连接到灵巧手，请先调用 await Brainco_Hand.connect()。"
            )

    async def get_motor_status(self):
        """读取并返回灵巧手当前的电机状态。

        Returns:
            SDK 的 ``MotorStatusData`` 对象，包含
            ``.positions / .speeds / .currents / .states`` 等字段。
        """
        self._ensure_connected()
        return await self.client.get_motor_status(self.slave_id)

    async def get_actual_q(self) -> list:
        """读取并返回灵巧手当前各关节的实际角度（°）。

        内部会先把单位模式切换到 :attr:`FingerUnitMode.Physical`，
        再读取电机状态，确保返回的 ``positions`` 已被设备按物理角度
        （而非归一化千分比）解释。

        返回的列表顺序与控制函数接收的关节顺序一致::

            [Thumb, ThumbAux, Index, Middle, Ring, Pinky]
            [拇指,   拇指辅助,  食指,   中指,    无名指, 小指]

        Returns:
            长度为 6 的关节角列表，单位为度（°）。

        Raises:
            RuntimeError: 未先调用 :meth:`connect` 建立连接。
        """
        self._ensure_connected()

        # 切换到物理单位模式，使下方读取到的 positions 按角度（°）解释
        await self._set_unit_mode(physical=True)

        # 读取电机状态并提取 6 个关节的当前位置
        status = await self.client.get_motor_status(self.slave_id)
        return list(status.positions)


# ---------------------------------------------------------------------------
# 使用示例
# ---------------------------------------------------------------------------

async def _demo() -> None:
    """演示 Brainco_Hand 的两个控制函数。"""
    Left_hand = Brainco_Hand(port="/dev/ttyUSB2", slave_id=0x7e)
    Right_hand = Brainco_Hand(port="/dev/ttyUSB1", slave_id=0x7f)
    await Left_hand.connect()
    await Right_hand.connect()

    print("--> 动作 1：按关节角控制 (部分弯曲，单位 °)")
    await Left_hand.set_hand_angles([30.0, 30.0, 45.0, 45.0, 45.0, 45.0])
    await Right_hand.set_hand_angles([30.0, 30.0, 45.0, 45.0, 45.0, 45.0])
    await asyncio.sleep(2.0)

    print("--> 动作 2：完全张开 (归一化全 0)")
    await Left_hand.set_hand_normalized([0, 0, 0, 0, 0, 0])
    await Right_hand.set_hand_normalized([0, 0, 0, 0, 0, 0])
    await asyncio.sleep(2.0)

    print("--> 动作 3：4 指较为闭合、拇指仍保持张开 (逐指独立)")
    await Left_hand.set_hand_normalized([0, 0, 800, 800, 800, 800])
    await Right_hand.set_hand_normalized([0, 0, 800, 800, 800, 800])
    await asyncio.sleep(2.0)

    print("--> 动作 4：完全张开")
    await Left_hand.set_hand_normalized([0, 0, 0, 0, 0, 0])
    await Right_hand.set_hand_normalized([0, 0, 0, 0, 0, 0])
    await asyncio.sleep(2.0)

    print("--> 读取当前关节角")
    q_left = await Left_hand.get_actual_q()
    q_right = await Right_hand.get_actual_q()
    print(f"    Left  q: {q_left}")
    print(f"    Right q: {q_right}")

    print("--> 演示结束，断开连接")
    await Left_hand.disconnect()
    await Right_hand.disconnect()


if __name__ == "__main__":
    asyncio.run(_demo())
