# G1 Control Feature Pipeline v2 — Jetson 环境配置

> 项目：`g1_control-feature-pipeline-v2`  
> 设备：**NVIDIA Orin NX Developer Kit**（已确认）  
> JetPack 5.1.1 / R35.3.1 / CUDA 11.4 / ARM64  
> 工具链：**conda**（Python + pinocchio）+ **uv**（pip 包高速安装）

---

## 0. 分工说明

| 工具 | 负责 | 原因 |
|------|------|------|
| conda | Python 3.11、pinocchio | ARM64 原生包，不用编译 Python |
| uv | 所有 pip 包的安装 | 项目 `install_deps.sh` 就用 uv，比 pip 快 10-100 倍 |

---

## 1. 确认当前状态

```bash
cat /proc/device-tree/model
# → NVIDIA Orin NX Developer Kit  ← 你的实际输出

cat /etc/nv_tegra_release
# → R35 (release), REVISION: 3.1  →  JetPack 5.1.1  →  CUDA 11.4

nvcc --version
# 如果提示 command not found → 跳到步骤 2 修复

# 验证项目文件
PROJECT_DIR=~/g1_control-feature-pipeline-v2
ls $PROJECT_DIR/pyproject.toml
# → /home/xu_yun/g1_control-feature-pipeline-v2/pyproject.toml

ls $PROJECT_DIR/3rdparty/
# → cyclonedds  inspire_hand_ws  teleimager  unitree_sdk2_python  vla_infer
# 5 个子模块齐全 ✅
```

---

## 2. 修复 CUDA 路径（如果 nvcc --version 报 command not found）

JetPack 5.1.1 自带 CUDA 11.4，只是没加到 PATH：

```bash
# 确认 CUDA 存在
ls /usr/local/cuda-11.4/bin/nvcc
# 或
ls /usr/local/cuda/bin/nvcc

# 临时加到 PATH（后面 setup_env.sh 会固化）
export PATH=/usr/local/cuda-11.4/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64:$LD_LIBRARY_PATH
nvcc --version
# → Cuda compilation tools, release 11.4
```

如果 `/usr/local/cuda-11.4` 目录不存在，补装：

```bash
sudo apt-get update
sudo apt-get install -y cuda-toolkit-11-4
```

---

## 3. 装 Miniforge（ARM64 conda）

```bash
cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash
source ~/.bashrc
conda --version
```

---

## 4. 装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
uv --version
```

---

## 5. 装系统依赖（编译 CycloneDDS 用）

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential cmake git wget curl ninja-build pkg-config \
    libeigen3-dev libopencv-dev libusb-1.0-0-dev libglfw3-dev \
    libgl1-mesa-glx libglib2.0-0 libyaml-cpp-dev \
    libopenblas-dev liblapack-dev libssl-dev \
    tmux vim htop
sudo apt-get clean
```

---

## 6. 创建 conda 环境

```bash
conda create -y -n g1_control python=3.11
conda activate g1_control

python --version    # → Python 3.11.x
which python        # → ~/miniforge3/envs/g1_control/bin/python
```

---

## 7. 编译 CycloneDDS

```bash
conda activate g1_control
cd ~/g1_control-feature-pipeline-v2/3rdparty/cyclonedds

mkdir -p build && cd build

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DENABLE_SSL_SUPPORT=OFF \
    -DBUILD_EXAMPLES=OFF

cmake --build . --target install -- -j$(nproc)

# 验证
ls $CONDA_PREFIX/lib/libcyclonedds.so
```

---

## 8. 装 Python 依赖

### 8.1 pyproject.toml 声明的核心依赖

```bash
conda activate g1_control

# conda 装（ARM64 原生包，比 pip wheel 稳）
conda install -y -c conda-forge \
    numpy=1.26 \
    scipy=1.11 \
    opencv \
    pyyaml

# uv 装（pyproject.toml 里的其余项）
uv pip install loguru loop-rate-limiters logging-mp
```

### 8.2 pyproject.toml 漏写但源码实际 import 的包

> 以下包 `pyproject.toml` 没声明，但 `src/g1_control/` 下的文件直接引用了，必须手动装。

```bash
conda activate g1_control

uv pip install meshcat        # arm_ik.py — 3D 可视化
uv pip install matplotlib     # weighted_moving_filter.py — 画图
uv pip install casadi         # arm_ik.py — 符号计算后端
conda install -y -c conda-forge pinocchio  # arm_ik.py / gravity_feedforward.py
uv pip install dex_retargeting   # hand_retargeting.py — 手部重定向核心
uv pip install eclipse-zenoh     # realsense_sub.py — 相机数据通信
```

### 8.3 PyTorch（Jetson 专用 ARM64 wheel，不能用 pip 默认源）

```bash
conda activate g1_control

cd /tmp
conda install pytorch torchvision torchaudio cpuonly -c conda-forge
uv pip install --force-reinstall torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
rm torch-*.whl

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# → 2.0.0+..., True
```

---

## 9. 装 3rdparty 子模块

```bash
conda activate g1_control
cd ~/g1_control-feature-pipeline-v2
export CYCLONEDDS_HOME=$CONDA_PREFIX

# 9.1 unitree_sdk2_python — DDS 通信层
cd 3rdparty/unitree_sdk2_python && uv pip install -e . && cd ../..
python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('✅ unitree_sdk2')"

# 9.2 inspire_hand_sdk — Inspire 灵巧手驱动
cd 3rdparty/inspire_hand_ws/inspire_hand_sdk && uv pip install -e . && cd ../../..
python -c "import inspire_sdkpy; print('✅ inspire_sdkpy')"

# 9.3 teleimager — 相机图像客户端
cd 3rdparty/teleimager && uv pip install -e . && cd ../..
python -c "from teleimager.image_client import ImageClient; print('✅ teleimager')"

# 9.4 vla_infer + robot_comm（可能因 CUDA 版本不兼容而失败，不影响手臂/手部/相机）
cd 3rdparty/vla_infer && uv pip install -e . 2>&1 || echo "⚠ vla_infer 失败，跳过" && cd ../..
cd 3rdparty/vla_infer/3rdparty/robot_comm && uv pip install -e . 2>&1 || echo "⚠ robot_comm 失败，跳过" && cd ../../../..
```

---

## 10. 修 import bug + 装 g1_control 本体

`robot_hand_brainco.py` 第 5 行还在引用旧项目路径 `teleop.robot_control.hand_retargeting`，必须先修再装：

```bash
conda activate g1_control
cd ~/g1_control-feature-pipeline-v2

# 修复
sed -i 's/from teleop.robot_control.hand_retargeting/from g1_control.hand_retargeting/' \
    src/g1_control/robot_hand_brainco.py

# 确认
grep "hand_retargeting" src/g1_control/robot_hand_brainco.py | head -1
# → from g1_control.hand_retargeting import HandRetargeting, HandType

# 安装
uv pip install -e .
python -c "from g1_control.arm import G1_29_ArmController; print('✅ g1_control')"
```

---

## 11. 环境变量

创建 `~/g1_control-feature-pipeline-v2/setup_env.sh`：

```bash
cat > ~/g1_control-feature-pipeline-v2/setup_env.sh << 'EOF'
#!/bin/bash
# G1 Control Feature Pipeline v2 — 环境激活脚本

conda activate g1_control

export CUDA_HOME=/usr/local/cuda-11.4
export PATH=/usr/local/cuda-11.4/bin:$PATH
export CYCLONEDDS_HOME=$CONDA_PREFIX
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda-11.4/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=~/g1_control-feature-pipeline-v2/src:$PYTHONPATH

echo "=========================================="
echo " G1 Control 环境已就绪"
echo " Python : $(python --version)"
echo " CUDA   : $(nvcc --version 2>/dev/null | grep release)"
echo " Cyclone: ${CYCLONEDDS_HOME}"
echo "=========================================="
EOF

chmod +x ~/g1_control-feature-pipeline-v2/setup_env.sh
```

之后每次新开终端：

```bash
source ~/g1_control-feature-pipeline-v2/setup_env.sh
```

---

## 12. 逐项验证

```bash
source ~/g1_control-feature-pipeline-v2/setup_env.sh

echo "1. Python" && python --version
echo "2. CUDA" && python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
echo "3. numpy" && python -c "import numpy; print('✅', numpy.__version__)"
echo "4. opencv" && python -c "import cv2; print('✅', cv2.__version__)"
echo "5. pinocchio" && python -c "import pinocchio; print('✅')"
echo "6. dex_retargeting" && python -c "from dex_retargeting import RetargetingConfig; print('✅')"
echo "7. CycloneDDS" && python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('✅')"
echo "8. inspire_hand" && python -c "import inspire_sdkpy; print('✅')"
echo "9. g1_control" && python -c "from g1_control.arm import G1_29_ArmController; print('✅')"
echo "10. hand_retargeting" && python -c "from g1_control.hand_retargeting import HandRetargeting, HandType; print('✅')"
echo "11. VLA" && python -c "from vla_infer.rpc.client import VLAInferClient; print('✅')" 2>&1
echo "=== 验证完成 ==="
```

---

## 13. 运行

```bash
source ~/g1_control-feature-pipeline-v2/setup_env.sh
cd ~/g1_control-feature-pipeline-v2

# 确认与机器人网络通
ping <机器人IP>

# 确认网卡名（DDS 通信用）
ip link show | grep -E "eth|enp|end"

# 修改 script/run_g1.py 第 222 行附近：
# ChannelFactoryInitialize(0, networkInterface="eth0")  ← 把网卡名改成你的

# 终端 1：手部驱动
python script/inspire_headless_driver.py &

# 终端 2：主控制程序
python script/run_g1_async_v2.py
```

---

## 14. 依赖总表

### 来自 pyproject.toml

| 包 | 用途 | 来源 |
|---|------|------|
| numpy | 数值计算 | conda-forge |
| scipy | 科学计算（CubicSpline） | conda-forge |
| opencv-python | 图像处理 | conda-forge |
| loguru | 日志 | uv pip |
| loop-rate-limiters | 控制频率 | uv pip |
| logging-mp | 多进程日志 | uv pip |

### pyproject.toml 漏写，源码实际 import 的

| 包 | 用到它的文件 | 来源 |
|---|------------|------|
| meshcat | arm_ik.py | uv pip |
| matplotlib | weighted_moving_filter.py | uv pip |
| casadi | arm_ik.py | uv pip |
| pinocchio | arm_ik.py, gravity_feedforward.py | conda-forge |
| dex_retargeting | hand_retargeting.py | uv pip |
| eclipse-zenoh | realsense_sub.py | uv pip |
| torch | vla_infer | NVIDIA ARM64 wheel |

### 3rdparty 子模块

| 模块 | 提供 |
|------|------|
| unitree_sdk2_python | `unitree_sdk2py` — DDS 通信 |
| inspire_hand_ws | `inspire_sdkpy` — Inspire 手驱动 |
| teleimager | `teleimager` — 相机客户端 |
| vla_infer | `vla_infer` — VLA 推理 |
| cyclonedds | `libcyclonedds.so` — DDS 底层 C++ 库 |

---

## 15. Cheat Sheet

```bash
# 激活环境
source ~/g1_control-feature-pipeline-v2/setup_env.sh

# 改代码后刷新
cd ~/g1_control-feature-pipeline-v2 && uv pip install -e .

# 查看 conda 环境
conda env list

# 推倒重来
conda env remove -n g1_control
```

---

## 16. FAQ

### Q1: nvcc --version 报 command not found

CUDA 11.4 已随 JetPack 安装，只是没加 PATH。步骤 2 已处理，`setup_env.sh` 中已固化。

### Q2: vla_infer 安装 / 导入失败

vla_infer 是内部仓库，可能依赖 CUDA 12.x + PyTorch 2.5+。Jetson 上是 CUDA 11.4 + PyTorch 2.0：

```bash
python -c "from vla_infer.rpc.client import VLAInferClient" 2>&1
# CUDA version mismatch → 联系算法组要 JetPack 5.x 兼容分支
# torch.compile 报错 → PyTorch 2.0 不支持
```

**手臂、手部、相机不受影响**，可独立运行。

### Q3: PyTorch wheel 不兼容

```bash
# 不能用 uv pip install torch（拉到 x86 wheel）
# 必须手动下载 NVIDIA ARM64 专用 wheel：
wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
uv pip install --force-reinstall torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
```

### Q4: CycloneDDS 编译 OOM

```bash
cmake --build . --target install -- -j2  # 减并行度
```

### Q5: `robot_hand_brainco.py` import 报错

步骤 10 用 `sed` 修了第 5 行 `teleop.robot_control.hand_retargeting` → `g1_control.hand_retargeting`。其他行报错按行号排查。

### Q6: Brainco SDK (`common_imports`) 找不到

`brainco_hand.py` 依赖 Brainco 官方 SDK (`bc_stark_sdk`)，需从 Brainco 官方获取，不在本项目子模块中。不用 Brainco 手（用 Inspire 或 Unitree 手）则不受影响。
