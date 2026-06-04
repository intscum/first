# G1 Control — Jetson Conda 环境部署指南

> 适用：JetPack 5.1.1 / L4T R35.3.1 / CUDA 11.4，无 Docker，纯 conda 环境

---

## 目录

1. [整体流程](#1-整体流程)
2. [安装 Miniforge](#2-安装-miniforge)
3. [安装系统依赖](#3-安装系统依赖)
4. [克隆项目](#4-克隆项目)
5. [创建 Conda 环境](#5-创建-conda-环境)
6. [编译 CycloneDDS](#6-编译-cyclonedds)
7. [安装 Python 依赖](#7-安装-python-依赖)
8. [安装 3rdparty 包](#8-安装-3rdparty-包)
9. [安装 g1_control](#9-安装-g1_control)
10. [环境变量配置](#10-环境变量配置)
11. [验证环境](#11-验证环境)
12. [运行程序](#12-运行程序)
13. [一键脚本](#13-一键脚本)
14. [常见问题](#14-常见问题)

---

## 1. 整体流程

```
安装 Miniforge (ARM64)
    │
    ▼
安装系统依赖 (cmake, build-essential, libeigen3...)
    │
    ▼
git clone --recurse-submodules
    │
    ▼
conda create -n g1_control python=3.11
    │
    ▼
编译 CycloneDDS (C++ → ARM64 动态库)
    │
    ▼
pip install 所有 Python 依赖 + 3rdparty 包
    │
    ▼
pip install -e g1_control
    │
    ▼
配置环境变量 → 运行
```

> 与 Docker 方案相比：不需要编译 Python 3.11、不需要处理容器权限、调试更方便、迭代更快。

---

## 2. 安装 Miniforge

Jetson 是 ARM64 架构，用 **Miniforge**（conda-forge 的轻量发行版，原生支持 aarch64）。

```bash
# 下载 Miniforge for aarch64
cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh

# 安装
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3

# 初始化
~/miniforge3/bin/conda init bash

# 重新加载 shell
source ~/.bashrc

# 验证
conda --version
# 预期: conda 24.x.x

# 确认架构
python -c "import platform; print(platform.machine())"
# 预期: aarch64
```

---

## 3. 安装系统依赖

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    ninja-build \
    pkg-config \
    libeigen3-dev \
    libopencv-dev \
    libusb-1.0-0-dev \
    libglfw3-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libyaml-cpp-dev \
    libopenblas-dev \
    liblapack-dev \
    liburdfdom-dev \
    liboctomap-dev \
    libassimp-dev \
    libssl-dev \
    libbz2-dev \
    libffi-dev \
    libreadline-dev \
    libsqlite3-dev \
    libgdbm-dev \
    liblzma-dev \
    zlib1g-dev \
    tmux \
    vim \
    htop

sudo apt-get clean
```

---

## 4. 克隆项目

```bash
cd ~
git clone --recurse-submodules <your-repo-url> g1_control
cd g1_control

# 验证子模块已拉取
ls 3rdparty/cyclonedds/CMakeLists.txt     && echo "✅ cyclonedds"     || echo "❌ 缺失"
ls 3rdparty/unitree_sdk2_python/setup.py  && echo "✅ unitree_sdk2"   || echo "❌ 缺失"
ls 3rdparty/inspire_hand_ws/               && echo "✅ inspire_hand"    || echo "❌ 缺失"
ls 3rdparty/teleimager/                    && echo "✅ teleimager"      || echo "❌ 缺失"
ls 3rdparty/vla_infer/                     && echo "✅ vla_infer"       || echo "❌ 缺失"
```

---

## 5. 创建 Conda 环境

```bash
# 创建环境（Python 3.11）
conda create -y -n g1_control python=3.11

# 激活环境
conda activate g1_control

# 验证
python --version
# 预期: Python 3.11.x

which python
# 预期: ~/miniforge3/envs/g1_control/bin/python
```

---

## 6. 编译 CycloneDDS

> CycloneDDS 是宇树 DDS 通信的底层 C++ 库，**必须从源码编译**，没有 ARM64 预编译包。

```bash
# 确保在 g1_control conda 环境中
conda activate g1_control

cd ~/g1_control/3rdparty/cyclonedds
mkdir -p build && cd build

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DENABLE_SSL_SUPPORT=OFF \
    -DBUILD_EXAMPLES=OFF

cmake --build . --target install -- -j$(nproc)

# 验证
ls $CONDA_PREFIX/lib/libcyclonedds.so
# 预期: /home/xu_yun/miniforge3/envs/g1_control/lib/libcyclonedds.so
```

---

## 7. 安装 Python 依赖

### 7.1 基础科学计算包

conda-forge 对 ARM64 有完整的 numpy / scipy / opencv 支持：

```bash
conda activate g1_control

# 用 conda 安装（ARM64 原生包，比 pip 更可靠）
conda install -y -c conda-forge \
    numpy=1.26 \
    scipy=1.11 \
    opencv \
    pyyaml \
    liblapack

# 验证
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "import cv2; print('opencv', cv2.__version__)"
```

### 7.2 PyTorch（Jetson 专用 ARM64 wheel）

> JetPack 5.1.1 最高支持 PyTorch 2.0.0。没有 conda 包，必须用 NVIDIA 官方 ARM64 wheel。

```bash
conda activate g1_control

# 下载并安装
cd /tmp
wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl

# 虽然是 cp310 wheel，但在 Python 3.11 上兼容
pip install --force-reinstall torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl

# 验证
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
# 预期: PyTorch 2.0.0+..., CUDA: True

rm torch-*.whl
```

### 7.3 其余 Python 包

```bash
conda activate g1_control

pip install \
    loguru \
    loop-rate-limiters \
    meshcat \
    logging-mp

# Pinocchio — conda-forge 有 ARM64 版本
conda install -y -c conda-forge pinocchio

# 验证
python -c "import pinocchio; print('pinocchio OK')"
```

---

## 8. 安装 3rdparty 包

按 `install_deps.sh` 的顺序逐个安装：

```bash
conda activate g1_control
cd ~/g1_control

# === 8.1 unitree_sdk2_python ===
cd 3rdparty/unitree_sdk2_python
export CYCLONEDDS_HOME=$CONDA_PREFIX
pip install -e .
cd ../..

# 验证
python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('unitree_sdk2 OK')"

# === 8.2 inspire_hand_sdk ===
cd 3rdparty/inspire_hand_ws/inspire_hand_sdk
pip install -e .
cd ../../..

# === 8.3 teleimager ===
cd 3rdparty/teleimager
pip install -e .
cd ../..

# === 8.4 vla_infer + robot_comm ===
# ⚠️ 最大风险点：vla_infer 可能依赖 CUDA 12.x
cd 3rdparty/vla_infer
pip install -e . 2>&1 || echo "⚠ vla_infer 安装失败，见排错章节"
cd 3rdparty/robot_comm
pip install -e . 2>&1 || echo "⚠ robot_comm 安装失败"
cd ../../../..
```

---

## 9. 安装 g1_control

```bash
conda activate g1_control
cd ~/g1_control

pip install -e .

# 验证
python -c "from g1_control.arm import G1_29_ArmController; print('g1_control OK')"
```

---

## 10. 环境变量配置

创建 `~/g1_control/setup_env.sh`，每次启动前 `source` 一下：

```bash
# setup_env.sh — G1 Control 环境变量
# 用法: source ~/g1_control/setup_env.sh

# Conda 环境
conda activate g1_control

# CycloneDDS
export CYCLONEDDS_HOME=$CONDA_PREFIX
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Python 路径
export PYTHONPATH=~/g1_control/src:$PYTHONPATH

# CUDA（JetPack 5.1.1 默认路径）
export CUDA_HOME=/usr/local/cuda-11.4
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64:$LD_LIBRARY_PATH

# DDS 网络接口（根据实际情况修改网卡名）
# export CYCLONEDDS_URI="<CycloneDDS><Domain><General><NetworkInterfaceAddress>eth0</></></></>"

echo "✅ G1 Control 环境已就绪"
echo "   Python:  $(python --version)"
echo "   CUDA:    $(nvcc --version 2>/dev/null | grep release)"
echo "   Cyclone: ${CYCLONEDDS_HOME}"
```

写入 `~/.bashrc` 的快捷方式（可选）：

```bash
echo "alias g1env='source ~/g1_control/setup_env.sh'" >> ~/.bashrc
source ~/.bashrc
```

之后每次新开终端只需：
```bash
g1env
```

---

## 11. 验证环境

```bash
source ~/g1_control/setup_env.sh

# === 逐项检查 ===

echo "=== 1. Python ==="
python --version

echo "=== 2. CUDA ==="
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo "=== 3. 科学计算 ==="
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "import scipy; print('scipy', scipy.__version__)"
python -c "import cv2; print('opencv', cv2.__version__)"

echo "=== 4. CycloneDDS ==="
python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('OK')"

echo "=== 5. Pinocchio ==="
python -c "import pinocchio; print('pinocchio OK')"

echo "=== 6. g1_control ==="
python -c "from g1_control.arm import G1_29_ArmController; print('arm OK')"
python -c "from g1_control.robot_hand_inspire import Inspire_Controller_FTP; print('hand OK')"
python -c "from g1_control.hand_retargeting import HandRetargeting, HandType; print('retargeting OK')"

echo "=== 7. VLA Infer ==="
python -c "from vla_infer.rpc.client import VLAInferClient; print('vla_infer OK')" 2>&1

echo "=== 验证完成 ==="
```

---

## 12. 运行程序

### 12.1 确认与机器人的网络连接

```bash
# Jetson 必须通过网线与 Unitree G1 在同一子网
ping <机器人IP>

# 确认网卡名
ip link show | grep -E "eth|enp|end"

# 记下网卡名，后续 DDS 初始化要用
```

### 12.2 修改 DDS 网络接口

编辑 `script/run_g1.py`（或你实际使用的启动脚本），找到：

```python
ChannelFactoryInitialize(0, networkInterface="enp4s0")
```

把 `"enp4s0"` 改为 Jetson 的网卡名（如 `"eth0"` 或 `"end0"`）。

### 12.3 启动

```bash
source ~/g1_control/setup_env.sh
cd ~/g1_control

# 终端 1：手部驱动
python script/inspire_headless_driver.py &

# 终端 2：主控制程序
python script/run_g1.py --task_desc "test task"

# 或异步模式
python script/run_g1_async_v2.py
```

---

## 13. 一键脚本

创建 `~/g1_control/install_all.sh`，在新 Jetson 上一条命令完成所有步骤：

```bash
#!/bin/bash
# =========================================
# G1 Control — Jetson Conda 一键安装脚本
# 适用: JetPack 5.1.1 / CUDA 11.4 / ARM64
# =========================================
set -e

PROJECT_DIR=~/g1_control
CONDA_ENV=g1_control

echo "========================================"
echo " G1 Control — Conda 环境一键安装"
echo " JetPack 5.1.1 / CUDA 11.4"
echo "========================================"

# ---- 系统依赖 ----
echo "[1/8] 安装系统依赖..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential cmake git wget curl ninja-build pkg-config \
    libeigen3-dev libopencv-dev libusb-1.0-0-dev libglfw3-dev \
    libgl1-mesa-glx libglib2.0-0 libyaml-cpp-dev libopenblas-dev \
    liblapack-dev liburdfdom-dev liboctomap-dev libassimp-dev \
    libssl-dev libbz2-dev libffi-dev libreadline-dev zlib1g-dev
sudo apt-get clean

# ---- Conda 环境 ----
echo "[2/8] 创建 conda 环境..."
source ~/miniforge3/bin/activate
conda create -y -n ${CONDA_ENV} python=3.11
conda activate ${CONDA_ENV}

# ---- 基础 Python 包 ----
echo "[3/8] 安装基础 Python 包..."
conda install -y -c conda-forge numpy=1.26 scipy=1.11 opencv pyyaml
pip install loguru loop-rate-limiters meshcat logging-mp
conda install -y -c conda-forge pinocchio 2>/dev/null || echo "⚠ pinocchio skipped"

# ---- PyTorch (Jetson ARM64) ----
echo "[4/8] 安装 PyTorch..."
cd /tmp
wget -q https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
pip install --force-reinstall torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
rm torch-*.whl

# ---- CycloneDDS ----
echo "[5/8] 编译 CycloneDDS..."
cd ${PROJECT_DIR}/3rdparty/cyclonedds
mkdir -p build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DENABLE_SSL_SUPPORT=OFF \
    -DBUILD_EXAMPLES=OFF
cmake --build . --target install -- -j$(nproc)

# ---- 3rdparty ----
echo "[6/8] 安装 3rdparty 包..."
cd ${PROJECT_DIR}
export CYCLONEDDS_HOME=$CONDA_PREFIX

cd 3rdparty/unitree_sdk2_python && pip install -e . && cd ../..
cd 3rdparty/inspire_hand_ws/inspire_hand_sdk && pip install -e . && cd ../../..
cd 3rdparty/teleimager && pip install -e . && cd ../..
cd 3rdparty/vla_infer && pip install -e . 2>/dev/null || echo "⚠ vla_infer skipped" && cd ../..
cd 3rdparty/vla_infer/3rdparty/robot_comm && pip install -e . 2>/dev/null || echo "⚠ robot_comm skipped" && cd ../../../..

# ---- g1_control ----
echo "[7/8] 安装 g1_control..."
cd ${PROJECT_DIR}
pip install -e .

# ---- 环境变量 ----
echo "[8/8] 配置环境变量..."
cat > ${PROJECT_DIR}/setup_env.sh << 'SETUPEOF'
# G1 Control 环境变量
conda activate g1_control
export CYCLONEDDS_HOME=$CONDA_PREFIX
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/local/cuda-11.4/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=~/g1_control/src:$PYTHONPATH
export CUDA_HOME=/usr/local/cuda-11.4
echo "✅ G1 Control 环境已就绪"
SETUPEOF

chmod +x ${PROJECT_DIR}/setup_env.sh

echo ""
echo "========================================"
echo " ✅ 安装完成！"
echo ""
echo " 每次新开终端，先执行:"
echo "   source ~/g1_control/setup_env.sh"
echo ""
echo " 然后运行:"
echo "   python script/run_g1.py"
echo "========================================"
```

---

## 14. 常见问题

### 14.1 Miniforge 下载慢 / 失败

```bash
# 国内镜像
wget https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-aarch64.sh
```

### 14.2 conda 创建环境卡在 Solving environment

```bash
# 使用 libmamba 加速（Miniforge 默认已启用）
conda config --set solver libmamba

# 如果还是慢，先创建空环境再装包：
conda create -y -n g1_control python=3.11
conda activate g1_control
conda install -y -c conda-forge numpy scipy opencv  # 分开装
```

### 14.3 `pip install torch` 报 wheel 不兼容

```bash
# 确认是 ARM64 专用 wheel
# 不能 pip install torch（会去下载 x86 wheel）
# 必须手动下载 NVIDIA 官方 ARM64 wheel：
wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
pip install --force-reinstall torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
```

### 14.4 CycloneDDS 编译报错

```bash
# 缺少 Java / IDL 编译器
sudo apt-get install -y default-jdk
# 或在 cmake 时加 -DBUILD_IDLC=OFF 跳过 IDL 编译
cmake .. -DBUILD_IDLC=OFF ...
```

### 14.5 Pinocchio 安装失败

```bash
# conda-forge 的 ARM64 pinocchio 偶尔有依赖冲突
# 方案 1：从 robotpkg 装
sudo apt-get install -y robotpkg-pinocchio

# 方案 2：跳过（arm.py 不需要 Pinocchio，只有 arm_ik.py 需要）
```

### 14.6 VLA Infer 安装 / 导入失败

```bash
# 查看具体错误
python -c "from vla_infer.rpc.client import VLAInferClient" 2>&1

# 如果报 CUDA version mismatch:
# → 联系算法组要 CUDA 11.4 兼容的 vla_infer 分支

# 如果报 torch.compile 相关:
# → PyTorch 2.0 不支持 torch.compile，需要 vla_infer 降级
```

### 14.7 DDS 通信超时

```bash
# 确认网卡名
ip link show

# 在 run_g1.py 中修改：
# ChannelFactoryInitialize(0, networkInterface="eth0")  
# 把 "eth0" 换成实际网卡名

# 确认防火墙
sudo ufw disable
```

### 14.8 `libcyclonedds.so` 找不到

```bash
# 确认编译成功
ls $CONDA_PREFIX/lib/libcyclonedds.so

# 确保 LD_LIBRARY_PATH 包含 conda 的 lib 目录
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

---

## 附录：Conda vs Docker 对比

| 维度 | Conda 方案 | Docker 方案 |
|------|-----------|------------|
| Python 3.11 | conda 直接提供 ARM64 包 | 需从源码编译 (~15 min) |
| 环境隔离 | conda 环境 | 容器 |
| GPU 访问 | 原生无额外配置 | 需要 `--runtime=nvidia` |
| USB 设备 | 原生 | 需要 `--privileged` |
| 网络 | 原生 | 需要 `--network=host` |
| 调试 | `pdb` / `print` 直接可用 | 需进入容器 |
| 依赖版本 | conda-forge ARM64 生态较全 | pip 安装更灵活 |
| 部署复杂度 | ⭐⭐ | ⭐⭐⭐⭐ |
| 可复现性 | 中等（依赖系统库版本） | 高（Dockerfile 锁定一切） |
