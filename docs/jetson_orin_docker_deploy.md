# G1 Control — Jetson Docker 部署指南

> **选方案先看这里**：本项目提供两种 Jetson 部署方式：
> - 🐳 **Docker 部署**（本文档）— 容器化，环境完全隔离，可复现
> - 🐍 **Conda 部署**（[jetson_conda_deploy.md](jetson_conda_deploy.md)）— 直接在宿主机跑，更轻量，调试更方便
>
> **建议**：新手或快速调试 → Conda；生产环境或多机部署 → Docker

## 目录

1. [前置准备](#1-前置准备)
2. [项目结构概览](#2-项目结构概览)
3. [Dockerfile 编写](#3-dockerfile-编写)
4. [构建镜像](#4-构建镜像)
5. [方案 B —— 完整执行流程](#5-方案-b--完整执行流程从头到尾)
6. [参数说明](#6-参数说明)
7. [启动控制程序](#7-启动控制程序)
8. [常见问题排错](#8-常见问题排错)
9. [附录](#9-附录)

---

## 1. 前置准备

### 1.1 CUDA 版本说明（重要）

Jetson 的 CUDA 由 **JetPack / L4T** 统一提供，**不能像 x86 PC 那样独立安装**。版本严格绑定：

#### JetPack ↔ L4T ↔ CUDA 完整对照

| JetPack | L4T | CUDA | cuDNN | 适用硬件 | 状态 |
|---------|-----|------|-------|---------|------|
| JetPack 5.1.1 | R35.3.1 | **CUDA 11.4** | 8.6 | Xavier NX / AGX Orin | ⚠️ 旧但可用 |
| JetPack 5.1.2 | R35.4.1 | CUDA 11.4 | 8.6 | Xavier NX / AGX Orin | 旧版 |
| JetPack 6.0 | R36.3.0 | CUDA 12.2 | 8.9 | Orin NX / AGX Orin | 旧版 |
| **JetPack 6.1** | **R36.4.0** | **CUDA 12.4** | **9.x** | **Orin NX / AGX Orin** | **推荐** |

> 本项目 x86 版本使用 CUDA 12.6。JetPack 6.1 的 CUDA 12.4 与之 API 兼容。
> JetPack 5.x 的 CUDA 11.4 **差距较大**，VLA 推理等组件可能不兼容。

#### 你的设备当前状态

```
# R35 (release), REVISION: 3.1 → JetPack 5.1.1 → CUDA 11.4
# BOARD: t186ref → Xavier 系列芯片
```

#### 两条路可选

| 方案 | 做法 | CUDA | 风险 |
|------|------|------|------|
| **A: 升级 JetPack 6.1**（推荐） | 用 SDK Manager 刷 L4T R36.4.0 | 12.4 | 需要备份数据，刷机约 30 分钟 |
| **B: 沿用现有 JetPack 5.1.1** | 不刷机，降低 PyTorch 等版本 | 11.4 | VLA 推理可能 CUDA 版本不兼容，需逐一降级依赖 |

> **建议走方案 A**。你的 `BOARD: t186ref` 如果是 AGX Orin（确认：`cat /proc/device-tree/model`），完全支持 JetPack 6.1。如果是 Xavier NX，最高只能到 JetPack 5.1.2（CUDA 11.4），此时只能用方案 B。

**刷写 JetPack 6.1**（方案 A）：
- NVIDIA SDK Manager：[https://developer.nvidia.com/sdk-manager](https://developer.nvidia.com/sdk-manager)
- 或直接刷写 L4T R36.4.0 镜像

### 1.2 环境检查

在 Jetson 上执行以下命令，确认基础环境：

```bash
# 确认硬件型号
cat /proc/device-tree/model

# 确认 JetPack / L4T 版本
cat /etc/nv_tegra_release
dpkg-query --show nvidia-l4t-core

# 确认 CUDA 版本
nvcc --version

# 确认 Docker 已安装 + NVIDIA Container Runtime
docker --version
nvidia-container-cli --version

# 确认网络接口名称 (后续 DDS 通信要用)
ip link show
```

### 1.2 Docker 运行时配置

确保 `/etc/docker/daemon.json` 包含 NVIDIA runtime：

```json
{
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    },
    "default-runtime": "nvidia"
}
```

```bash
sudo systemctl restart docker
docker run --rm --runtime=nvidia nvcr.io/nvidia/l4t-base:r36.4.0 nvidia-smi
```

### 1.3 克隆项目（含子模块）

```bash
cd ~
git clone --recurse-submodules <your-repo-url> g1_control
cd g1_control
git submodule update --init --recursive
```

---

## 2. 项目结构概览

```
g1_control/
├── 3rdparty/                    # Git 子模块 — 核心依赖
│   ├── cyclonedds/              # Eclipse CycloneDDS (C++ 编译)
│   ├── unitree_sdk2_python/     # 宇树 DDS Python SDK
│   ├── inspire_hand_ws/         # Inspire 灵巧手 SDK
│   ├── teleimager/              # 相机图像传输
│   └── vla_infer/               # VLA 推理管线 + robot_comm
├── assets/                      # URDF / 模型 / 配置文件
│   ├── g1/                      # G1 机器人 URDF
│   └── unitree_hand/            # Unitree 灵巧手 URDF
├── config/
│   ├── g1.yaml                  # G1 配置 (机器人类型, 初始位姿)
│   └── g1d.yaml                 # G1D 配置
├── docker/
│   ├── Dockerfile.x86           # 已有 x86 参考
│   └── build_x86.sh
├── model_deploy/                # 模型部署 / 缓存文件
├── script/                      # 启动脚本
│   ├── run_g1.py                # 同步控制主程序
│   ├── run_g1_async_v2.py       # 异步控制主程序
│   ├── install_deps.sh          # 依赖安装脚本
│   └── inspire_headless_driver.py
├── src/g1_control/              # Python 包
│   ├── arm.py                   # G1 机械臂控制
│   ├── robot_hand_brainco.py    # Brainco 灵巧手 (DDS 控制)
│   ├── robot_hand_inspire.py    # Inspire 灵巧手 (FTP 控制)
│   ├── robot_hand_unitree.py    # Unitree 灵巧手 (DDS 控制)
│   ├── brainco_hand.py          # Brainco 手 SDK 封装
│   ├── hand_retargeting.py      # 手部重定向
│   ├── realsense_sub.py         # RealSense 相机
│   ├── camera/                  # Unitree 相机
│   └── utils.py
├── test/                        # 测试脚本
├── pyproject.toml               # Python 项目配置
└── start_docker.sh              # x86 Docker 启动脚本 (参考)
```

### 核心依赖关系

```
应用层:  run_g1.py / run_g1_async_v2.py
         ├── g1_control.arm          (机械臂)
         ├── g1_control.robot_hand_* (灵巧手)
         ├── g1_control.realsense_sub (相机)
         └── vla_infer               (VLA 推理)
              └── robot_comm

通信层:  unitree_sdk2_python
         └── cyclonedds (C++ 动态库)

硬件层:  Unitree G1 机器人 + 灵巧手 + RealSense 相机
```

---

## 3. Dockerfile 编写

### 3.1 关键差异：x86 vs Jetson

| 项目 | x86 | Jetson (方案 A: JetPack 6.1) | Jetson (方案 B: JetPack 5.1.1) |
|------|-----|------------------------------|--------------------------------|
| 基础镜像 | `ubuntu24.04 + CUDA 12.6` | `nvcr.io/nvidia/l4t-base:r36.4.0` | `nvcr.io/nvidia/l4t-base:r35.3.1` |
| 架构 | amd64 | aarch64 | aarch64 |
| CUDA | 12.6 (手动装) | 12.4 (JetPack 自带) | **11.4** (JetPack 自带) |
| Ubuntu | 24.04 | 22.04 | 20.04 |
| Python | 3.11 | 3.10 (需手动升到 3.11) | 3.8 (需手动升到 3.11) |
| CycloneDDS | x86 编译 | ARM64 本地编译 | ARM64 本地编译 |
| 兼容性 | ✅ 基准线 | ✅ 推荐 | ⚠️ VLA 推理可能不兼容 |

### 3.2 推荐 Dockerfile (Jetson Orin)

创建文件 `docker/Dockerfile.jetson`：

```dockerfile
# ============================================================
# G1 Control — Jetson Orin (ARM64) Dockerfile
# 基于 NVIDIA L4T (Linux for Tegra) 镜像
# ============================================================

ARG L4T_VERSION=r36.4.0
FROM nvcr.io/nvidia/l4t-base:${L4T_VERSION}

# ------
# 环境变量
# ------
ENV DEBIAN_FRONTEND=noninteractive
ENV HOME=/root
ENV SOFTWARE_DIR=${HOME}/software
ENV PROJECT_DIR=/workspace/g1_control
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV PYTHONUNBUFFERED=1

# ------
# 基础系统依赖
# ------
RUN apt-get update && apt-get install -y --no-install-recommends \
    # 编译工具链
    build-essential \
    cmake \
    git \
    wget \
    curl \
    ninja-build \
    pkg-config \
    # Python
    python3-pip \
    python3-dev \
    python3-venv \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    # 数学 / 线性代数
    libeigen3-dev \
    liburdfdom-dev \
    liboctomap-dev \
    libassimp-dev \
    # 图像 / 相机
    libopencv-dev \
    libusb-1.0-0-dev \
    libglfw3-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    # 网络 / 序列化
    libyaml-cpp-dev \
    protobuf-compiler \
    libprotobuf-dev \
    # 工具
    zsh \
    tmux \
    vim \
    htop \
    locales \
    # 清理
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ------
# Locale
# ------
RUN locale-gen en_US.UTF-8

# ------
# 设置 Python 3.11 为默认
# ------
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && python -m pip install --upgrade pip setuptools wheel

# ------
# 安装 uv (快速 Python 包管理)
# ------
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc \
    && echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
ENV PATH="${HOME}/.local/bin:${PATH}"

# ------
# Python 核心依赖
# ------
RUN uv pip install --system \
    numpy \
    scipy \
    loguru \
    opencv-python \
    loop-rate-limiters \
    meshcat \
    pyyaml \
    logging-mp

# ------
# Pinocchio (机器人动力学) — Jetson 上没有 conda，从源码或 pip 安装
# ------
# 方案 A: 如果有 ARM64 wheel
RUN uv pip install --system pin

# 方案 B: 如果方案 A 失败，用 apt 安装
# RUN apt-get update && apt-get install -y robotpkg-pinocchio

# ------
# RealSense SDK (librealsense2)
# ------
RUN cd ${SOFTWARE_DIR} && \
    git clone --depth 1 --branch v2.55.1 https://github.com/IntelRealSense/librealsense.git && \
    cd librealsense && \
    mkdir build && cd build && \
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_GRAPHICAL_EXAMPLES=OFF \
        -DBUILD_PYTHON_BINDINGS=ON \
        -DPYTHON_EXECUTABLE=$(which python) \
        -DFORCE_RSUSB_BACKEND=ON \
        -DBUILD_WITH_CUDA=OFF && \
    make -j$(nproc) && make install && \
    ldconfig

# ------
# CycloneDDS (DDS 通信中间件 — 必须从源码编译)
# ------
# 注: 此步骤在构建时完成，避免每次启动容器都编译
COPY 3rdparty/cyclonedds ${SOFTWARE_DIR}/cyclonedds
RUN cd ${SOFTWARE_DIR}/cyclonedds && \
    mkdir -p build && cd build && \
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DENABLE_SSL_SUPPORT=OFF \
        -DBUILD_EXAMPLES=OFF && \
    cmake --build . --target install -- -j$(nproc) && \
    ldconfig

# ------
# Unitree SDK2 Python (宇树 DDS Python SDK)
# ------
COPY 3rdparty/unitree_sdk2_python ${SOFTWARE_DIR}/unitree_sdk2_python
RUN cd ${SOFTWARE_DIR}/unitree_sdk2_python && \
    CYCLONEDDS_HOME=/usr/local uv pip install --system -e .

# ------
# Inspire Hand SDK
# ------
COPY 3rdparty/inspire_hand_ws ${SOFTWARE_DIR}/inspire_hand_ws
RUN cd ${SOFTWARE_DIR}/inspire_hand_ws/inspire_hand_sdk && \
    uv pip install --system -e .

# ------
# Teleimager (相机图像传输)
# ------
COPY 3rdparty/teleimager ${SOFTWARE_DIR}/teleimager
RUN cd ${SOFTWARE_DIR}/teleimager && \
    uv pip install --system -e .

# ------
# VLA Infer + Robot Comm
# ------
COPY 3rdparty/vla_infer ${SOFTWARE_DIR}/vla_infer
RUN cd ${SOFTWARE_DIR}/vla_infer && \
    uv pip install --system -e . && \
    cd ${SOFTWARE_DIR}/vla_infer/3rdparty/robot_comm && \
    uv pip install --system -e .

# ------
# 安装 g1_control 本体
# ------
COPY . ${PROJECT_DIR}
RUN cd ${PROJECT_DIR} && uv pip install --system -e .

# ------
# 清理
# ------
RUN rm -rf /var/lib/apt/lists/* /tmp/*

# ------
# 环境变量 (运行时)
# ------
ENV CYCLONEDDS_HOME=/usr/local
ENV LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH}
ENV PYTHONPATH=${PROJECT_DIR}/src:${PYTHONPATH}

WORKDIR ${PROJECT_DIR}
CMD ["/bin/bash"]
```

### 3.3 方案 B 专用 Dockerfile（JetPack 5.1.1 + CUDA 11.4）

> ⚠️ 方案 B 存在以下限制，请先确认可接受：
> - PyTorch 最高只能用 **2.0.0**（NVIDIA 官方对 JetPack 5.x 的最后支持）
> - Python 3.11 需从源码编译（L4T R35 自带 Python 3.8）
> - Pinocchio 无 ARM64 pip wheel，需从 apt 安装旧版或放弃
> - VLA 推理如依赖 CUDA 12.x 特性（FlashAttention 2+），**无法运行**

创建 `docker/Dockerfile.jetson-r35`：

```dockerfile
# ============================================================
# G1 Control — Jetson (方案 B) Dockerfile
# JetPack 5.1.1 / L4T R35.3.1 / CUDA 11.4
# ============================================================

ARG L4T_VERSION=r35.3.1
FROM nvcr.io/nvidia/l4t-base:${L4T_VERSION}

ENV DEBIAN_FRONTEND=noninteractive
ENV HOME=/root
ENV SOFTWARE_DIR=${HOME}/software
ENV PROJECT_DIR=/workspace/g1_control
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV PYTHONUNBUFFERED=1

# ============================================================
# 阶段 1：系统依赖 + Python 3.11 源码编译
# ============================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    # --- 编译工具链 ---
    build-essential cmake git wget curl ninja-build pkg-config \
    autoconf automake libtool \
    # --- Python 3.11 编译依赖 ---
    libssl-dev libbz2-dev libffi-dev libreadline-dev \
    libsqlite3-dev libgdbm-dev liblzma-dev tk-dev \
    zlib1g-dev libncurses5-dev libncursesw5-dev \
    uuid-dev libexpat1-dev libmpdec-dev \
    # --- 数学 / 线性代数 ---
    libeigen3-dev liburdfdom-dev liboctomap-dev libassimp-dev \
    # --- 图像 / 相机 ---
    libopencv-dev libusb-1.0-0-dev libglfw3-dev \
    libgl1-mesa-glx libglib2.0-0 \
    # --- 网络 / 序列化 ---
    libyaml-cpp-dev protobuf-compiler libprotobuf-dev \
    # --- 工具 ---
    zsh tmux vim htop locales ca-certificates \
    libopenblas-dev liblapack-dev \
    # --- 清理 ---
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US.UTF-8

# ============================================================
# 阶段 2：编译安装 Python 3.11
# ============================================================
# L4T R35.3.1 自带 Python 3.8，项目要求 >= 3.11，必须从源码编译

RUN PYTHON_VERSION=3.11.11 && \
    cd /tmp && \
    wget -q https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz && \
    tar -xzf Python-${PYTHON_VERSION}.tgz && \
    cd Python-${PYTHON_VERSION} && \
    ./configure \
        --prefix=/usr/local \
        --enable-optimizations \
        --enable-shared \
        --with-system-ffi \
        --with-ensurepip=install \
        LDFLAGS="-Wl,-rpath /usr/local/lib" && \
    make -j$(nproc) && make altinstall && \
    cd /tmp && rm -rf Python-${PYTHON_VERSION}*

# 设置 python3.11 为默认
RUN update-alternatives --install /usr/bin/python python /usr/local/bin/python3.11 100 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/local/bin/python3.11 100 && \
    python -m pip install --upgrade pip setuptools wheel

# ============================================================
# 阶段 3：安装 uv
# ============================================================

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="${HOME}/.local/bin:${PATH}"

# ============================================================
# 阶段 4：安装 PyTorch（JetPack 5.1.1 专用 ARM64 wheel）
# ============================================================
# NVIDIA 官方对 JetPack 5.1.1 提供 PyTorch 2.0.0
# 下载地址: https://developer.download.nvidia.com/compute/redist/jp/

RUN cd /tmp && \
    wget -q https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl && \
    # 虽然是 cp310 命名，但在 Python 3.11 上通常兼容
    uv pip install --system torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl && \
    rm torch-*.whl

# 验证
RUN python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

# ============================================================
# 阶段 5：Python 核心依赖（CUDA 11.4 兼容版本）
# ============================================================

RUN uv pip install --system \
    numpy==1.26.4 \
    scipy==1.11.4 \
    loguru \
    "opencv-python<4.10" \
    loop-rate-limiters \
    meshcat \
    pyyaml \
    logging-mp

# ============================================================
# 阶段 6：CycloneDDS（ARM64 本地编译）
# ============================================================

COPY 3rdparty/cyclonedds ${SOFTWARE_DIR}/cyclonedds
RUN cd ${SOFTWARE_DIR}/cyclonedds && \
    mkdir -p build && cd build && \
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DENABLE_SSL_SUPPORT=OFF \
        -DBUILD_EXAMPLES=OFF && \
    cmake --build . --target install -- -j$(nproc) && \
    ldconfig

# ============================================================
# 阶段 7：Unitree SDK2 Python
# ============================================================

COPY 3rdparty/unitree_sdk2_python ${SOFTWARE_DIR}/unitree_sdk2_python
RUN cd ${SOFTWARE_DIR}/unitree_sdk2_python && \
    CYCLONEDDS_HOME=/usr/local uv pip install --system -e .

# ============================================================
# 阶段 8：Inspire Hand SDK
# ============================================================

COPY 3rdparty/inspire_hand_ws ${SOFTWARE_DIR}/inspire_hand_ws
RUN cd ${SOFTWARE_DIR}/inspire_hand_ws/inspire_hand_sdk && \
    uv pip install --system -e .

# ============================================================
# 阶段 9：Teleimager
# ============================================================

COPY 3rdparty/teleimager ${SOFTWARE_DIR}/teleimager
RUN cd ${SOFTWARE_DIR}/teleimager && \
    uv pip install --system -e .

# ============================================================
# 阶段 10：VLA Infer + Robot Comm
# ============================================================
# ⚠️ 如果 vla_infer 依赖 CUDA 12.x 特性，此步会失败
#    此时需要联系算法组确认是否有 JetPack 5.x 兼容分支

COPY 3rdparty/vla_infer ${SOFTWARE_DIR}/vla_infer
RUN cd ${SOFTWARE_DIR}/vla_infer && \
    uv pip install --system -e . || echo "WARNING: vla_infer install failed, check compatibility" && \
    cd ${SOFTWARE_DIR}/vla_infer/3rdparty/robot_comm && \
    uv pip install --system -e . || echo "WARNING: robot_comm install failed"

# ============================================================
# 阶段 11：Pinocchio（从 apt 安装，ARM64 不可用则跳过）
# ============================================================

RUN apt-get update && \
    apt-get install -y robotpkg-pinocchio 2>/dev/null || \
    echo "WARNING: pinocchio not available via apt for ARM64, some features may not work" && \
    apt-get clean

# ============================================================
# 阶段 12：安装 g1_control 本体
# ============================================================

COPY . ${PROJECT_DIR}
RUN cd ${PROJECT_DIR} && uv pip install --system -e .

# ============================================================
# 清理 + 环境变量
# ============================================================

RUN rm -rf /var/lib/apt/lists/* /tmp/*

ENV CYCLONEDDS_HOME=/usr/local
ENV LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH}
ENV PYTHONPATH=${PROJECT_DIR}/src:${PYTHONPATH}
ENV CUDA_HOME=/usr/local/cuda-11.4

WORKDIR ${PROJECT_DIR}
CMD ["/bin/bash"]
```

### 3.4 方案 B 关键版本对照

| 组件 | x86 版本 | 方案 B 版本 | 降级风险 |
|------|---------|------------|---------|
| CUDA | 12.6 | **11.4** | 🔴 大 |
| PyTorch | 2.5+ (cu126) | **2.0.0** (NVIDIA ARM64) | 🔴 大 |
| Python | 3.11 | **3.11.11** (源码编译) | 🟢 无 |
| numpy | latest | **1.26.4** (最后支持 CUDA 11.x) | 🟡 中 |
| opencv | latest | **<4.10** | 🟢 无 |
| pinocchio | conda-forge | **robotpkg** 或跳过 | 🟡 中 |
| CycloneDDS | 0.10.x | 0.10.x | 🟢 无 |

---

## 4. 构建镜像

### 4.1 方案 B 构建（JetPack 5.1.1）

```bash
# 步骤 1：确认子模块已拉取
cd ~/g1_control
git submodule update --init --recursive

# 步骤 2：验证子模块完整性
ls 3rdparty/cyclonedds/CMakeLists.txt     && echo "✅ cyclonedds"     || echo "❌ cyclonedds 缺失"
ls 3rdparty/unitree_sdk2_python/setup.py  && echo "✅ unitree_sdk2"   || echo "❌ unitree_sdk2 缺失"
ls 3rdparty/inspire_hand_ws/               && echo "✅ inspire_hand"    || echo "❌ inspire_hand 缺失"
ls 3rdparty/teleimager/                    && echo "✅ teleimager"      || echo "❌ teleimager 缺失"
ls 3rdparty/vla_infer/                     && echo "✅ vla_infer"       || echo "❌ vla_infer 缺失"

# 步骤 3：构建镜像（预计 20-40 分钟，主要是 Python 编译耗时）
docker build \
    -f docker/Dockerfile.jetson-r35 \
    --network=host \
    -t g1_control:jetson-r35 \
    --progress=plain \
    . 2>&1 | tee build_r35.log

# 步骤 4：验证构建结果
docker images | grep g1_control
```

> **注意**：Python 3.11 从源码编译约需 8-15 分钟（取决于 Jetson 散热），
> 这是方案 B 必须付出的时间代价。之后的镜像层会被缓存，二次构建很快。

### 4.2 构建脚本

创建 `docker/build_jetson_r35.sh`：

```bash
#!/bin/bash
set -e

PROJECT_DIR=$(dirname $(dirname $(realpath $0)))
cd ${PROJECT_DIR}
echo "构建目录: $(pwd)"
echo "目标: JetPack 5.1.1 / L4T R35.3.1 / CUDA 11.4"

# 检查子模块
if [ ! -f "3rdparty/cyclonedds/CMakeLists.txt" ]; then
    echo "⚠ 3rdparty 子模块未初始化！正在拉取..."
    git submodule update --init --recursive
fi

# 创建 Dockerfile（如果还没创建）
if [ ! -f "docker/Dockerfile.jetson-r35" ]; then
    echo "❌ 缺少 docker/Dockerfile.jetson-r35，请先创建！"
    exit 1
fi

docker build \
    -f docker/Dockerfile.jetson-r35 \
    --network=host \
    -t g1_control:jetson-r35 \
    --progress=plain \
    . 2>&1 | tee build_r35.log

echo "构建完成: g1_control:jetson-r35"
```

### 4.3 方案 A 构建（仅供参考）

```bash
docker build \
    -f docker/Dockerfile.jetson \
    --build-arg L4T_VERSION=r36.4.0 \
    --network=host \
    -t g1_control:jetson \
    --progress=plain \
    . 2>&1 | tee build.log
```

---

## 5. 方案 B —— 完整执行流程（从头到尾）

> 以下所有命令在 Jetson 设备上按顺序执行。

### 5.1 宿主机前置准备

```bash
# === 步骤 1：确认设备环境 ===
cat /proc/device-tree/model
# 预期: NVIDIA Jetson AGX Orin 或 NVIDIA Jetson Xavier NX

cat /etc/nv_tegra_release
# 预期: R35 (release), REVISION: 3.1 → JetPack 5.1.1 → CUDA 11.4

nvcc --version
# 预期: Cuda compilation tools, release 11.4

# === 步骤 2：确认 Docker 可用 ===
docker --version
docker run --rm --runtime=nvidia nvcr.io/nvidia/l4t-base:r35.3.1 nvidia-smi
# 应该看到 GPU 信息和 CUDA 11.4

# === 步骤 3：确认网络（DDS 通信必须） ===
ip link show
# 记下与机器人通信的网卡名称，通常是 eth0 或 end0
ping <机器人IP>  # 确认网络通

# === 步骤 4：克隆项目（如果还没做） ===
cd ~
git clone --recurse-submodules <your-repo-url> g1_control
cd g1_control
git submodule update --init --recursive
```

### 5.2 构建镜像

```bash
cd ~/g1_control

# 确认 Dockerfile 存在
ls docker/Dockerfile.jetson-r35

# 构建（首次约 20-40 分钟）
docker build \
    -f docker/Dockerfile.jetson-r35 \
    --network=host \
    -t g1_control:jetson-r35 \
    --progress=plain \
    . 2>&1 | tee build_r35.log

# 构建完成后查看镜像
docker images | grep g1_control
```

### 5.3 启动容器

```bash
# 首次启动
docker run -it --name g1_control-r35 \
    --runtime=nvidia \
    --gpus all \
    --network=host \
    --ipc=host \
    --privileged \
    -v $(pwd):/workspace/g1_control \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v /dev:/dev \
    -e DISPLAY=${DISPLAY} \
    -e NVIDIA_VISIBLE_DEVICES=all \
    g1_control:jetson-r35 /bin/bash

# 之后每次启动
docker start -ai g1_control-r35
```

### 5.4 容器内验证环境

进入容器后，逐项验证：

```bash
# === 验证 1：Python 版本 ===
python --version
# 预期: Python 3.11.11

# === 验证 2：CUDA 可用 ===
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
# 预期: PyTorch 2.0.0+..., CUDA: True

# === 验证 3：核心包导入 ===
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "import cv2; print('opencv', cv2.__version__)"
python -c "from loguru import logger; print('loguru OK')"

# === 验证 4：CycloneDDS ===
python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('unitree_sdk2py OK')"

# === 验证 5：项目导入 ===
cd /workspace/g1_control
python -c "from g1_control.arm import G1_29_ArmController; print('arm OK')"

# === 验证 6：VLA Infer（可能失败，见排错章节） ===
python -c "from vla_infer.rpc.client import VLAInferClient; print('vla_infer OK')" 2>&1
# 如果报错，跳到第 8 章排错
```

### 5.5 编译 3rdparty 依赖（如果镜像未预编译）

```bash
cd /workspace/g1_control
bash script/install_deps.sh
```

### 5.6 运行控制程序

```bash
# 终端 1：手部驱动
cd /workspace/g1_control
python script/inspire_headless_driver.py &

# 终端 2：主程序
cd /workspace/g1_control

# 先确认 DDS 网络接口名称（容器内 --network=host 所以直接用宿主机网卡）
ip link show | grep -E "eth|enp|end"
# 根据自己的网卡名修改 run_g1.py 或设置环境变量

# 同步模式
python script/run_g1.py --task_desc "test task"

# 或异步模式
python script/run_g1_async_v2.py
```

### 5.7 退出与清理

```bash
# 退出容器
exit

# 重新进入
docker start -ai g1_control-r35

# 删除容器（数据在挂载卷中不会丢）
docker rm g1_control-r35

# 删除镜像
docker rmi g1_control:jetson-r35
```

---

## 6. 参数说明

| 参数 | 说明 |
|------|------|
| `--runtime=nvidia` | 使用 NVIDIA 容器运行时，暴露 GPU |
| `--gpus all` | 挂载所有 GPU (Jetson 的 iGPU) |
| `--network=host` | 使用宿主机网络 — **DDS 通信必须** |
| `--ipc=host` | 共享内存 — 多进程通信需要 |
| `--privileged` | 访问 USB 设备 (RealSense 相机) |
| `-v $(pwd):/workspace/g1_control` | 挂载代码目录 (方便热修改) |
| `-v /dev:/dev` | 设备访问 (相机、串口、CAN) |
| `--network=host` | DDS 使用 UDP 组播，必须与机器人同网段 |

---

## 6. 容器内安装依赖

如果使用的是**简化版镜像**（未预编译 3rdparty），进入容器后执行：

```bash
# 进入项目目录
cd /workspace/g1_control

# 运行一键安装脚本
bash ./script/install_deps.sh
```

`install_deps.sh` 做了什么：

```
1. 编译 CycloneDDS (C++)  →  /usr/local
2. pip install unitree_sdk2_python
3. pip install inspire_hand_sdk
4. pip install teleimager
5. pip install vla_infer + robot_comm
6. pip install -e g1_control
```

---

## 7. 启动控制程序

### 7.1 网络配置

Jetson Orin 必须通过网线与 Unitree G1 机器人在**同一子网**。确认网络接口和 IP：

```bash
# 容器内执行 (因为 --network=host)
ip addr show
ping <机器人IP>  # 确认网络通
```

### 7.2 选择运行模式

项目提供多种运行脚本：

| 脚本 | 说明 |
|------|------|
| `script/run_g1.py` | 同步控制 + 可选 replay 模式 |
| `script/run_g1_async_v2.py` | 异步控制 (推荐) |
| `script/inspire_headless_driver.py` | Inspire 手部驱动 |

### 7.3 启动流程

**终端 1 — 手部驱动**:
```bash
cd /workspace/g1_control
python script/inspire_headless_driver.py
```

**终端 2 — 主控制程序**:
```bash
cd /workspace/g1_control

# 同步模式
python script/run_g1.py --task_desc "grasp the bottle"

# 异步模式 (推荐)
python script/run_g1_async_v2.py
```

### 7.4 DDS 网络接口指定

如果 Jetson 有多个网卡，需要指定与机器人通信的接口：

```bash
# 在 Python 代码中修改 ChannelFactoryInitialize 调用
# ChannelFactoryInitialize(0, networkInterface="eth0")
# 或设置环境变量
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><NetworkInterfaceAddress>eth0</></></></>"
```

---

## 8. 常见问题排错

### 8.1 方案 B 专属：PyTorch 导入失败

**症状**: `ImportError: libcublas.so.11: cannot open shared object file`

**解决**:
```bash
# 确认 CUDA 库路径
ls /usr/local/cuda-11.4/lib64/libcublas.so*
# 确保环境变量正确
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64:$LD_LIBRARY_PATH
```

### 8.2 方案 B 专属：VLA Infer 安装 / 导入失败

**症状**: `from vla_infer.rpc.client import VLAInferClient` 报错

这是方案 B 最大风险点。VLA Infer 是内部仓库，可能依赖 CUDA 12.x 特性。

**排查步骤**:
```bash
# 1. 查看具体错误
python -c "from vla_infer.rpc.client import VLAInferClient" 2>&1

# 2. 检查是否是 CUDA 版本问题
#    如果报 "cuda runtime version mismatch" → 需要找算法组要 CUDA 11.4 兼容的 vla_infer 分支

# 3. 检查是否是 PyTorch 版本问题
python -c "import torch; print(torch.__version__)"
# vla_infer 如果用到了 torch.compile / FlashAttention 2 → PyTorch 2.0 不支持

# 4. 临时绕过（仅测试非 VLA 功能时）
#    修改 run_g1.py，注释掉 vla_infer 相关 import
```

### 8.3 方案 B 专属：Python 3.11 编译失败

**症状**: `make: *** [all] Error 2` 在 Python 编译阶段

**解决**:
```bash
# 确认编译依赖完整
apt-get install -y libssl-dev libbz2-dev libffi-dev libreadline-dev \
    libsqlite3-dev libgdbm-dev liblzma-dev tk-dev zlib1g-dev

# 如果内存不足（Jetson 常见），限制并行编译
make -j2  # 而不是 -j$(nproc)
```

### 8.4 方案 B 专属：Pinocchio 不可用

**症状**: `ImportError: No module named pinocchio` 或 `libpinocchio.so` 找不到

Jetson ARM64 上 Pinocchio 没有官方 pip wheel。

**解决**:
```bash
# 方案 1：从 robotpkg 安装（通常是旧版）
apt-get update && apt-get install -y robotpkg-pinocchio

# 方案 2：如果方案 1 不可用，跳过
# Pinocchio 主要用于 arm_ik.py（逆运动学），
# 如果只用 arm.py（基于 DDS 直控），不需要 Pinocchio
```

### 8.5 方案 B 专属：Python wheel 文件名是 cp310 但我们要 cp311

**症状**: `ERROR: torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl is not a supported wheel`

**解决**:
```bash
# PyTorch wheel 虽然是 cp310 命名，但实际 ABI 兼容 cp311
# 如果 pip 拒绝安装，强制安装：
uv pip install --system --force-reinstall \
    https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp310-cp310-linux_aarch64.whl
```

### 8.6 DDS 通信超时 / 卡住

**症状**: 程序卡在 `Waiting to subscribe dds...`

**解决**:
```bash
# 1. 确认网络通
ping <机器人IP>

# 2. 确认在同一子网
ip addr show

# 3. 检查防火墙
sudo ufw status
sudo ufw disable  # 临时关闭

# 4. 确认网卡接口名称
# Jetson 网卡通常是 eth0 / end0 / enp4s0
# 在 run_g1.py 中: ChannelFactoryInitialize(0, networkInterface="eth0")
```

### 8.7 RealSense 相机找不到

**症状**: `Failed to get image from Realsense`

**解决**:
```bash
# 检查 USB 设备
lsusb | grep Intel

# 检查 /dev 下的视频设备
ls /dev/video*

# 确保容器以 --privileged 启动
# 确保宿主机已安装 librealsense udev 规则
```

### 8.8 内存不足 (OOM)

**症状**: 程序被 kill / 报 MemoryError

**解决**:
```bash
# Jetson 内存有限，增加 swap
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 在 config/g1.yaml 中减小 action_chunk_size
```

### 8.9 Brainco Hand SDK 找不到

`brainco_hand.py` 依赖 `common_imports` 和 `bc_stark_sdk`：

```bash
# 需要单独安装 Brainco SDK
# 具体路径取决于 Brainco 官方提供的 SDK 包
pip install bc-stark-sdk  # 或从本地 wheel 安装
```

---

## 9. 附录

### 9.1 项目 Git 子模块

| 子模块 | 仓库 | 说明 |
|--------|------|------|
| `3rdparty/cyclonedds` | eclipse-cyclonedds/cyclonedds (0.10.x) | DDS 中间件 |
| `3rdparty/unitree_sdk2_python` | unitreerobotics/unitree_sdk2_python | 宇树 DDS Python |
| `3rdparty/inspire_hand_ws` | NaCl-1374/inspire_hand_ws | Inspire 手 SDK |
| `3rdparty/teleimager` | unitreerobotics/teleimager | 图像传输 |
| `3rdparty/vla_infer` | 内部 GitLab | VLA 推理 |

### 9.2 关键环境变量

```bash
# CycloneDDS
CYCLONEDDS_HOME=/usr/local
LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

# Python
PYTHONPATH=/workspace/g1_control/src:$PYTHONPATH

# DDS 调试
CYCLONEDDS_URI="<CycloneDDS><Domain><General><NetworkInterfaceAddress>eth0</></></></>"
```

### 9.3 端口与协议

| 组件 | 协议 | 端口/方式 | 说明 |
|------|------|-----------|------|
| DDS (CycloneDDS) | UDP 组播 | 动态分配 | 机器人与控制器通信 |
| VLA Infer | gRPC/HTTP | 服务端指定 | 模型推理 |
| RealSense | USB 3.0 | — | 相机数据 |
| Inspire Hand | 串口/CAN | `/dev/ttyUSB*` | 手部控制 |
| Brainco Hand | DDS | 同上 | 手部控制 |
| X11 显示 | TCP | 6000 | GUI / cv2.imshow |

### 9.4 快速检查清单

#### 宿主机（Jetson 设备）

- [ ] JetPack 5.1.1 已确认 (`cat /etc/nv_tegra_release` → R35.3.1)
- [ ] CUDA 11.4 可用 (`nvcc --version`)
- [ ] Docker + NVIDIA Container Runtime 已配置
- [ ] 网络与机器人互通 (同子网，`ping` 通)
- [ ] 项目及所有 5 个子模块已克隆
- [ ] USB 设备已连接 (RealSense 相机、手部控制器)

#### 镜像构建

- [ ] `Dockerfile.jetson-r35` 已创建
- [ ] 子模块目录非空 (`ls 3rdparty/cyclonedds/CMakeLists.txt`)
- [ ] 构建成功 (`docker images | grep g1_control:jetson-r35`)
- [ ] 如 PyTorch wheel 报 cp310 不兼容 → 加 `--force-reinstall`
- [ ] 如 vla_infer 安装失败 → 跳过，继续验证其他组件
- [ ] 如 Python 编译 OOM → 改用 `make -j2`

#### 容器内验证

- [ ] Python 3.11 (`python --version`)
- [ ] PyTorch + CUDA (`torch.cuda.is_available()` → True)
- [ ] CycloneDDS (`from unitree_sdk2py.core.channel import ...`)
- [ ] g1_control 包 (`from g1_control.arm import ...`)
- [ ] VLA Infer（可能失败，见排错 8.2）

#### 运行时

- [ ] DDS 网络接口正确 (`ChannelFactoryInitialize(0, networkInterface="eth0")`)
- [ ] 手部驱动启动 (`inspire_headless_driver.py`)
- [ ] 主控制程序启动 (`run_g1.py` 或 `run_g1_async_v2.py`)
- [ ] RealSense 相机可读取图像
- [ ] Ctrl+C 可正常退出
