projecit_dir=$(pwd)

# ------
# cyclonedds
# ------
cd ${projecit_dir}/3rdparty/cyclonedds
mkdir -p build
cd build
mkdir -p install
cmake -DCMAKE_INSTALL_PREFIX=./install ..
cmake --build . --target install

# ------
# unitree_sdk_python
# ------
cd ${projecit_dir}/3rdparty/unitree_sdk2_python
export CYCLONEDDS_HOME=${projecit_dir}/3rdparty/cyclonedds/build/install
uv pip install -e .

# ------
# inspire_hand_ws
# ------
cd ${projecit_dir}/3rdparty/inspire_hand_ws/inspire_hand_sdk
uv pip install -e .

# ------
# Teleimager
# ------
cd ${projecit_dir}/3rdparty/teleimager
uv pip install -e .

## ------
# vla-infer
# ------
cd ${projecit_dir}/3rdparty/vla_infer
uv pip install -e .
cd ${projecit_dir}/3rdparty/vla_infer/3rdparty/robot_comm
uv pip install -e .

# ------
# g1_control
# ------
cd ${projecit_dir}
uv pip install -e .
