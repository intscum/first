# g1_control

```
git clone --recurse-submodules <repo_url>
git submodule update --init --recursive
```

## Docker

```shell
docker run -it --name g1_control-dev \
    --gpus all \
    --network=host \
    -v $(pwd):/workspace/g1_control \
    g1_control:x86-dev /bin/zsh
```

## 安装依赖

本仓库使用uv进行依赖管理

```
bash ./script/install_deps.sh
```

## 启动

```
source ~/.venv/bin/activate
```

终端1: 开启inspire_headless_driver

```
python ./script/inspire_headless_driver.py
```

终端2: Do what you want to do

```shell
# 同步
python script/run_g1.py

# 异步
python script/run_g1_async_v2.py
```

```shell
# 异步画图
python script/draw_control_data.py

# 输出在out/recorded_data
```