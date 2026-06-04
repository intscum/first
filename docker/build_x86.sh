project_dir=$(dirname $(dirname $(realpath $0)))
cd ${project_dir}
echo "当前路径: $(pwd)"

docker build -f ./docker/Dockerfile.x86 \
    --build-arg BASE_IMAGE="ubuntu24.04:v4-python3.11-cuda_12.6.3-devel" \
    --build-arg HTTP_PROXY_ADDRESS="${HTTP_PROXY_ADDRESS}" \
    --network=host \
    -t g1_control:x86-dev \
    --progress=plain \
    . 2>&1