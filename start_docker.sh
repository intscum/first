docker run -it --name g1_control-xc \
    --gpus all \
    --network=host \
    -v $(pwd):/workspace/g1_control \
    -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    g1_control:x86-dev-xc /bin/bash
