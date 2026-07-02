#!/bin/sh

# GPU architecture to build MIGraphX for. Override via the first argument or the
# GPU_TARGETS env var, e.g. "./run_docker.sh gfx942" (MI300) or "gfx90a" (MI210).
GPU_TARGETS="${1:-${GPU_TARGETS:-gfx90a}}"

IMAGE="videopipe:src72-${GPU_TARGETS}"

if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    docker image build --build-arg GPU_TARGETS="$GPU_TARGETS" -t "$IMAGE" .
fi

if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    echo "Error: Docker image $IMAGE could not be built."
    exit 1
fi

docker container run -it \
--device=/dev/kfd --device=/dev/dri \
--mount type=bind,src=.,dst=/workspace/videopipe \
--group-add video --security-opt seccomp=unconfined \
--rm "$IMAGE"
