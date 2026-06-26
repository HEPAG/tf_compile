#!/usr/bin/env bash
# Build a TensorFlow wheel for NVIDIA Blackwell (sm_120, e.g. RTX PRO 5000 Blackwell).
# Run this on the target machine. Wheels appear in ./wheels/.
#
# Override any of these via env, e.g.:
#   HERMETIC_CUDA_VERSION=13.0.1 HERMETIC_CUDNN_VERSION=9.8.0 ./build.sh
set -euo pipefail

# ---- Pinned versions ------------------------------------------------------
TF_GIT_TAG="${TF_GIT_TAG:-v2.21.0}"
TF_GIT_URL="${TF_GIT_URL:-https://github.com/tensorflow/tensorflow.git}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

# Exported so the blackwell TFCI env fragment can pick them up.
export HERMETIC_CUDA_VERSION="${HERMETIC_CUDA_VERSION:-12.8.1}"
export HERMETIC_CUDNN_VERSION="${HERMETIC_CUDNN_VERSION:-9.7.0}"
export HERMETIC_CUDA_COMPUTE_CAPABILITIES="${HERMETIC_CUDA_COMPUTE_CAPABILITIES:-sm_80,sm_89,sm_90,sm_120,compute_120}"

IMAGE_TAG="${IMAGE_TAG:-tf-build-${TF_GIT_TAG#v}-py${PYTHON_VERSION}}"
CACHE_VOLUME="${CACHE_VOLUME:-tf-bazel-cache}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${REPO_ROOT}/tensorflow-src"
WHEEL_DIR="${REPO_ROOT}/wheels"
DOCKERFILE_DIR_REL="tensorflow/tools/tf_sig_build_dockerfiles"
ENV_FRAGMENT_SRC="${REPO_ROOT}/envs/blackwell"

log() { printf '\n=== %s ===\n' "$*"; }

# ---- Sanity ---------------------------------------------------------------
command -v docker >/dev/null || { echo "docker not found in PATH" >&2; exit 1; }
command -v git    >/dev/null || { echo "git not found in PATH"    >&2; exit 1; }
[[ -f "$ENV_FRAGMENT_SRC" ]] || { echo "missing $ENV_FRAGMENT_SRC" >&2; exit 1; }

# Need enough free space for source (~2G) + bazel cache (~30G) + CUDA tarballs (~5G) + wheels.
free_kb=$(df --output=avail -k "$REPO_ROOT" | tail -1)
(( free_kb < 60 * 1024 * 1024 )) && echo "warning: <60G free at $REPO_ROOT; build may run out of space" >&2

mkdir -p "$WHEEL_DIR"

# ---- 1. Fetch TensorFlow source ------------------------------------------
if [[ ! -d "$SRC_DIR/.git" ]]; then
  log "Cloning tensorflow @ ${TF_GIT_TAG}"
  git clone --depth=1 --branch "$TF_GIT_TAG" "$TF_GIT_URL" "$SRC_DIR"
else
  cur="$(git -C "$SRC_DIR" describe --tags --exact-match 2>/dev/null \
          || git -C "$SRC_DIR" rev-parse --short HEAD)"
  log "Reusing tensorflow source at $SRC_DIR (current: $cur, wanted: $TF_GIT_TAG)"
fi

# ---- 2. Drop our TFCI env fragment into the TF tree ----------------------
TF_ENV_DIR="${SRC_DIR}/ci/official/envs"
[[ -d "$TF_ENV_DIR" ]] || { echo "expected $TF_ENV_DIR to exist in TF source" >&2; exit 1; }
cp "$ENV_FRAGMENT_SRC" "${TF_ENV_DIR}/blackwell"

# ---- 3. Build the SIG-Build Docker image ---------------------------------
DOCKERFILE_DIR="${SRC_DIR}/${DOCKERFILE_DIR_REL}"
[[ -d "$DOCKERFILE_DIR" ]] || { echo "$DOCKERFILE_DIR not found; TF layout may have changed" >&2; exit 1; }

if ! docker image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
  log "Building SIG-Build image: $IMAGE_TAG  (this is slow once, then cached)"
  docker build \
    --tag "$IMAGE_TAG" \
    --build-arg PYTHON_VERSION="python${PYTHON_VERSION}" \
    "$DOCKERFILE_DIR"
else
  log "Reusing existing image $IMAGE_TAG (delete with: docker rmi $IMAGE_TAG)"
fi

# ---- 4. Cache volume -----------------------------------------------------
docker volume inspect "$CACHE_VOLUME" >/dev/null 2>&1 \
  || docker volume create "$CACHE_VOLUME" >/dev/null

# ---- 5. Build the wheel --------------------------------------------------
# Notes on the TFCI string (composed left-to-right by ci/official/utilities/setup.sh):
#   py311              -> selects Python 3.11 hermetic interpreter
#   linux_x86_cuda     -> selects --config release_gpu_linux, sets bazel common args
#   blackwell          -> our fragment: overrides hermetic CUDA / cuDNN / sm_120 caps
#   no_docker          -> tells TFCI not to spawn a nested docker container
#                         (we are already inside the build image)
#   public_cache       -> read-only access to TF's public remote cache
#   disk_cache         -> bazel disk cache at $TFCI_OUTPUT_DIR/cache (= /tf/pkg/cache),
#                         which we shadow with the named volume below
TFCI_PROFILE="py${PYTHON_VERSION//./},linux_x86_cuda,blackwell,no_docker,public_cache,disk_cache"

log "Building TF ${TF_GIT_TAG} wheel for sm_120 (Blackwell)"
echo "  CUDA          : ${HERMETIC_CUDA_VERSION}"
echo "  cuDNN         : ${HERMETIC_CUDNN_VERSION}"
echo "  Compute caps  : ${HERMETIC_CUDA_COMPUTE_CAPABILITIES}"
echo "  TFCI profile  : ${TFCI_PROFILE}"
echo "  Wheel out dir : ${WHEEL_DIR}"
echo "  Expect ~1-2h on a clean cache (24 cores, 60G RAM target)."

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"
docker run --rm \
  -v "${SRC_DIR}:/tf/tensorflow" \
  -v "${WHEEL_DIR}:/tf/pkg" \
  -v "${CACHE_VOLUME}:/tf/pkg/cache" \
  -e TFCI="${TFCI_PROFILE}" \
  -e HERMETIC_CUDA_VERSION \
  -e HERMETIC_CUDNN_VERSION \
  -e HERMETIC_CUDA_COMPUTE_CAPABILITIES \
  -e HOST_UID -e HOST_GID \
  -w /tf/tensorflow \
  "${IMAGE_TAG}" \
  bash -lc './ci/official/wheel.sh; rc=$?; find /tf/pkg -maxdepth 1 -type f -exec chown "$HOST_UID:$HOST_GID" {} +; exit $rc'

log "Done."
echo "Wheels in ${WHEEL_DIR}:"
ls -la "${WHEEL_DIR}"
