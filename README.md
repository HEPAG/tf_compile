# tf_compile — TensorFlow wheel for NVIDIA Blackwell (sm_120)

Builds a CUDA-enabled TensorFlow wheel that supports compute capability **12.0**
(NVIDIA Blackwell — e.g. RTX 50-series, RTX PRO 5000 Blackwell). Build happens in
a Docker container; the GPU is **not** required at build time.

## Target machine prerequisites

Verified on:
- Ubuntu 26.04 LTS, kernel 7.0.0-15
- NVIDIA driver 595.71.05 (supports CUDA 12.8+)
- Docker 29.5.2
- 24 cores, 60 GB RAM, ≥60 GB free disk

No CUDA toolkit needed on the host — TF's hermetic build downloads it.
The `nvidia-container-toolkit` is **not** required for building (only if you
later want to `docker run --gpus all` to test the wheel).

## Usage on the target

```bash
git clone <this-repo> tf_compile
cd tf_compile
./build.sh
```

The first run will:
1. Clone TensorFlow at `v2.21.0` into `./tensorflow-src/`
2. Build the SIG-Build Docker image
3. Run the wheel build inside the container
4. Drop the `.whl` into `./wheels/`

Subsequent runs reuse: the image, the cloned source, and the Bazel disk cache
(stored in the Docker named volume `tf-bazel-cache`).

## Configuration

All knobs are env vars at the top of `build.sh`. Override on the command line
to retry with different CUDA pins:

```bash
HERMETIC_CUDA_VERSION=13.0.1 \
HERMETIC_CUDNN_VERSION=9.8.0 \
./build.sh
```

Defaults:

| Var | Default | Why |
|---|---|---|
| `TF_GIT_TAG` | `v2.21.0` | Post-Blackwell stable release (Mar 2026) |
| `PYTHON_VERSION` | `3.12` | Standard for TF 2.21 hermetic build |
| `HERMETIC_CUDA_VERSION` | `12.8.1` | Min for sm_120 codegen. r2.21 default is 12.5.1 (no Blackwell). |
| `HERMETIC_CUDNN_VERSION` | `9.7.0` | Matches CUDA 12.8.x |
| `HERMETIC_CUDA_COMPUTE_CAPABILITIES` | `sm_80,sm_89,sm_90,sm_120,compute_120` | Adds Blackwell; keeps Ampere/Ada/Hopper |

## Installing the wheel

After a build, the `.whl` lands in `./wheels/`. Install it directly from that
file path.

The `[and-cuda]` extra pulls in the bundled `nvidia-*-cu12` userspace CUDA
libraries. Append the extra to the wheel path (point it at the actual file —
the glob is shown for brevity).

### With uv

```bash
uv add "wheels/tensorflow-2.21.0-*.whl[and-cuda]"
```

### With pip

```bash
python3.12 -m venv ~/venvs/tf
source ~/venvs/tf/bin/activate
pip install "wheels/tensorflow-2.21.0-*.whl[and-cuda]"
```

### Making the GPU visible (loader-path quirk)

A naive `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`
will report `[]` even on a working GPU box. The `[and-cuda]` extra installs the
CUDA libraries under `site-packages/nvidia/*/lib`, but TensorFlow `dlopen`s them
at runtime and the dynamic loader does **not** search those dirs by default
(`DT_RUNPATH` does not apply to `dlopen`). On WSL the driver
(`libcuda.so.1`) additionally lives in `/usr/lib/wsl/lib`.

`LD_LIBRARY_PATH` is read by the loader at process start, so you must prepend
those dirs *before* Python launches. Quick one-liner:

```bash
SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
export LD_LIBRARY_PATH="$(printf '%s:' "$SITE"/nvidia/*/lib)/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

To make this stick, prepend the `nvidia/*/lib` dirs (and `/usr/lib/wsl/lib` on
WSL) to `LD_LIBRARY_PATH` before Python starts — e.g. in your shell profile or a
wrapper that re-execs the interpreter once if the dirs are missing.

For the GPU to actually be reachable you also need a matching driver/runtime
visible to the process (and `nvidia-container-toolkit` + `docker run --gpus all`
if running inside Docker).

**Expect GPU tests to fail if you didn't `docker run --gpus all` and don't have
the CUDA toolkit available.** Without GPU access, `list_physical_devices('GPU')`
returns `[]` and anything that touches the device errors out — that's normal and
does **not** mean the wheel is broken. The `.whl` itself is fine; it just can't
see a GPU in that environment.

## Caveats — read before debugging

- **TF 2.21.0 was tested by upstream against CUDA 12.5.1.** We pin to CUDA
  12.8.1 to get sm_120 codegen. Upstream exercises 12.8.1 on its RBE config,
  so this combination is plausibly stable, but it is **off the published
  tested matrix** at https://www.tensorflow.org/install/source#gpu.
- **No `tensorflow/build:2.21-*` image exists on Docker Hub yet** (as of
  2026-05-26). We build the SIG image locally from
  `tensorflow/tools/tf_sig_build_dockerfiles` in the cloned r2.21 source.
- The build does not need the GPU. The driver/GPU only come into play when
  you run the resulting wheel.

## Layout

```
tf_compile/
├── README.md           — this file
├── build.sh            — one-command build, run on the target
├── envs/
│   └── blackwell       — TFCI env fragment copied into TF source at build time
├── tensorflow-src/     — created by build.sh (TF source @ v2.21.0)
└── wheels/             — created by build.sh (output .whl files land here)
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). This mirrors the license of
TensorFlow, which `build.sh` fetches and builds.
