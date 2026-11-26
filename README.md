# mlDetection

Detects whether a person is present in an image using [YOLO](https://docs.ultralytics.com/) (`yolo11n`, via `ultralytics`).

## Requirements

- [uv](https://docs.astral.sh/uv/)

uv installs the pinned Python (3.15) and dependencies automatically. The default setup uses CPU-only PyTorch.

## Setup

```bash
uv sync
```

The first run downloads the model weights (`yolo11n.pt`, about 5 MB) into the project folder, so it needs internet access once.

### NVIDIA GPU

The `cuda` group installs the PyTorch build for CUDA 13.2 on Linux (including WSL 2) and x86-64 Windows. It requires a [supported NVIDIA GPU](https://github.com/pytorch/pytorch/blob/v2.15.0/RELEASE.md#pytorch-cuda-support-matrix) and a compatible driver. On WSL 2, CUDA uses the driver installed on Windows. Check that `nvidia-smi` lists the GPU in the terminal where you run the detector. See the [NVIDIA WSL setup guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) for details.

```bash
uv run --no-group cpu --group cuda detect_person.py robbie-avatar.jpg --device cuda:0
```

The first CUDA run downloads the GPU build and its runtime libraries. To switch the environment back to CPU-only PyTorch, run `uv sync`.

## Usage

```bash
uv run detect_person.py path/to/image.jpg
```

Options:

| Flag | Description |
| --- | --- |
| `--device cuda:0` | Select the first NVIDIA GPU. Use `cpu` to force CPU inference. Omit the option to let YOLO select the device. |
| `--conf 0.25` | Confidence threshold (default 0.25). Raise it to reduce false positives. |
| `--output out.jpg` | Save the image with boxes and confidence scores drawn. |
| `--show` | Open a window with the result (needs a display; not for headless machines). |

Example:

```bash
uv run detect_person.py photo.jpg --conf 0.4 --output result.jpg
```

### Exit codes

| Code | Meaning | Output |
| --- | --- | --- |
| 0 | Person found | `Person detected (N found)` |
| 1 | No person found | `No person detected` |
| 2 | Error (e.g. unreadable image) | `Error: ...` on stderr |

## Project layout

- `detect_person.py` – the CLI script (`detect_people()` returns `(x1, y1, x2, y2, confidence)` boxes)
- `pyproject.toml` / `uv.lock` – dependencies
- `.python-version` – pinned Python version
