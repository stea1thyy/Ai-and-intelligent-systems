# Pose Painter

Pose Painter is a small webcam app that creates an anime character
from your movements. It uses YOLOv8 to track your pose, then passes
that information into Stable Diffusion with a T2I-Adapter.

Hyper-SD handles single-step generation, while TAESD helps decode
the images more quickly. Everything runs locally on your computer.

## Features

- Real-time body pose tracking
- Pose-guided anime character generation
- Outfit changes triggered with gestures
- Single-step diffusion using Hyper-SD
- Prompt caching and pose smoothing
- Image generation in a separate thread
- Automatic VRAM management

## Requirements

- Windows 10/11
- Python 3.10 or 3.11
- NVIDIA GPU with CUDA 12.8 compatible drivers
- Webcam
- Approximately 10 GB of free storage

## Installation

Open the project folder in PowerShell, then run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Make sure PyTorch is installed with CUDA support for GPU acceleration.

## Running

The models should download automatically the first time you launch it.
```powershell
python main.py
```

The models should download automatically the first time you launch it.

## Controls

- Raise both hands for 0.8 seconds to change the outfit.
- Press `N` to change it manually.
- Press `Q` or `Esc` to exit.

## Models Used

- YOLOv8s-Pose
- KBlueLeaf/kohaku-v2.1
- TencentARC/t2iadapter_openpose_sd14v1
- ByteDance/Hyper-SD
- madebyollin/taesd

## Limitations

How quickly it runs depends on the GPU. Limbs may overlap occasionally,
and the character may not look exactly the same between generations.
Single-step diffusion is faster, but it is not as detailed as a full
multi-step image. The app also does not include a built-in safety
classifier.

## Troubleshooting

If CUDA is not available, check the GPU drivers and make sure PyTorch
was installed with CUDA support:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

If the webcam fails to open, check CAMERA_INDEX in main.py.