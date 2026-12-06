# SRGAN · 4× Image Super-Resolution

**A TensorFlow project for turning low-resolution images into 4× super-resolution images.**

I started with an exploratory DIV2K notebook and built the project into a reusable training pipeline. It has two stages: I first train the generator with a pixel-level loss, then fine-tune it with adversarial and VGG19 perceptual losses to recover sharper details.

> **What you’ll need:** Python 3.12, the DIV2K high-resolution images, and a few minutes to install the dependencies. A trained model checkpoint is not included, so training is required before evaluation or inference.

## Get it running on Windows

Follow these steps from a PowerShell window. Commands assume you are in the folder where you want the project to live.

### 1. Clone the repository

```powershell
git clone https://github.com/bhatiaayan30/SR_GAN.git
cd SR_GAN
```

### 2. Install Python 3.12

Install Python 3.12 if it is not already on your computer. During installation, enable the option to add Python to PATH. Check that the Python launcher can find it:

```powershell
py -3.12 --version
```

### 3. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks environment activation, open a PowerShell window for your user and run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, then activate the environment again.

### 4. Install the project packages

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file is pinned from my Python environment. It includes some Windows-specific packages; setup on macOS or Linux may need a platform-specific dependency list.

### 5. Add the DIV2K images

The dataset isn’t stored in this repository. Download the DIV2K files from my [Google Drive folder](https://drive.google.com/file/d/1cL99KIOeF_dS0apPJPUjokGc1YEiv-T7/view?usp=sharing), extract the high-resolution training and validation images, and place them in this layout:

```text
SR_GAN/
└── Div2k/
    ├── DIV2K_train_HR/
    │   └── DIV2K_train_HR/       # 800 training PNGs
    └── DIV2K_valid_HR/
        └── DIV2K_valid_HR/       # 100 validation PNGs
```

The pipeline creates its low-resolution inputs from the high-resolution images, so separate low-resolution DIV2K files aren’t needed. If your folders are somewhere else, update the paths in `config/srgan_default.yaml`.

### 6. Check the dataset folders

From the repository root, run:

```powershell
python scripts/data_preparation.py
```

Once the script finds the training and validation images, the project is ready to train.

## Train the model

### Stage 1: pre-train the generator

```powershell
python scripts/train.py --mode pretrain
```

### Stage 2: fine-tune with SRGAN losses

```powershell
python scripts/train.py --mode finetune --generator-weights checkpoints/generator_pretrained.weights.h5
```

To check that the training loop starts, add `--epochs 1` to either command. One epoch is only a quick smoke run, not a useful trained model. The default configuration is 100 pre-training epochs and 50 fine-tuning epochs, so a full run takes time.

The first fine-tuning run may download the ImageNet VGG19 weights and needs internet access. Native Windows TensorFlow runs on CPU; for supported NVIDIA GPU training, I use WSL2.

## Evaluate and upscale images

After training, evaluate the saved generator weights:

```powershell
python scripts/evaluate.py --weights checkpoints/generator_best.weights.h5
```

This reports PSNR and SSIM on DIV2K validation images and writes a comparison image to `results/evaluation/`.

Upscale a single low-resolution image:

```powershell
python scripts/inference.py --weights checkpoints/generator_best.weights.h5 --input path/to/low_resolution.png
```

You can also pass a folder to `--input`. Generated images go to `results/inference/` by default. The output is four times the input width and height.

## What’s in the repository?

```text
config/       Training settings: default, quick, and advanced
models/       Generator, discriminator, losses, and SRGAN trainer
notebooks/    Training, project guide, analysis, and comparison notebooks
scripts/      Dataset check, training, evaluation, inference, and demo tools
utils/        Data pipeline, preprocessing, metrics, callbacks, visualizations
checkpoints/  Locally generated model weights
logs/         Locally generated training logs
results/      Generated comparisons and inference images
```

The original notebook is `srgan-on-div2k.ipynb`. For a detailed explanation of how files move through training, see [TRAINING_FLOW.md](TRAINING_FLOW.md).

## A couple of things to know

- I haven’t included a trained checkpoint. Train the model first, or provide compatible generator weights, before running evaluation or inference.
- Fine-tuning saves generator weights; it doesn’t save the discriminator or optimizer state for a full training resume.
- Training outputs such as checkpoints, logs, and result images are created locally.

