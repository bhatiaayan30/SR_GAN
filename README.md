# SRGAN Deep Learning

This project turns the supplied DIV2K SRGAN notebook into a reusable TensorFlow package. It trains a 4× super-resolution generator in two stages:

1. MSE pre-training to learn a stable reconstruction baseline.
2. Adversarial fine-tuning with a frozen VGG19 perceptual loss.

The original exploratory notebook remains at the repository root as `srgan-on-div2k.ipynb`. The reusable version is organised as follows:

```text
SR_GAN/
├── models/          # Generator, discriminator, losses, and SRGAN trainer
├── utils/           # DIV2K pipeline, metrics, callbacks, image helpers
├── config/          # Default and advanced YAML configuration
├── notebooks/       # Training, results, and comparison notebooks
├── scripts/         # Training, evaluation, inference, data validation
├── checkpoints/     # Generated model weights
├── logs/            # TensorBoard and CSV training history
└── results/         # Sample comparisons and inference images
```

## Setup

Use Python 3.12 for this setup. Create and activate a project environment, then install the dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Then install:

```bash
pip install -r requirements.txt
```

For the existing Windows setup in this workspace, start Jupyter with:

```powershell
.\.venv312\Scripts\python.exe -m jupyter lab
```

The current Windows setup uses TensorFlow 2.21.0. TensorFlow runs on CPU under native Windows; use WSL2 for supported NVIDIA GPU training.
The first adversarial fine-tuning run also needs internet access to download the frozen ImageNet VGG19 weights used by the perceptual loss.

Place the DIV2K high-resolution PNGs in this layout, or change the paths in `config/srgan_default.yaml`:

```text
Div2k/
├── DIV2K_train_HR/DIV2K_train_HR/  # 800 PNGs
└── DIV2K_valid_HR/DIV2K_valid_HR/  # 100 PNGs
```

The data pipeline creates low-resolution bicubic patches itself, so LR copies of DIV2K are not required.

## Train

Confirm the dataset is available:

```bash
python scripts/data_preparation.py
```

Pre-train the generator:

```bash
python scripts/train.py --mode pretrain
```

Fine-tune with SRGAN loss:

```bash
python scripts/train.py --mode finetune --generator-weights checkpoints/generator_pretrained.weights.h5
```

Weights and sample images are saved in the paths configured under `project` in the YAML file. The generator accepts LR images of any height and width and writes an image at 4× those dimensions.

## Evaluate and infer

```bash
python scripts/evaluate.py --weights checkpoints/generator_final.weights.h5
python scripts/inference.py --weights checkpoints/generator_final.weights.h5 --input path/to/lr_image.png
```

Evaluation reports PSNR and SSIM on validation patches and saves a comparison image. Inference accepts either a single image or a directory and saves PNG results in `results/inference` by default.

## Notebook mapping

`notebooks/SRGAN_Training.ipynb` runs the two training stages. `Results_Analysis.ipynb` displays evaluation output and history. `Model_Comparison.ipynb` shows LR, bicubic, and SRGAN results together.

## Notes on the original notebook

The notebook used `[0, 1]` target images with a `tanh` generator output, whose range is `[-1, 1]`. This package uses a sigmoid generator output so the image range, discriminator input, PSNR, and VGG loss stay consistent. It also applies VGG19 preprocessing inside the perceptual loss.
