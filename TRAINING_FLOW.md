# SRGAN Training Flow

This document follows the current project code. Run commands from the project root so the relative paths in `config/srgan_default.yaml` resolve correctly.

## File flow

![SRGAN training file flow](results/srgan_training_flow.png)

1. `scripts/train.py` reads `config/srgan_default.yaml`, seeds TensorFlow, and constructs the DIV2K data pipeline.
2. `utils/dataset.py` reads HR PNGs from the configured train and validation folders. It crops 96×96 HR patches, resizes them to 24×24 LR patches (4× scale), applies train augmentation, batches, and prefetches `(LR, HR)` pairs.
3. `models/generator.py` maps each 24×24 LR patch to a 96×96 SR image.
4. **Pretraining:** `--mode pretrain` trains the generator alone using MSE. This gives the generator a sensible starting point before adversarial training. It saves `checkpoints/generator_pretrained.weights.h5` after this stage and `generator_latest.weights.h5` each epoch through the checkpoint callback.
5. **Adversarial fine-tuning:** `--mode finetune` loads the pretrained generator when passed `--generator-weights`. `models/srgan.py` alternates updates: first `models/discriminator.py` learns to distinguish HR images from detached generated images; then the generator learns using frozen VGG19 perceptual loss plus adversarial loss from `models/losses.py`. The discriminator is an internal training component; the inference/evaluation output is produced by the generator.
6. `utils/callbacks.py` saves latest and best generator weights, periodic sample comparisons, TensorBoard events, and CSV logs. Results go to the configured `checkpoints/`, `results/`, and `logs/` folders. The finetune script also saves `checkpoints/generator_final.weights.h5` at completion.
7. `scripts/evaluate.py` loads generator weights and reports validation PSNR/SSIM, saving a comparison PNG. `scripts/inference.py` (or `scripts/demo_example.py`) uses the generator to upscale an image.

## Run the two training stages

Use your working Python environment (shown here as `.venv312-clean`) and run from the project root:

```powershell
.\.venv312-clean\Scripts\python.exe scripts\train.py --mode pretrain
.\.venv312-clean\Scripts\python.exe scripts\train.py --mode finetune --generator-weights checkpoints\generator_pretrained.weights.h5
```

For a short smoke run, append `--epochs 1` to each command. That only checks the training loop; it does not produce a useful SRGAN model. The default configuration requests 100 pretraining epochs and 50 fine-tuning epochs, 500 training steps per epoch, and 25 validation steps, so full training can take substantial time.

## Produce evaluation PNG and metrics

```powershell
.\.venv312-clean\Scripts\python.exe scripts\evaluate.py --weights checkpoints\generator_best.weights.h5
```

This writes `results/evaluation/comparison.png` and prints PSNR/SSIM. The current evaluation script writes the first validation-batch comparison to PNG; metric summaries are printed to the console. In adversarial fine-tuning, `generator_best.weights.h5` is selected by validation PSNR. In pretraining, the callback monitors validation loss. VGG19 ImageNet weights may need to download on the first fine-tuning run.

## Important current behavior

- No trained checkpoint means there is no learned SRGAN quality result yet. An untrained generator output is random initialization, not a valid quality demonstration.
- `models/srgan.py` trains both generator and discriminator during fine-tuning, but the callback saves generator weights only. The discriminator is not currently saved for later resume/inference.
- To resume fine-tuning, pass generator weights explicitly. Optimizer state and discriminator state are not restored by this weights-only path.
- Confirm the DIV2K paths in the YAML match the extracted directories on your machine before starting.
