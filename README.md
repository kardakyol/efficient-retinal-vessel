# Annotation-efficient retinal vessel segmentation

[![tests](https://github.com/kardakyol/efficient-retinal-vessel/actions/workflows/tests.yml/badge.svg)](https://github.com/kardakyol/efficient-retinal-vessel/actions/workflows/tests.yml)

Labelling blood vessels in a retinal photograph means marking them pixel by pixel. This project asks how much of that work can be skipped: if every training image has only **one labelled box of 128 x 128 pixels**, 0.38% of all training pixels, how close can a segmentation model get to one trained on complete labels?

It is the code of my MSc dissertation at Newcastle University (2026), with the evaluation revised since then.

## Results

| Training labels | Dice, 18 test images | Share of full supervision |
|---|---|---|
| Every pixel | 0.756 ± 0.003 | 100% |
| One box, self-labelling | 0.695 ± 0.016 | 91.9% |
| One box, loss masked to the box | 0.690 ± 0.018 | 91.3% |
| One box, cropped at test scale | 0.692 ± 0.021 | 91.5% |
| One box, cropped at native scale | 0.647 ± 0.038 | 85.6% |

<img src="docs/headline.png" width="640" alt="Dot plot of the test Dice of five training seeds per arm. Every pixel labelled: mean 0.756. One box with self-labelling: mean 0.695. One box with the loss masked: mean 0.690. One box cropped at test scale: mean 0.692. One box cropped at native scale: mean 0.647. Lines join the box arms of the same seed.">

Mean ± standard deviation over five training seeds, on one fixed partition of 63 training, 12 validation and 18 test images. The per-seed scores are in [`results/corrected_rerun.json`](results/corrected_rerun.json).

The box arms see the same labels. Cropping throws the rest of the image away. Masking keeps the whole image as input and switches the loss off outside the box. It gives 0.043 more Dice than a crop at native scale (better in 5 of 5 seeds, paired t-test p = 0.024).

**That gain comes from image scale, not from the context around the box.** A crop at native scale shows the vessels at their original width, while every test image is resized to 512 x 512. Two controls take the two effects apart:

* When the crop is cut from the resized image, cropping is level with masking (masking is 0.002 lower, p = 0.8). The change of scale helps most on HRF, whose images shrink the most: +0.073, against +0.019 on CHASE_DB1 and +0.015 on DRIVE.
* When the masked arm loses its context, because everything outside the box is replaced by a mirrored copy of the box, it drops by only 0.007 (4 of 5 seeds, p = 0.14). It scores 0.683 ± 0.012.

So one box is worth about 91% of full supervision here, and a plain crop gets there too, as long as it has the scale of the test images.

Self-labelling starts from the crop at native scale and adds its own confident predictions around the box. It gives 0.048 more Dice than that crop (5 of 5 seeds, p = 0.017), but is not clearly better than masking (+0.005, 4 of 5 seeds, p = 0.10) or than the crop at test scale (+0.003, 3 of 5 seeds, p = 0.60). The best round on the validation images was one of the first three in every seed. Later rounds did not help.

### ONNX and INT8

The masked model of seed 42, exported to ONNX, quantised to 8-bit integers with ONNX Runtime, and timed on a single CPU core:

| | File size | Dice, 18 test images | One image, one core |
|---|---|---|---|
| PyTorch | 97.9 MB | 0.705 | 0.73 s |
| ONNX, 32-bit | 98.0 MB | 0.705 | 0.48 s |
| ONNX, INT8 | 24.8 MB | 0.704 | 0.19 s |

The quantisation is static and per channel. It is calibrated on the 63 training images, without their labels. Percentile calibration was chosen over min-max on the validation images.

The core belongs to an Intel Xeon at 2.1 GHz. The image has 512 x 512 pixels, and the time is the fastest of 50 runs, because other work on that machine can only slow a run down. With INT8 the whole process also needs half the memory, 215 MB instead of 426 MB. The numbers are in [`results/onnx_timing.json`](results/onnx_timing.json).

The two 32-bit versions were timed on a copy whose weights were read back from the INT8 file (`vessel_rebuilt` in the results). It has the same layers as the original, and the values of the weights do not change the time. The Dice in the table is the one of the original weights.

**The INT8 file does not score the same on every CPU.** This Xeon can add up 8-bit products directly in 32 bits (VNNI). Without such an instruction ONNX Runtime adds them in 16 bits first, and sums that are too large are [cut off](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html). That is slower, and the same file scores 0.700, as it did on Colab ([`results/onnx_int8.json`](results/onnx_int8.json)).

### On a real board

The same model on a Qualcomm Dragonwing RB3 Gen 2 Vision Kit, a development board with a QCS6490 chip. Qualcomm hosts the board, and [AI Hub](https://workbench.aihub.qualcomm.com) runs the model on it:

| | Dice, 18 test images | One image |
|---|---|---|
| 32-bit, on the CPU | 0.705 | 584 ms |
| INT8, on the CPU | 0.704 | 125 ms |
| INT8, on the NPU | 0.704 | 16 ms |

The time is the median of 90 runs, five for each test image, without loading and resizing the photo. All three rows use LiteRT, on the CPU with four threads. AI Hub made the INT8 model from the 32-bit ONNX file, calibrated on the same 63 training images. The two INT8 rows are the same file.

The NPU is the part of the chip that is built for neural networks, and every layer of the INT8 model runs on it. The 32-bit model cannot use it. Models that are not quantised run on Qualcomm's NPUs in [16-bit floating point](https://docs.qualcomm.com/bundle/publicresource/80-62010-1/topics/qnn-faqs.md), and the NPU of this chip does not support that.

The INT8 file from the section above runs on this CPU as well, with ONNX Runtime. It takes 285 ms and scores 0.704, so the lower score of the older x86 CPUs does not appear on this Arm CPU. The numbers are in [`results/board_timing.json`](results/board_timing.json).

## How it works

| Arm | Input | Loss |
|---|---|---|
| `full` | whole image, resized to 512 x 512 | all pixels |
| `sparse` | the 128 x 128 box, at native resolution | all pixels of the crop |
| `lossmask` | whole image, resized to 512 x 512 | pixels inside the box only |
| `selflabel` | the `sparse` model, fine-tuned on a region that grows outwards from the box | the labelled box, plus confident predictions at half weight |
| `matched` | the box, cut from the image after resizing it to 512 x 512, then mirrored at its edges to 128 x 128 | all pixels of the crop |
| `boxonly` | whole image, with a mirrored copy of the box everywhere outside it | pixels inside the box only |

All arms use a U-Net with an ImageNet ResNet-34 encoder and early stopping on the validation images. The loss is binary cross-entropy plus Dice, or weighted cross-entropy while self-labelling. The box is placed at random, with at least 1% vessel pixels inside it.

## Install

```bash
git clone https://github.com/kardakyol/efficient-retinal-vessel.git
cd efficient-retinal-vessel
pip install -r requirements.txt
```

## Data

The images come from three public datasets, collected in [one Kaggle dataset](https://www.kaggle.com/datasets/ipythonx/retinal-vessel-segmentation): DRIVE (20 images), CHASE_DB1 (28) and HRF (45). Unpack it into `data/`. Each of them has its own terms of use.

[`splits/split42.json`](splits/split42.json) lists the images of each part by name, so the partition is the same on every machine.

## Run

```bash
# the comparison in the table above, --amp switches mixed precision on
python -m retinal_selflabel.experiments.headline_fixed_split --out_dir outputs --arms full sparse matched lossmask selflabel boxonly --amp

# cropping and masking only, with one seed. --save_models keeps the weights in outputs/models
python -m retinal_selflabel.experiments.headline_fixed_split --out_dir outputs --arms sparse lossmask --seeds 42 --save_models

# the ONNX and INT8 versions of a saved model, needs requirements-onnx.txt
python -m retinal_selflabel.experiments.onnx_int8 --weights outputs/models/nondet_split42_seed42_r0_lossmask.pt --out_dir outputs/onnx

# their time and memory on one CPU core with any retina photo, Linux only. --data_dir also scores them on this CPU
python -m retinal_selflabel.experiments.onnx_timing --models outputs/onnx/vessel_fp32.onnx outputs/onnx/vessel_int8.onnx --photo photo.jpg --out_dir outputs/onnx --data_dir data

# the same on a Qualcomm board, needs pip install qai-hub and the token of a free AI Hub account in QAI_HUB_API_TOKEN
python -m retinal_selflabel.experiments.board_timing --fp32 outputs/onnx/vessel_fp32.onnx --int8 outputs/onnx/vessel_int8.onnx --out_dir outputs/onnx
```

[`docs/REPRODUCING.md`](docs/REPRODUCING.md) lists the command behind every table and figure of the dissertation.

## Tests

```bash
pip install pytest -r requirements-onnx.txt
pytest
```

The tests build a small synthetic dataset, so they need neither the images nor a GPU. They check what can bias a score without raising an error: the scoring, the loss mask, the channel order, the split and the augmentation. They also check that the ONNX and INT8 files agree with the PyTorch model, and that the timing uses a single core. They run on every push.

## Changes since the dissertation

The code as submitted is commit [`4d7567f`](https://github.com/kardakyol/efficient-retinal-vessel/tree/4d7567f946a41fc53a247584b038cf5e1006df6a), and the other files in `results/` were produced by it. After submission I went through the evaluation again and changed the points below. Each of them has a test.

| | As submitted | Now |
|---|---|---|
| Scoring | batch statistics of the test batch | evaluation mode |
| Region that is scored | the whole frame, black border included | the field of view |
| Average | over batches | over images |
| Channel order | reversed in the cropped arm only | RGB in every arm |
| Split | depended on the order the files were listed in | stored by image name |
| Augmentation | repeated the same draws every epoch | new draws every epoch |
| Loss of the masked arm | its own version, with Dice pooled over the batch | the same loss as the other arms |

The submitted code gave 0.743 with full labels, 0.715 with self-labelling and with masking, and 0.689 with cropping. Its partition was a different one, with only 4 of the current 18 test images in it, so the two sets of numbers cannot be compared directly. The order of those four arms is the same. The arms `matched` and `boxonly` were added after submission.

## Limitations

* 18 test images and one partition. The five seeds measure the variation of training, not of the choice of test images.
* CHASE_DB1 holds both eyes of each child and the partition is made by image, so two eyes of one child can fall into different parts.
* CHASE_DB1 comes without field-of-view masks, so its images are scored over the whole frame.
* The box needs at least 1% vessel pixels. An annotator who picks the box has to look for vessels first.

## Layout

```
retinal_selflabel/
  core/          datasets, box sampling, model, losses, training and scoring
  selflabel/     the self-labelling loop
  experiments/   one script per experiment
  figures/       plotting scripts
splits/          the fixed partition
results/         scores, as JSON
tests/
docs/
```

## Citation

```bibtex
@misc{akyol2026annotation,
  author = {Akyol, Kaan Arda},
  title  = {Annotation-efficient retinal vessel segmentation},
  year   = {2026},
  note   = {MSc dissertation code, Newcastle University},
  url    = {https://github.com/kardakyol/efficient-retinal-vessel}
}
```
