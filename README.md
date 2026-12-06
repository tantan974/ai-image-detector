# ai-image-detector

Can a detector tell COCO photos from Stable Diffusion images, and is it detecting "AI" or something else? This repo trains two detectors (a fine-tuned ResNet-50 and frozen CLIP ViT-L/14 + logistic regression), tests them on two generators they never saw, and checks what they actually rely on.

Short answer: both score 99%+ on held-out data, but a closer look shows much of that comes from differences in how the real and generated images were processed, not from the content. The scores should not be read as "99% accurate at spotting AI images". Details below.

## Data

- Real: COCO val2017 photos. Fake: one Stable Diffusion 1.5 image per COCO caption (25 steps, guidance 7.5, 512 px). All images are 512x512 PNG; the models see 224x224 crops with no resizing.
- Size: 5,000 pairs were planned; generation was stopped early, so 2,464 real/fake pairs are used. Split by caption (so a pair never straddles train and test): 1,725 train, 246 val, 493 test pairs.
- Unseen generators (test only, never trained on): 500 images each from SDXL-Turbo and SD-Turbo, scored against an equal number of held-out real images (993 images per set).

## Results

Accuracy / AUC on held-out test images. "Original" is the data as generated.

| Detector | In-distribution | Unseen SD-Turbo | Unseen SDXL-Turbo |
|---|---|---|---|
| CLIP + logistic regression | 0.997 / 1.000 | 0.989 / 1.000 | 0.997 / 1.000 |
| ResNet-50 fine-tune | 0.996 / 1.000 | 0.885 / 0.992 | 0.924 / 0.995 |

Files: `results/clip_probe_baseline.csv`, `results/resnet50_baseline.csv`.

## What the detectors rely on

Near-perfect scores are a warning sign, so I checked for shortcuts.

1. A tiny classifier that sees only metadata. Using only file size or average colour statistics (no pixels), a logistic regression or depth-3 tree reaches:

| Features | Original data | After matching (see below) |
|---|---|---|
| file size | 0.52-0.54 | 0.63-0.64 |
| colour stats | 0.60-0.62 | 0.59-0.61 |
| both | 0.61-0.62 | 0.68-0.69 |

Chance is 0.50. My own pass rule (above 55% means the data leaks the label) is FAIL on both versions. Files: `results/shortcut_check.json`, `results/matched/shortcut_check.json`.

2. Processing history. The real photos are JPEG-compressed and were resized from about 480 to 512 px; the generated images are native 512 px PNGs. I applied JPEG (q=90) and a 480-to-512 resample to the fake test images only (200 images) and checked how many were still called fake:

| Fakes treated with | CLIP | ResNet-50 |
|---|---|---|
| nothing | 100% | 100% |
| JPEG q=90 | 82.5% | 95.5% |
| resample 480 to 512 | 84.0% | 95.5% |
| both | 54.0% | 90.5% |

Real images stayed "real" under all of these (3.5% or fewer called fake). So CLIP in particular leans on the JPEG and resampling difference. File: `results/resample_check_baseline.csv`.

3. An attempted fix, and why it did not work. `scripts/match_fakes.py` runs every generated image through resize to 480, JPEG (quality 80-95), resize to 512, so the fakes carry the same kind of history as the reals. I retrained both detectors on that data:

| Detector (matched data) | In-distribution | Unseen SD-Turbo | Unseen SDXL-Turbo |
|---|---|---|---|
| CLIP + logistic regression | 0.995 / 1.000 | 0.994 / 0.999 | 0.995 / 1.000 |
| ResNet-50 fine-tune | 0.994 / 1.000 | 0.937 / 0.994 | 0.905 / 0.990 |

Scores stayed just as high, and the same test now shows the opposite problem: fakes stay fake (99.5% or more), but real images given one extra JPEG pass are called fake 23-29% of the time by both detectors. The detectors learned the signature of my processing step. The matching also made file size a stronger leak (table above), because the processed fakes compress to smaller PNGs (369 KB vs 434 KB for real). Files: `results/clip_probe_matched.csv`, `results/resnet50_matched.csv`, `results/resample_check_matched.csv`.

Reading. Real photos and generated images come from different pipelines, and one-sided processing just leaves a different fingerprint. A clean test needs both classes to go through the same pipeline from a common source (for example, generated images and real photos both created at the same resolution and saved the same way). I did not do that here.
