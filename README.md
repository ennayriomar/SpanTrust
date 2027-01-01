# SpanTrust: Few-Shot Anomaly Localisation by Support-Normalised Two-Resolution Fusion

This repository contains the official implementation of the paper:

> **SpanTrust: few-shot anomaly localisation by support-normalised two-resolution fusion**
> Omar Ennayri, Qiang Li. Manuscript in preparation.

---

<p align="center"> <img src="assets/overview.png" width="90%"> </p>

<p align="left"><i>Figure 1. Overview of SpanTrust. Fitting: a frozen DINOv3 encoder extracts patch tokens from eight views of each normal image at two resolutions, and one PCA subspace is fitted per resolution. Inference: each token residual is divided by the mean residual of the normal images, and the two maps are added.</i></p>

## Introduction

Industrial inspection often starts with only a few normal images of each product. A whole image at one input resolution blurs fine cracks, whereas enlarged windows lose the surroundings. **SpanTrust** combines both resolutions without training and without a tuned weight.

1. **Feature extraction.** A frozen **DINOv3 ViT-B/16** reads the whole image at 768 pixels (*Context*, 48 × 48 tokens) and the image at 1536 pixels in four windows (*Detail*, 96 × 96 tokens).
2. **Subspace modelling.** For each resolution, **PCA** fits a subspace of normal variation to the tokens of the 1, 2 or 4 normal images.

With $e_v(q)$ the squared distance of token $q$ from the subspace of resolution $v$, and $\bar e_v$ its mean over the normal images, the anomaly map is

$$S(q)=\frac{e_c(q)}{\bar e_c}+\frac{e_d(q)}{\bar e_d}$$

The PCA supplies $\bar e_v$ in closed form. The image score averages over five possible defect sizes, with $T_n$ the mean of the $n$ largest token scores:

$$s=\frac15\sum_{n\in\lbrace 1,4,16,64,256\rbrace}\log T_n(S)$$

**Main results (1-shot)**

* **MVTec AD** (4 categories): 99.4% Image AUROC; 98.9% Pixel AUROC; 97.2% AU-PRO
* **VisA** (4 categories): 91.3% Image AUROC; 98.4% Pixel AUROC; 95.4% AU-PRO
* **MVTec AD 2** (8 categories): 70.9% Image AUROC; 91.9% Pixel AUROC; 51.1% AU-PRO

---

<p align="center"> <img src="assets/examples.png" width="75%"> </p>

<p align="left"><i>Figure 2. One-shot localisation results on MVTec AD, VisA and MVTec AD 2. Colours run from blue (half the map threshold) to red (twice the threshold).</i></p>

## Environment Setup

```bash
# 1. Create environment
conda create -n spantrust python=3.11
conda activate spantrust

# 2. Install PyTorch for your CUDA version (https://pytorch.org), then the package
pip install -r requirements.txt
pip install -e .
```

### Encoder weights

Download `model.safetensors` of [timm/vit_base_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) (343 MB, DINOv3 License) to `weights/`:

```bash
hf download timm/vit_base_patch16_dinov3.lvd1689m model.safetensors --local-dir weights
```

The program checks the size and SHA-256 of this file before it starts.

## Data Preparation

### MVTec AD and MVTec AD 2

Download the datasets from the MVTec website ([MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)) and extract them to:

```
datasets/mvtec_ad/
datasets/mvtec_ad_2/
```

MVTec AD 2 is evaluated on `test_public`, the part with public annotations.

### VisA

```bash
# 1. Download and extract
mkdir -p datasets/VisA_20220922
wget https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
tar -xvf VisA_20220922.tar -C datasets/VisA_20220922

# 2. Arrange in the folder layout of MVTec AD
python tools/prepare_visa.py \
    --data-folder datasets/VisA_20220922 \
    --save-folder datasets/visa_1cls
```

## Folder Structure

```text
SpanTrust/
├── configs/default.yaml        # Settings of the paper
├── scripts/                    # Benchmark and ablation scripts
├── src/spantrust/
│   ├── core/
│   │   ├── backbone.py         # Frozen DINOv3 encoder
│   │   ├── features.py         # Context and Detail tokens
│   │   ├── subspace.py         # PCA subspace and its mean residual
│   │   ├── detector.py         # Normalised sum of both resolutions
│   │   ├── image_score.py      # Score over five tail sizes
│   │   └── pipeline.py         # Fit, calibrate and evaluate one category
│   ├── data/                   # Splits, image loading, support views
│   └── post_process/           # Smoothing, metrics, overlays
├── tests/
├── tools/prepare_visa.py
└── main.py
```

## Usage

### Benchmark scripts

```bash
bash scripts/benchmark_few_shot.sh     # 1, 2 and 4 shots, three support draws
bash scripts/ablation.sh               # each resolution alone, and the top 1% image score
```

On Windows, use `scripts\benchmark_few_shot.ps1`. Finished categories are skipped, so an interrupted benchmark continues with the same command.

### Manual execution

Example: 1-shot MVTec AD on `bottle`:

```bash
python main.py \
    --dataset_name mvtec_ad \
    --dataset_path datasets/mvtec_ad \
    --categories bottle \
    --model_ckpt weights/model.safetensors \
    --image_res 768 \
    --k_shot 1 \
    --pca_ev 0.99 \
    --outdir results/debug_run
```

Each category gets one `k<K>.json` with image scores, thresholds and metrics, and a `maps/` folder with overlays. The mean over the categories is written to `<dataset>.csv`. `--categories reported` (the default) runs the categories of the tables below, `--categories all` runs every category.

To check the installation on the CPU without the weights, add `--dry_run`, or run the tests with `pytest` (`pip install -e .[test]`).

### Python

```python
import torch
from spantrust.core.backbone import build_backbone
from spantrust.core.detector import fit
from spantrust.core.features import two_scale_tokens
from spantrust.core.image_score import tail_score
from spantrust.core.pipeline import support_views
from spantrust.data.catalog import Record
from spantrust.data.images import load_scales

encoder = build_backbone("dinov3_vitb16", "weights/model.safetensors", "cuda")
normal = ["normal_1.png", "normal_2.png"]
model = fit([v for p in normal for v in support_views(encoder, Record(p, p), 768, 8)], device="cuda")

small, large, _ = load_scales("query.png", 768)
grid = model.score(*two_scale_tokens(encoder, small[None], large[None], 8))  # [1, 96, 96]
print(float(tail_score(grid)))
```

## Benchmark Results

All values are percentages, averaged over three support draws for SpanTrust. The evaluation covers 4 of 15 categories of MVTec AD (bottle, carpet, hazelnut, tile), 4 of 12 categories of VisA (cashew, macaroni1, pcb1, pcb2) and all 8 categories of MVTec AD 2. It is exploratory: these categories were also used during development.

On MVTec AD and VisA, the baselines are the published values for the same categories, obtained with other encoders and support images. On MVTec AD 2, they are our implementations with the same encoder and support images as SpanTrust.

### AU-PRO

| Setting    | Method        | MVTec AD | VisA     | MVTec AD 2 |
| ---------- | ------------- | -------- | -------- | ---------- |
| **1-Shot** | SubspaceAD    | 96.7     | 95.2     | 41.8       |
|            | VisionAD      | 94.6     | 91.0     | 41.0       |
|            | **SpanTrust** | **97.2** | **95.4** | **51.1**   |
| **2-Shot** | SubspaceAD    | 96.9     | 95.5     | 42.4       |
|            | VisionAD      | 94.8     | 91.4     | 42.2       |
|            | **SpanTrust** | **97.3** | **95.7** | **52.5**   |
| **4-Shot** | SubspaceAD    | 96.9     | **95.9** | 43.1       |
|            | VisionAD      | 94.9     | 91.8     | 43.2       |
|            | **SpanTrust** | **97.3** | 95.8     | **54.2**   |

AU-PRO is integrated up to a false-positive rate of 0.30, and 0.05 for MVTec AD 2.

### Pixel AUROC

| Setting    | Method        | MVTec AD | VisA     | MVTec AD 2 |
| ---------- | ------------- | -------- | -------- | ---------- |
| **1-Shot** | SubspaceAD    | 98.8     | **98.7** | 91.1       |
|            | VisionAD      | 98.2     | 98.0     | 90.1       |
|            | **SpanTrust** | **98.9** | 98.4     | **91.9**   |
| **2-Shot** | SubspaceAD    | 98.8     | **98.8** | 91.4       |
|            | VisionAD      | 98.4     | 98.1     | 90.5       |
|            | **SpanTrust** | **99.0** | 98.4     | **92.7**   |
| **4-Shot** | SubspaceAD    | 98.8     | **98.9** | 91.6       |
|            | VisionAD      | 98.5     | 98.3     | 90.6       |
|            | **SpanTrust** | **98.9** | 98.5     | **93.2**   |

### Image AUROC

| Setting    | Method                | MVTec AD | VisA     | MVTec AD 2 |
| ---------- | --------------------- | -------- | -------- | ---------- |
| **1-Shot** | SubspaceAD            | 99.4     | 92.7     | 67.7       |
|            | VisionAD              | 99.2     | **94.2** | 65.4       |
|            | **SpanTrust**, top 1% | **99.9** | 92.8     | 68.3       |
|            | **SpanTrust**         | 99.4     | 91.3     | **70.9**   |
| **2-Shot** | SubspaceAD            | 99.3     | 93.5     | 70.6       |
|            | VisionAD              | 99.6     | **95.0** | 67.1       |
|            | **SpanTrust**, top 1% | **99.8** | 94.7     | 71.0       |
|            | **SpanTrust**         | 99.5     | 93.2     | **74.3**   |
| **4-Shot** | SubspaceAD            | **99.9** | 94.5     | 72.1       |
|            | VisionAD              | 99.8     | 95.3     | 68.5       |
|            | **SpanTrust**, top 1% | **99.9** | **95.5** | 73.9       |
|            | **SpanTrust**         | 99.5     | 94.2     | **76.4**   |

Both rows of SpanTrust use the same map. The five-tail score (default) is better on MVTec AD 2 and worse on MVTec AD and VisA; `--image_score top1` selects the other one.

On a laptop GPU (NVIDIA GeForce RTX 3060, 6 GB), one image takes about 0.8 seconds at K = 1.

## Citation

```bibtex
@unpublished{ennayri_spantrust,
  title={SpanTrust: few-shot anomaly localisation by support-normalised two-resolution fusion},
  author={Ennayri, Omar and Li, Qiang},
  note={Manuscript in preparation}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). The encoder weights, the datasets and the dataset images in `assets/` keep their own licences, see [NOTICE](NOTICE).

## Acknowledgements

The explained-variance rule for the PCA rank, the 3 × 3 Gaussian and the top 1% image score follow [SubspaceAD](https://github.com/CLendering/SubspaceAD). The encoder is [DINOv3](https://github.com/facebookresearch/dinov3), loaded with [timm](https://github.com/huggingface/pytorch-image-models). The images in the figures come from MVTec AD and MVTec AD 2 (MVTec Software GmbH, CC BY-NC-SA 4.0) and [VisA](https://github.com/amazon-science/spot-diff) (Amazon, CC BY 4.0), with anomaly maps drawn over them.
