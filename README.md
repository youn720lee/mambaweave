<div align="center">

<h1>MambaWeave (WACV 2027)</h1>

<h3>Not All Lines Are Equal: Input-Adaptive Line Segment Detection</h3>

<p>
<b>Younkwan Lee</b> &nbsp;·&nbsp; <b>Jueun Ko</b><br>
Global Technology Research, Samsung Electronics
</p>

<p>
<a href="https://youn720lee.github.io/mambaweave/"><img src="https://img.shields.io/badge/Project-Page-1f9d55?style=for-the-badge" alt="Project page"></a>
<a href="https://youn720lee.github.io/mambaweave/assets/MambaWeave.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge" alt="Paper"></a>
<a href="https://youn720lee.github.io/mambaweave/assets/MambaWeave-poster.pdf"><img src="https://img.shields.io/badge/Poster-PDF-376da3?style=for-the-badge" alt="Poster"></a>
</p>

<table>
<tr>
<td align="center" width="33%"><img src="docs/assets/wireframe-motion.png" alt="A Wireframe kitchen image with motion blur"><br>Motion blur</td>
<td align="center" width="33%"><img src="docs/assets/linea.svg" alt="Line segments detected by LINEA-L"><br>LINEA-L</td>
<td align="center" width="33%"><img src="docs/assets/mamba.svg" alt="Line segments detected by MambaWeave-L"><br><b>MambaWeave-L</b></td>
</tr>
</table>
<sub>Wireframe · confidence &gt; 0.40 · MambaWeave-L fine-tuned from LINEA-L for 256 steps. <a href="https://youn720lee.github.io/mambaweave/#comparisons">Qualitative comparisons</a></sub>

</div>

> **TL;DR** &nbsp; MambaWeave adapts to image noise and to the geometry of each line. On long Wireframe segments, it scores 67.6 sAP<sup>10</sup>, up from 55.1 for LINEA.

## 🔍 How it works

1. **Refine image features.** The Adaptive Frequency-Aware Transformer (AFAT) separates each feature map into four wavelet bands and refines directional edges before reconstruction.
2. **Route line queries.** The Mixture of Mamba-enhanced Experts (MoME) uses each query and its endpoints to choose between self-attention and bidirectional Mamba. The gate learns without line-length labels.
3. **Update endpoints.** Both experts share deformable line attention. Each decoder layer samples features along a candidate line and updates its endpoints and confidence.

<details>
<summary><b>View the MambaWeave-L architecture</b></summary>

![MambaWeave-L architecture with AFAT and MoME](https://youn720lee.github.io/mambaweave/assets/architecture.png)

</details>

## 📊 Results

| Model | Wireframe sAP<sup>10</sup> | YorkUrban sAP<sup>10</sup> | GFLOPs | FPS |
|:---|---:|---:|---:|---:|
| MambaWeave-N | 69.5 | 31.8 | 29.4 | **180.3** |
| MambaWeave-S | 71.0 | 33.0 | 53.8 | 115.2 |
| MambaWeave-M | 72.8 | 35.2 | 56.0 | 75.4 |
| MambaWeave-L | **73.8** | **35.8** | 163.5 | 45.1 |

The paper reports these results at 640 × 640 and measures speed in FP16 on an RTX 3090. This release includes the training and evaluation code. **Trained MambaWeave checkpoints are not included.**

## 🚀 Use MambaWeave

Install with Python 3.10+ and a [PyTorch build](https://pytorch.org/get-started/locally/) for your device.

```bash
python -m pip install git+https://github.com/youn720lee/mambaweave.git
```

After training, load the checkpoint for the matching variant (`n`, `s`, `m` or `l`).

```python
from PIL import Image
from mambaweave import build_model, predict

model = build_model("n", checkpoint="output/mambaweave_n/checkpoint.pth")
result = predict(model, Image.open("image.jpg"), threshold=0.4)
lines, scores = result["lines"], result["scores"]  # (N, 4), (N,)
```

Each row holds `[x1, y1, x2, y2]` in original image pixels. Pass `device="cuda"` to `build_model` for GPU inference. The default scan runs in PyTorch without custom CUDA extensions.

## 🧪 Reproducing the paper

```bash
git clone https://github.com/youn720lee/mambaweave.git
cd mambaweave
python -m pip install -e .
python -m unittest discover -s tests -v
```

<details>
<summary><b>Data and training</b></summary>

Extract the LINEA archives for [Wireframe](https://github.com/SebastianJanampa/storage/releases/download/v1.0.0/wireframe_processed.zip) and [YorkUrban](https://github.com/SebastianJanampa/storage/releases/download/v1.0.0/york_processed.zip) into `data/`.

```text
data/
├── wireframe_processed/
│   ├── train2017/
│   ├── val2017/
│   └── annotations/lines_{train,val}2017.json
└── york_processed/
    ├── val2017/
    └── annotations/lines_val2017.json
```

Training uses the ImageNet-pretrained HGNetv2 backbone by default. For an offline run from scratch, add `--options pretrained=False`.

```bash
python -m mambaweave.train -c n --coco_path data/wireframe_processed
```

Use `--amp` for mixed precision on CUDA. To continue training, add `--resume output/mambaweave_n/checkpoint.pth`. Each variant has its own [configuration](mambaweave/configs).

</details>

<details>
<summary><b>Evaluation, robustness and image inference</b></summary>

```bash
ckpt=output/mambaweave_n/checkpoint.pth
for ds in wireframe york; do
  python -m mambaweave.train -c n --eval --resume "$ckpt" \
    --coco_path "data/${ds}_processed" \
    --options corruption=all severity=3 "output_dir=output/eval/$ds"
done

python examples/predict.py docs/assets/wireframe-motion.png --variant n --checkpoint "$ckpt"
```

The evaluation writes `results.json` for each condition and `summary.json` for the clean score, mean corrupted sAP<sup>10</sup> and drop. Omit `corruption=all severity=3` for clean evaluation only. The image example writes `output/detections.png`.

</details>

<details>
<summary><b>Ablations and implementation notes</b></summary>

Append these settings to the training command and use a separate `output_dir` for each run.

| Experiment | Options |
|---|---|
| Transformer only | `--options afat_stage=None paper_decoder=transformer` |
| Bidirectional Mamba only | `--options afat_stage=None paper_decoder=mamba` |
| Two Transformer experts | `--options afat_stage=None paper_decoder=moe` |
| MoME only | `--options afat_stage=None paper_decoder=mome` |
| AFAT only | `--options afat_stage=full paper_decoder=transformer` |

For the incremental AFAT study, keep the Transformer decoder and set `afat_stage` to `wavelet`, `channel`, `line` or `full`. See [implementation details](docs/experiments.md) for the loss, matching rules and evaluation protocol.

</details>

## 📝 Citation

```bibtex
@inproceedings{lee2027not,
  title={Not All Lines Are Equal: Input-Adaptive Line Segment Detection},
  author={Lee, Younkwan and Ko, Jueun},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={4553--4562},
  year={2027}
}
```

## 🙏 Acknowledgements

We build on [LINEA](https://github.com/SebastianJanampa/LINEA), [D-FINE](https://github.com/Peterande/D-FINE) and [Mamba](https://github.com/state-spaces/mamba). We thank the [Wireframe](https://github.com/huangkuns/wireframe) and [YorkUrban](https://www.elderlab.yorku.ca/resources/york-urban-line-segment-database-information/) authors for their datasets. See [NOTICE](NOTICE) for attribution.
