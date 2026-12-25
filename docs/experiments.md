# Experiment notes

Train on Wireframe and evaluate the same checkpoint on both validation splits. Each image is resized to 640 × 640. The loader expects COCO-style annotation records with `category_id=0` and `line=[x1, y1, dx, dy]`. The last two fields are signed offsets. The inference API returns absolute endpoints.

## Model and loss

- [AFAT](../mambaweave/models/paper_afat.py) uses tied analysis and synthesis filters. Each feature scale has its own Transformer shared across the four bands. Orthogonality and reconstruction losses are averaged over scales.
- [MoME](../mambaweave/models/paper_mome.py) routes queries independently in each decoder layer. It preserves the encoder's score order within each expert and restores the original order before endpoint refinement. The PyTorch scan evaluates the same recurrence as a sequential state update.
- [Training](../mambaweave/models/criterion.py) uses Hungarian assignment. Focal and endpoint L1 losses have weights 2 and 5, with auxiliary supervision at the encoder and intermediate decoder layers. The orthogonality, reconstruction and gate balance weights are 0.05, 0.01 and 0.01.

The optimizer and schedules follow the corresponding LINEA variants. The default batch size is one per process and the seed is 42. MambaWeave disables denoising queries. By default training updates `checkpoint.pth` each epoch. Set `--options save_checkpoint_interval=10` to retain additional snapshots every ten epochs.

## Evaluation

- [Structural AP](../mambaweave/data/line_eval.py) uses a 128 × 128 grid. For each prediction, take the smaller sum of squared endpoint distances over both endpoint orders. A match must fall below the threshold and the target must still be unmatched. Duplicate detections count as false positives.
- Short lines are under 80 pixels, medium lines span 80 through 160 pixels, and long lines exceed 160 pixels in the 640 × 640 input. The `mamba_*` values are fractions of true positives at sAP10 routed to the Mamba expert in the last decoder layer. Empty groups have no routing fraction.
- [Corruptions](../mambaweave/tools/corruption.py) are applied before resizing. At severity 3 they include Gaussian noise (σ = 0.12), horizontal motion blur (7 pixels), JPEG compression (quality 45), defocus blur (7 × 7) and snow. Randomness depends on the seed and image ID. Avg.C averages the five corrupted sAP10 scores. The drop is clean sAP10 minus Avg.C.

The headline results in the [README](../README.md) come from the paper. Unit tests check implementation behavior and numerical consistency. They do not establish benchmark accuracy or speed.
