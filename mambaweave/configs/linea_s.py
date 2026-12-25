"""LINEA-S dimensions and learning rate schedule."""
_base_ = "base.py"
output_dir = "output/linea_s"

backbone = "HGNetv2_B1"
use_lab = True
freeze_norm = False
in_channels_encoder = [256, 512, 1024]
hidden_dim = 256
dim_feedforward = 512
expansion = 0.34
depth_mult = 0.5
feat_channels_decoder = [hidden_dim] * 3
dec_layers = 3
eval_idx = dec_layers - 1

epochs = 36
lr_drop_list = [25]
use_warmup = True
warmup_iters = 3125
lr = 0.0002
weight_decay = 0.0001
model_parameters = [
    {"params": "^(?=.*backbone)(?!.*norm|bn).*$", "lr": 0.0001},
    {"params": "^(?=.*backbone)(?=.*norm|bn).*$", "lr": 0.0001, "weight_decay": 0.0},
    {"params": "^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$", "weight_decay": 0.0},
]
