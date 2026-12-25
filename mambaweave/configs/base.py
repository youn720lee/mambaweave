"""Defaults shared by the four detector sizes, adapted from LINEA."""

# Input
eval_spatial_size = (640, 640)
data_aug_scales = [eval_spatial_size]
data_aug_max_size = 1333
data_aug_scales2_resize = [400, 500, 600]
data_aug_scales2_crop = [384, 600]
batch_size_train = 1
batch_size_val = 1

# HGNetv2 and hybrid encoder
pretrained = True
return_interm_indices = [1, 2, 3]
freeze_stem_only = True
feat_strides = [8, 16, 32]
pe_temperatureH = 20
pe_temperatureW = 20

# Decoder
num_queries = 1100
num_classes = 2
query_dim = 4
num_feature_levels = 3
dec_n_points = [4, 1, 1]
nheads = 8
transformer_activation = "relu"
dropout = 0.0
pre_norm = False
aux_loss = True
reg_max = 16
reg_scale = 4
dn_number = 300
dn_line_noise_scale = 1.0
dn_label_noise_ratio = 0.5

# Assignment and loss
matcher_type = "HungarianMatcher"
set_cost_class = 2.0
set_cost_lines = 5.0
criterion_type = "default"
losses = ["labels", "lines"]
focal_alpha = 0.1
weight_dict = dict(loss_logits=2.0, loss_line=5.0)

# Optimizer
betas = [0.9, 0.999]
clip_max_norm = 0.1
use_warmup = False
save_checkpoint_interval = 0
