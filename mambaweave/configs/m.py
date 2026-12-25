"""MambaWeave-M."""
_base_ = "linea_m.py"
output_dir = "output/mambaweave_m"

afat_stage = "full"
paper_decoder = "mome"
single_scale = True
dn_number = 0
weight_dict = dict(
    loss_logits=2.0, loss_line=5.0, loss_ortho=0.05, loss_recon=0.01, loss_balance=0.01
)
