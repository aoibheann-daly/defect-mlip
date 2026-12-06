"""Convert a MACE training-state checkpoint (.pt) into a loadable model.

Checkpoints hold {'model': state_dict, 'optimizer': ..., 'lr_scheduler': ...}
rather than a model object, so MACECalculator can't read them directly. This
loads the run's final saved model (for the architecture), overwrites its
weights from the checkpoint, and saves a standalone model file.
"""
import sys, torch

ckpt_path, final_model_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = torch.load(final_model_path, map_location="cpu", weights_only=False)
missing, unexpected = model.load_state_dict(ck["model"], strict=False)
if missing:    print("  missing keys:", len(missing), missing[:3])
if unexpected: print("  unexpected keys:", len(unexpected), unexpected[:3])
torch.save(model, out_path)
print("wrote", out_path)
