import torch
import json

path = r"C:\Users\lahar\CUDA_Projects\lora_llm_best.pt"
data = torch.load(path, map_location="cpu")

summary = {}

# basic metadata
summary["epoch"] = data.get("epoch", None)
summary["loss"] = float(data.get("loss", 0.0))

# model weights summary
model_sd = data.get("model_state_dict", {})
summary["model_layers"] = {
    k: {"shape": tuple(v.shape), "dtype": str(v.dtype), "numel": v.numel()}
    for k, v in model_sd.items()
}

# optimizer info (optional)
if "optimizer_state_dict" in data:
    summary["optimizer_state_dict_keys"] = list(data["optimizer_state_dict"].keys())

# save to JSON file
with open("checkpoint_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
