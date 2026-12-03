from safetensors import safe_open

path = "./model/model.safetensors"

with safe_open(path, framework="pt", device="cpu") as f:
    keys = list(f.keys())

print("Number of tensors:", len(keys))
print("First 10 tensors:", keys[:10])