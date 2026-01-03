import json
from pathlib import Path
from PIL import Image
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
import torch

# -----------------------------
# 1. Paths
# -----------------------------
PIX3D_ROOT = Path("../dataset")  # adjust if needed
JSON_PATH = PIX3D_ROOT / "pix3d.json"

# -----------------------------
# 2. Load JSON
# -----------------------------
with open(JSON_PATH, "r") as f:
    annotations = json.load(f)

print(f"Total samples in JSON: {len(annotations)}")

# -----------------------------
# 3. Pick one sample (for POC)
# -----------------------------
sample = annotations[0]
category = sample["category"]
img_path = PIX3D_ROOT / sample["img"]
model_path = PIX3D_ROOT / sample["model"]

print("Category:", category)
print("Image path:", img_path)
print("Model path:", model_path)

# -----------------------------
# 4. Preprocess 2D image
# -----------------------------
# Why: CNN requires fixed size, tensor input, and normalized values for stable training
transform = transforms.Compose([
    transforms.Resize((224,224)),                   # Resize to CNN input
    transforms.ToTensor(),                           # Convert to tensor [0,1]
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])  # Scale to [-1,1]
])
image_tensor = transform(Image.open(img_path))
print("Image tensor shape:", image_tensor.shape)

# Optional: visualize preprocessed image
def imshow_tensor(tensor):
    img = tensor.permute(1,2,0).numpy()  # [H,W,C]
    img_vis = (img + 1)/2  # scale back [-1,1] to [0,1]
    plt.imshow(img_vis)
    plt.axis('off')
    plt.show()

imshow_tensor(image_tensor)

# -----------------------------
# 5. Load 3D model & voxelize
# -----------------------------
# Why: CNN will predict voxel grid, so we need voxel as target
mesh_or_scene = trimesh.load(str(model_path))
if isinstance(mesh_or_scene, trimesh.Scene):
    mesh = trimesh.util.concatenate(mesh_or_scene.dump())
else:
    mesh = mesh_or_scene

# Voxelization: convert mesh to 3D occupancy grid
voxelized = mesh.voxelized(pitch=0.05)  # smaller pitch = higher res, slower
voxel_grid = voxelized.matrix.astype(np.float32)
print("Voxel grid shape:", voxel_grid.shape)

# -----------------------------
# 6. Convert voxel grid to tensor for CNN target
# -----------------------------
voxel_tensor = torch.from_numpy(voxel_grid).unsqueeze(0)  # [1,D,H,W]
print("Voxel tensor shape:", voxel_tensor.shape)

# -----------------------------
# 7. Optional: visualize voxel grid
# -----------------------------
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
coords = np.array(np.nonzero(voxel_grid))
ax.scatter(coords[0], coords[1], coords[2], zdir='z', c='red', marker='o', s=2)
ax.set_title(f"Voxel visualization: {category}")
plt.show()
