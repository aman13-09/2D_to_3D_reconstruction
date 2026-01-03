from src.preprocessing import Pix3DDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# -----------------------------
# 1. Create dataset and DataLoader
# -----------------------------

# Dynamically compute project root
project_root = Path(__file__).resolve().parent.parent  # 2 levels up from scripts/
dataset_path = project_root / "dataset"

# Create dataset only once
dataset = Pix3DDataset(root_dir=dataset_path, augment=True)  # or False for test
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# -----------------------------
# 2. Inspect one batch
# -----------------------------
for images, voxels in loader:
    print("Image batch shape:", images.shape)   # [B,3,224,224]
    print("Voxel batch shape:", voxels.shape)   # [B,1,D,H,W]

    # Visualize first image in batch
    img = images[0].permute(1,2,0).numpy()  # [H,W,C]
    img_vis = (img + 1)/2                    # scale back to [0,1]
    plt.imshow(img_vis)
    plt.axis('off')
    plt.title("First image in batch")
    plt.show()

    # Visualize corresponding voxel
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    coords = np.array(np.nonzero(voxels[0,0].numpy()))
    ax.scatter(coords[0], coords[1], coords[2], zdir='z', c='red', marker='o', s=2)
    ax.set_title("Voxel of first image")
    plt.show()
    
    break  # only first batch for inspection