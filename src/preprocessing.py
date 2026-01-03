# src/preprocessing.py

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

import numpy as np
from PIL import Image
import trimesh


class Pix3DDataset(Dataset):
    def __init__(
        self,   
        root_dir,
        split="train",
        split_ratio=(0.7, 0.2, 0.1),
        augment=False,
        voxelize=True,
        img_size=(224, 224),
        voxel_size=(32, 32, 32),
        seed=42,
    ):
        """ 
        Pix3D Dataset with automatic train/val/test split

        Args:
            root_dir (Path or str): dataset root
            split (str): train | val | test
            split_ratio (tuple): (train, val, test)
            augment (bool): apply augmentation (train only)
            voxelize (bool): convert mesh → voxel
            img_size (tuple): image resize size
            voxel_size (tuple): fixed voxel size
            seed (int): random seed for reproducibility
        """

         # ---------- Make root_dir absolute ----------
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_absolute():
            # Resolve relative paths based on project root
            project_root = Path(__file__).resolve().parent.parent
            self.root_dir = project_root / self.root_dir
        self.split = split
        self.augment = augment
        self.voxelize = voxelize
        self.img_size = img_size
        self.voxel_size = voxel_size

        # ---------- Load annotations ----------
        json_path = self.root_dir / "pix3d.json"
        if not json_path.exists():
            raise FileNotFoundError(f"pix3d.json not found at {json_path}")

        with open(json_path, "r") as f:
            annotations = json.load(f)

        # ---------- Shuffle & split ----------
        random.seed(seed)
        random.shuffle(annotations)

        n = len(annotations)
        train_end = int(split_ratio[0] * n)
        val_end = train_end + int(split_ratio[1] * n)

        if split == "train":
            self.samples = annotations[:train_end]
        elif split == "val":
            self.samples = annotations[train_end:val_end]
        elif split == "test":
            self.samples = annotations[val_end:]
        else:
            raise ValueError("split must be train, val, or test")

        print(f"[{split.upper()}] Samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        item = self.samples[idx]

        # =========================
        # 1️ Load & preprocess image
        # =========================
        img_path = self.root_dir / item["img"]
        image = Image.open(img_path).convert("RGB")
        image = image.resize(self.img_size) 

        # Augmentation (TRAIN ONLY)
        if self.augment:
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)

        # To tensor
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        # Normalize → [-1, 1]
        image = (image - 0.5) / 0.5

        # =========================
        # 2️ Load & voxelize mesh
        # =========================
        if self.voxelize:
            model_path = self.root_dir / item["model"]
            mesh = trimesh.load(str(model_path), force="mesh")

            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(mesh.dump())

            # Normalize mesh scale
            mesh.apply_translation(-mesh.centroid)
            mesh.apply_scale(1.0 / max(mesh.extents))

            # Voxelization
            vox = mesh.voxelized(pitch=0.05)
            voxel_grid = vox.matrix.astype(np.float32)

            # Convert to tensor
            voxel_tensor = torch.from_numpy(voxel_grid).unsqueeze(0)  # [1,D,H,W]

            # Resize voxel grid → fixed size
            voxel_tensor = F.interpolate(
                voxel_tensor.unsqueeze(0),
                size=self.voxel_size,
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)

        else:
            # Placeholder for test-time
            voxel_tensor = torch.zeros((1, *self.voxel_size))

        return image, voxel_tensor
