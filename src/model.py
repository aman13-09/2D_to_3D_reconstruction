# src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

## Encoder: 2D Image → Latent Vector
"""What this does:

Gradually reduces image size    

Extracts higher-level features

Produces a 512-dimensional understanding"""
class EncoderCNN(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()

        # Input: [B, 3, 224, 224]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # [B,32,112,112]
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # [B,64,56,56]
            nn.ReLU(),      

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),# [B,128,28,28]
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),# [B,256,14,14]
            nn.ReLU(),

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),# [B,512,7,7]
            nn.ReLU(),
        )

        # Fully connected layer
        self.fc = nn.Linear(512 * 7 * 7, latent_dim)

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)   # Flatten
        latent = self.fc(x)
        return latent
    
## Decoder: Latent Vector → 3D Voxel Grid
"""Why Sigmoid?

Each voxel represents probability of occupancy

1 → occupied

0 → empty"""

class DecoderVoxel(nn.Module):
    def __init__(self, latent_dim=512, voxel_size=32):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 256 * 4 * 4 * 4)

        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1), # 8³
            nn.ReLU(),

            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),  # 16³
            nn.ReLU(),

            nn.ConvTranspose3d(64, 1, kernel_size=4, stride=2, padding=1),    # 32³
            nn.Sigmoid()  # Output between 0 and 1
        )

    def forward(self, latent):
        x = self.fc(latent)
        x = x.view(-1, 256, 4, 4, 4)
        voxels = self.deconv_layers(x)
        return voxels

### Full Model: Image → Voxels
class ImageToVoxelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = EncoderCNN()
        self.decoder = DecoderVoxel()

    def forward(self, images):
        latent = self.encoder(images)
        voxels = self.decoder(latent)
        return voxels

