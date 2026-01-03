"""This code is required to check if the model pipeline is correct or not.
It should give the  Output shape -->    : torch.Size([1, 1, 32, 32, 32])
It means torch.Size([B, C, D, H, W])
Where:

B = batch size (number of images processed together)

1 = voxel channel

32×32×32 = 3D grid"""

import torch
from src.model import ImageToVoxelModel

model = ImageToVoxelModel()

dummy_image = torch.randn(1, 3, 224, 224)
output = model(dummy_image)

print("Output shape:", output.shape)


