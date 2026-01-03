if __name__ == "__main__":
    import sys
    from pathlib import Path
    import torch
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt

    # --------------------------
    # 0️⃣ Flexible imports
    # --------------------------
    project_root = Path(__file__).resolve().parent.parent
    sys.path.append(str(project_root))

    from src.preprocessing import Pix3DDataset
    from src.model import ImageToVoxelModel

    # --------------------------
    # 1️⃣ Device selection
    # --------------------------
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS GPU")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # --------------------------
    # 2️⃣ Load test dataset
    # --------------------------
    test_dataset = Pix3DDataset(root_dir=project_root / "dataset", split="test", augment=False)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=2)

    # --------------------------
    # 3️⃣ Load trained model
    # --------------------------
    model = ImageToVoxelModel()
    checkpoint_path = project_root / "saved_models/best_model.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    # --------------------------
    # 4️⃣ Voxel visualization function
    # --------------------------
    def visualize_voxel(voxel_tensor, threshold=0.5):
        voxel_tensor = voxel_tensor.detach().squeeze().cpu().numpy()
        voxels = voxel_tensor > threshold
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        x, y, z = voxels.nonzero()
        ax.scatter(x, y, z, zdir='z', c='red', marker='o', alpha=0.6, s=10)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Predicted Voxel Grid')
        plt.show()

    # --------------------------
    # 5️⃣ Evaluation loop
    # --------------------------
    criterion = torch.nn.BCEWithLogitsLoss()
    total_loss = 0.0

    with torch.no_grad():
        for images, voxels in test_loader:
            images, voxels = images.to(device), voxels.to(device)
            preds = model(images)
            total_loss += criterion(preds, voxels).item()

        avg_loss = total_loss / len(test_loader)
        print(f"Average Test Loss: {avg_loss:.4f}")

        # Visualize the first predicted voxel from the last batch
        visualize_voxel(torch.sigmoid(preds[0]))
