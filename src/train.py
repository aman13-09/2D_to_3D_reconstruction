if __name__ == "__main__":
    import sys
    from pathlib import Path

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    # --------------------------
    # 0️⃣ Flexible imports
    # --------------------------
    project_root = Path(__file__).resolve().parent.parent
    sys.path.append(str(project_root))

    from src.preprocessing import Pix3DDataset
    from src.model import ImageToVoxelModel

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt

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
    # 2️⃣ Load datasets
    # --------------------------
    train_dataset = Pix3DDataset(
        root_dir=str(project_root / "dataset"),
        split="train",
        augment=True
    )

    val_dataset = Pix3DDataset(
        root_dir=str(project_root / "dataset"),
        split="val",
        augment=False
    )

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)

    # --------------------------
    # 3️⃣ Initialize model
    # --------------------------
    model = ImageToVoxelModel().to(device)

    # --------------------------
    # 4️⃣ Loss & optimizer
    # --------------------------
    pos_weight = torch.tensor([5.0]).to(device)  # handle sparse voxels
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # --------------------------
    # 5️⃣ Visualization function
    # --------------------------
    def visualize_voxel(voxel_tensor, threshold=0.5):
        if isinstance(voxel_tensor, torch.Tensor):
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
    # 6️⃣ Training loop with validation
    # --------------------------
    num_epochs = 20

    for epoch in range(num_epochs):
        # --- Training ---
        model.train()
        total_train_loss = 0.0
        for images, voxels in train_loader:
            images, voxels = images.to(device), voxels.to(device)

            preds = model(images)
            loss = criterion(preds, voxels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # Step the learning rate scheduler
        scheduler.step()

        # --- Validation ---
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for images, voxels in val_loader:
                images, voxels = images.to(device), voxels.to(device)
                preds = model(images)
                total_val_loss += criterion(preds, voxels).item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")

        # -----------------------------
        # Save checkpoint
        # -----------------------------
        checkpoint_path = checkpoint_dir / f"model_epoch_{epoch+1}.pth"
        torch.save(model.state_dict(), checkpoint_path)

        # Visualize first sample from last validation batch
        sample_pred = torch.sigmoid(preds[0])
        visualize_voxel(sample_pred, threshold=0.5)
