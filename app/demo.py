import streamlit as st
import torch
from src.model import ImageToVoxelModel
from src.preprocessing import preprocess_image  # preprocessing function
from src.utils import plot_voxel                # 3D visualization helper

# ----------------- Title -----------------
st.title("2D → 3D Car Parts Reconstruction Demo")

# ----------------- Upload Image -----------------
uploaded_file = st.file_uploader(
    "Upload a 2D image (PNG/JPG) of a car part", 
    type=["png", "jpg", "jpeg"]
)

# ----------------- Load Model -----------------
@st.cache(allow_output_mutation=True)
def load_model(model_path="image_to_voxel_model.pth", device="cpu"):
    model = ImageToVoxelModel()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(device=device)

# ----------------- Predict & Visualize -----------------
if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    image_tensor = preprocess_image(uploaded_file).unsqueeze(0).to(device)

    # Predict voxel
    with torch.no_grad():
        voxel_pred = model(image_tensor)

    # Convert voxel tensor to CPU numpy
    voxel_grid = voxel_pred.squeeze().cpu().detach().numpy()

    # Plot interactive 3D voxel
    st.write("Predicted 3D Voxel Grid:")
    plot_voxel(voxel_grid, threshold=0.5)
