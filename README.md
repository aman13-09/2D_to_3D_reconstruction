## To get PIX3D dataset , clone the repo
git clone https://github.com/xingyuansun/pix3d.git
cd pix3d

#### Download the dataset
chmod +x download_dataset.sh
./download_dataset.sh

## Move downloaded dataset to your repository
mv ~/pix3d ~/2D_to_3D_reconstruction/dataset/pix3d

##  Create and Activate Environment
python -m venv env
source env/bin/activate

##  Install Dependencies
pip install -r requirements.txt


## Repository Structure
2D_to_3D_reconstruction/
│
├─ dataset/                 # Pix3D or your own 2D-3D dataset
│
├─ src/                     # Core ML code
│   ├─ model.py             # CNN → Voxel model
│   ├─ preprocessing.py     # Pix3DDataset, augmentation
│   ├─ train.py             # Training loop
│   └─ utils.py             # Any helper functions
│
├─ scripts/                 # One-off scripts / tests
│   └─ inspect_pix3d.py
│
├─ app/                     # Streamlit / demo code
│   └─ demo.py              # Streamlit app for 2D → 3D visualization
│
├─ requirements.txt         # All dependencies
└─ README.md



## Execution commands
#### From same directory
python test_loader.py
#### From root directory
python -m scripts.test_loader



## Some important keywords:
Voxelize: voxelize means to convert a 3D object or scene, often from a continuous format like a mesh or point cloud, into a discrete grid of tiny cubes called voxels (3D pixels)
Mesh: A mesh is the 3D shape of your object (vertices + faces). We read the mesh from .obj and convert it to voxels so the CNN can learn 3D reconstruction from 2D images.
Trimesh library : It is a powerful Python library for working with 3D triangular meshes, used for loading, manipulating, analyzing, and visualizing them, with a strong focus on watertight surfaces for applications like 3D printing, robotics, and computer graphics.


## Convert images to PyTorch tensors
PyTorch models cannot directly use PIL images or NumPy arrays as input.
PyTorch expects tensors, which are multi-dimensional arrays with type torch.float32 (or similar).
Tensors allow GPU acceleration and are compatible with PyTorch layers (Conv2d, Linear, etc.).


## SOme notes:
•  All tensors in the batch must have exactly the same shape.
•  In your case:
•	Sample 0 voxel tensor → [1,13,17,13]
•	Sample 1 voxel tensor → [1,19,9,5]
•  Shapes don’t match, so PyTorch fails to stack them.
    
## 2D → 3D workflow (with voxel resizing)
1️⃣ Split the dataset first

Decide which images go to train / validation / test

Ensures no data leakage; model never sees test data during training

2️⃣ Apply preprocessing
Train set

2D images:

Resize (e.g., 224×224)

Normalize pixel values (e.g., [-1,1])

Random augmentations (flips, rotations, color jitter, etc.)

3D voxel labels:

Voxelize 3D models (convert mesh → voxel grid)

Resize voxel grid to fixed size (e.g., 32×32×32) → ensures all training labels are same shape

Validation set

2D images:

Resize, normalize

No random augmentations

3D voxel labels:

Voxelize meshes

Resize voxel grid to same fixed size as train set

Test set

2D images:

Resize, normalize (same as train/val)

No augmentations

3D voxel labels: optional

Only voxelize/resize if you want quantitative evaluation (IoU, accuracy)

Otherwise, model outputs can be visualized directly

###### Streamlit  ###### 
Run from porject root : streamlit run app/demo.py

### Explanations:

Streamlit basics

st.title() → App title

st.file_uploader() → lets users upload 2D images

st.image() → shows the uploaded image

Model loading

@st.cache(allow_output_mutation=True) → caches the model so it doesn’t reload on every action

Loads your trained .pth weights

Device selection

Uses Apple MPS GPU if available, otherwise CPU

Preprocessing

Must match training preprocessing (resize, normalize, tensor conversion)

preprocess_image() should be from your src.preprocessing utilities

Prediction

model(image_tensor) outputs voxel grid [1,1,D,H,W]

detach().cpu().numpy() converts to NumPy for visualization

Visualization

plot_voxel() can use matplotlib or plotly for interactive 3D

threshold=0.5 to binarize voxels (1=occupied, 0=empty)