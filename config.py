"""
This file contains definitions of useful data stuctures and the paths
for the datasets and data files necessary to run the code.
Things you need to change: *_ROOT that indicate the path to each dataset
"""
from os.path import join

# Output folder to save test/train npz files
DATASET_NPZ_PATH = 'data/dataset_extras'

# Output folder to store the openpose detections
# This is requires only in case you want to regenerate 
# the .npz files with the annotations.
OPENPOSE_PATH = 'datasets/openpose'

LSP_COLOR_PROCRESS = 'datasets/data/lsp-color/png_procress'
LSP_COLOR = 'datasets/data/lsp-color/png'
LSP_SKETCH = 'datasets/data/lsp-color/sketch'
SKETCH_LSP_ORIGINAL_ROOT = 'datasets/data/sketch-lsp'
SKETCH_MPI_INF_3DHP_ROOT = 'datasets/data/sketch-mpi-inf-3dhp'
SKETCH_UP_3D_ROOT = 'datasets/data/up-3d'
HU36M_ROOT = 'datasets/data/h36m'
RANDOM_MPI_SMPL = 'datasets/data/random_mpi_smpl'
RANDOM_MPII_SMPL = 'datasets/data/random_mpii_smpl'
H36M = 'datasets/data/hum3.6'
RANDOM_MPI_SKETCH_SMPL = 'datasets/data/random_mpi_smpl_sketch'

# Path to test/train npz files
DATASET_FILES = [{'sketch-lsp': join(DATASET_NPZ_PATH, 'lsp-orig-valid-sketch.npz'),
                  'sketch-mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-valid-sketch-desc.npz'),
                  'up-3d': join(DATASET_NPZ_PATH, 'up-3d-valid-canny.npz'),
                  'lsp': join(DATASET_NPZ_PATH, 'lsp-orig-valid-canny.npz'),
                  'mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-valid-canny-desc.npz'),
                  'random-mpi': join(DATASET_NPZ_PATH, 'random-mpi-canny-valid.npz'),
                  'random-mpii': join(DATASET_NPZ_PATH, 'random-mpii-canny-valid-desc.npz'),
                  'random-mpi-sketch': join(DATASET_NPZ_PATH, 'random-mpi-valid-sketch-fin-desc.npz')
                  },
                 {'sketch-mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-train-sketch-desc.npz'),
                  'up-3d': join(DATASET_NPZ_PATH, 'up-3d-train-canny-desc.npz'),
                  'mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-train-canny-desc.npz'),
                  'random-mpi': join(DATASET_NPZ_PATH, 'random-mpi-canny-train.npz'),
                  'random-mpii': join(DATASET_NPZ_PATH, 'random-mpii-canny-train-desc.npz'),
                  'lsp-1': join(DATASET_NPZ_PATH,'lsp-color-train-canny.npz'),
                  'lsp-2': join(DATASET_NPZ_PATH,'lsp-color--procress-train-canny.npz'),
                  'lsp-sketch': join(DATASET_NPZ_PATH,'lsp-color-sketch-train-canny.npz'),
                  'h36m': join(DATASET_NPZ_PATH,'h36m_train.npz'),
                  'random-mpi-sketch': join(DATASET_NPZ_PATH, 'random-mpi-train-sketch-fin-desc.npz')
                  }
                 ]

POINT_FILES = [{'sketch-mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-valid-sketch-point-512.npz'),
                'up-3d': join(DATASET_NPZ_PATH, 'up-3d-valid-canny-point-512.npz'),
                'mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-valid-canny-point-512.npz'),
                'random-mpi': join(DATASET_NPZ_PATH, 'random-mpi-canny-valid-point-512.npz'),
                'random-mpii': join(DATASET_NPZ_PATH, 'random-mpii-canny-valid-point-512.npz')
                },
               {'sketch-mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-train-sketch-point-512.npz'),
                'up-3d': join(DATASET_NPZ_PATH, 'up-3d-train-canny-point-512.npz'),
                'mpi-inf-3dhp': join(DATASET_NPZ_PATH, 'mpi-inf-3dhp-train-canny-point-512.npz'),
                'random-mpi': join(DATASET_NPZ_PATH, 'random-mpi-canny-train-point-512.npz'),
                'random-mpii': join(DATASET_NPZ_PATH, 'random-mpii-canny-train-point-512.npz')
                }
               ]

DATASET_FOLDERS = {'sketch-lsp': SKETCH_LSP_ORIGINAL_ROOT,
                   'sketch-mpi-inf-3dhp': SKETCH_MPI_INF_3DHP_ROOT,
                   'lsp': SKETCH_LSP_ORIGINAL_ROOT,
                   'mpi-inf-3dhp': SKETCH_MPI_INF_3DHP_ROOT,
                   'up-3d': SKETCH_UP_3D_ROOT,
                   'random-mpi': RANDOM_MPI_SMPL,
                   'random-mpii': RANDOM_MPII_SMPL,
                   'random-mpi-sketch':RANDOM_MPI_SKETCH_SMPL,
                   'lsp-1': LSP_COLOR,
                   'lsp-2': LSP_COLOR_PROCRESS,
                   'lsp-sketch': LSP_SKETCH,
                   'h36m': H36M
                   }

CUBE_PARTS_FILE = 'data/cube_parts.npy'
JOINT_REGRESSOR_TRAIN_EXTRA = './data/J_regressor_extra.npy'
JOINT_REGRESSOR_TRAIN_EXTRA2 = './data/J_regressor_extra.npy'
JOINT_REGRESSOR_H36M = 'data/J_regressor_h36m.npy'
JOINT_REGRESSOR_24 = 'data/J_regressor_24.npy'
VERTEX_TEXTURE_FILE = 'data/vertex_texture.npy'
STATIC_FITS_DIR = 'data/static_fits'
SMPL_MEAN_PARAMS = 'data/smpl_mean_params.npz'
SMPL_MODEL_DIR = './data/smpl'
SMPL_FILE = 'data/smpl/SMPL_NEUTRAL.pkl'

"""
Each dataset uses different sets of joints.
We keep a superset of 24 joints such that we include all joints from every dataset.
If a dataset doesn't provide annotations for a specific joint, we simply ignore it.
The joints used here are:
0 - Right Ankle
1 - Right Knee
2 - Right Hip
3 - Left Hip
4 - Left Knee
5 - Left Ankle
6 - Right Wrist
7 - Right Elbow
8 - Right Shoulder
9 - Left Shoulder
10 - Left Elbow
11 - Left Wrist
12 - Neck (LSP definition)
13 - Top of Head (LSP definition)
14 - Pelvis (MPII definition)
15 - Thorax (MPII definition)
16 - Spine (Human3.6M definition)
17 - Jaw (Human3.6M definition)
18 - Head (Human3.6M definition)
19 - Nose
20 - Left Eye
21 - Right Eye
22 - Left Ear
23 - Right Ear
"""
JOINTS_IDX = [8, 5, 29, 30, 4, 7, 21, 19, 17, 16, 18, 20, 31, 32, 33, 34, 35, 36, 37, 24, 26, 25, 28, 27]
