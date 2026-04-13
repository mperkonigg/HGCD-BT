import os
default_n_threads = 32
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['MKL_NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"

from .med_gcd import MedGCDLightningModule
from .med_gcd_hierarchical import MedHierarchicalGCDLightningModule
from .tree_projector import TreeProjector