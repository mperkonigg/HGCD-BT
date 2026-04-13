from typing import Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from medgcd.datasets import SRHHDF5Dataset
from .knn import KNNDataset

class MedGCDDataModuleH5(LightningDataModule):
    def __init__(
        self,
        train_h5: str,
        val_h5: str,
        prop_train_labels: float,
        traintransforms: torch.nn.Module,
        valtransforms: torch.nn.Module,
        batch_size: int,
        num_workers: int,
        restricted_classes: list[str]=None,
        classes_in_h5: list[str]=["hgg", "lgg", "mening", "metast", "normal", "pituita", "schwan"],
        seed: int=0,
        wrap_knn: bool=False,
        knn_k: int=None,
        reset_restricted: bool=True,
        use_train_as_val: bool=False,
        gca_mode: bool=False,
    ):
        super().__init__()

        self.train_h5 = train_h5
        self.val_h5 = val_h5
        self.prop_train_labels = prop_train_labels
        self.traintransforms = traintransforms
        self.valtransforms = valtransforms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.restricted_classes = restricted_classes
        self.classes_in_h5 = classes_in_h5
        self.seed = seed
        self.wrap_knn = wrap_knn
        self.knn_k = knn_k
        self.reset_restricted = reset_restricted
        self.use_train_as_val = use_train_as_val
        self.gca_mode = gca_mode

    def setup(self, stage: Optional[str] = None):
        
        if stage=='test':
            self.train_dataset = SRHHDF5Dataset(self.train_h5, self.valtransforms, in_memory=False, 
                                                restricted_classes=self.restricted_classes, classes_in_h5=self.classes_in_h5,
                                                prop_train_labels=self.prop_train_labels,
                                                seed=self.seed, reset_restricted=self.reset_restricted, gca_mode=self.gca_mode
                                                )
            
            self.val_dataset = SRHHDF5Dataset(self.val_h5, self.valtransforms, in_memory=False, seed=self.seed)
            
        else:

            self.train_dataset = SRHHDF5Dataset(self.train_h5, self.traintransforms, in_memory=False, 
                                                restricted_classes=self.restricted_classes, classes_in_h5=self.classes_in_h5,
                                                prop_train_labels=self.prop_train_labels,
                                                seed=self.seed, reset_restricted=self.reset_restricted, gca_mode=self.gca_mode
                                                )
            
            if self.use_train_as_val:
                self.val_dataset = SRHHDF5Dataset(self.train_h5, self.valtransforms, in_memory=False, 
                                                            seed=self.seed, gca_mode=self.gca_mode
                                                            )
            else:
                self.val_dataset = SRHHDF5Dataset(self.val_h5, self.valtransforms, in_memory=False, seed=self.seed) #val dataset is not restricted

            if self.wrap_knn:
                self.train_dataset = KNNDataset(self.train_dataset, num_neighbors=self.knn_k)
                self.val_dataset = KNNDataset(self.val_dataset, num_neighbors=self.knn_k)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    def val_dataloader(self):
        return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False,
                persistent_workers=True if self.num_workers > 0 else False,
            )