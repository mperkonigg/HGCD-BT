from typing import Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader


class MedGCDDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        prop_train_labels: float,
        traintransforms: torch.nn.Module,
        valtransforms: torch.nn.Module,
        batch_size: int,
        num_workers: int,
    ):
        super().__init__()

        self.data_dir = data_dir
        self.prop_train_labels = prop_train_labels
        self.traintransforms = traintransforms
        self.valtransforms = valtransforms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.datasets = {}

    def setup(self, stage: Optional[str] = None):

        self.train_dataset, self.val_dataset_train, self.val_dataset_val = get_datasets( 
            self.data_dir,
            self.traintransforms,
            self.valtransforms,
            range(5), #known classes
            range(5, 10), #novel classes
            self.prop_train_labels,
        )

            
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            #drop_last=True,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    def val_dataloader(self):
        return DataLoader(
                self.val_dataset_train,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False,
                persistent_workers=True if self.num_workers > 0 else False,
            )

    def test_dataloader(self):
        return DataLoader(
                self.val_dataset_val,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False,
                persistent_workers=True if self.num_workers > 0 else False,
            )
