from multiprocessing import Lock
from typing import List, Optional

import h5py
from monai.transforms.compose import MapTransform
from torch.utils.data import Dataset
import numpy as np

def class_to_idx(all_labels):
    """Look for all the labels in the dataset.

    Creates the classes_, and class_to_idx_ attributes"""
    classes_ = sorted(set(all_labels))
    class_to_idx_ = {c: i for i, c in enumerate(classes_)}
    return class_to_idx_

class SRHHDF5Dataset(Dataset):
    def __init__(
        self,
        datasetpath: str,
        transforms: Optional[MapTransform] = None,
        in_memory: bool = True,
        restricted_classes: list[str] = None,
        classes_in_h5: list[str] = None,
        prop_train_labels=0.8,
        reset_restricted: bool=True, # we need that for eval
        gca_mode: bool=False,
        seed: int=0,
    ) -> None:
        super().__init__()

        self.in_memory = in_memory
        self.datasetpath = datasetpath
        self.transforms = transforms
        self.reset_restricted = reset_restricted
        self.gca_mode = gca_mode

        driver = "core" if self.in_memory else None
        self.data = h5py.File(self.datasetpath, "r", driver=driver)

        if restricted_classes is not None:
            class2idx = class_to_idx(classes_in_h5)
            class2idx_restrict = class_to_idx(restricted_classes) #we have to update the classes to have the restricted in the beginning

            self.restricted_classes_mapping = {class2idx[r]: class2idx_restrict[r] for r in restricted_classes}
            labelled_idx = [i for i, x in enumerate(self.data['label'][:]) if x in self.restricted_classes_mapping]

            #non_restricted = [c for c in classes_in_h5 if c not in restricted_classes]
            #for nr in non_restricted:
            #    self.restricted_classes_mapping[class2idx[nr]] = len(self.restricted_classes_mapping)

            if prop_train_labels!=1.0:
                np.random.seed(seed)
                if not self.reset_restricted or self.gca_mode:
                    temp_idx = np.random.choice(range(len(labelled_idx)), replace=False,
                                            size=(int(prop_train_labels * len(labelled_idx)),))
                    self.labelled_idx = np.array([labelled_idx[ti] for ti in temp_idx])
                else:
                    self.labelled_idx = np.random.choice(range(len(labelled_idx)), replace=False,
                                            size=(int(prop_train_labels * len(labelled_idx)),))
            else:
                self.labelled_idx = np.arange(0, len(self.data['label']))
        else:
            self.restricted_classes_mapping = None
            self.labelled_idx = np.arange(0, len(self.data['label']))


        
        self.lock = None if self.in_memory else Lock()


    def __len__(self):
        return len(self.data['label'])

    def __getitem__(self, idx):
        if self.lock is None:
            dataentry = {k: self.data[k][idx] for k in ['image', 'label']}
        else:
            with self.lock:
                dataentry = {k: self.data[k][idx] for k in ['image', 'label']}

        if self.transforms is not None:
            dataentry = self.transforms(dataentry)

        if type(dataentry) is list:
            img = [d['image'] for d in dataentry]
            dataentry=dataentry[0]
        else:
            img = dataentry['image']
        
        if self.restricted_classes_mapping is not None and self.reset_restricted:
            if dataentry['label'] in self.restricted_classes_mapping:
                label = self.restricted_classes_mapping[dataentry['label']]
                islabelled = idx in self.labelled_idx
            else:
                label = -1 # this shouldn't be used in any loss calculation
                #label = self.restricted_classes_mapping[dataentry['label']]
                islabelled = False
        else:
            label = dataentry['label']
            islabelled = idx in self.labelled_idx

        return img, label, idx, islabelled