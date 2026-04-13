import h5py
import monai.transforms as mtr
import os
import numpy as np
from medgcd.datasets import SRHClassificationDataset
import torch
from typing import Collection, Hashable
import json
from PIL import Image


def append_to_hdf(filepath: str, append_dict: dict, check_same_length: bool = True):
    """Append entries to an existing hdf5 file

    Args:
        filepath (str): path to the hdf5
        append_dict (dict): dictionary with keys also present in the hdf5
        check_same_length (bool, optional): Makes sure that all entries in append_dict have the same length. Defaults to True.
    """
    with h5py.File(filepath, "a") as hf:
        hdf_keys = hf.keys()
        common_length = -1
        for k in append_dict.keys():
            assert k in hdf_keys, f"Key {k} not present in hdf5 file"
            if check_same_length:
                if common_length == -1:
                    common_length = len(append_dict[k])
                else:
                    assert (
                        len(append_dict[k]) == common_length
                    ), "When appending to hdf5, alle entries must have same length"
        if common_length > 0:
            for k in append_dict.keys():
                hf[k].resize((hf[k].shape[0] + common_length), axis=0)
                hf[k][-common_length:] = append_dict[k]

class GetThirdChannelMap(mtr.MapTransform):

    def __init__(self, keys: Collection[Hashable] | Hashable, allow_missing_keys: bool = False) -> None:
        super().__init__(keys, allow_missing_keys)

        self.subtracted_base = 5000 / 65536.0

    
    def transform_image(self, two_channel_image):
        ch2 = two_channel_image[0, :, :]
        ch3 = two_channel_image[1, :, :]
        ch1 = ch3 - ch2 + self.subtracted_base

        return torch.stack((ch1, ch2, ch3), dim=0)


    def __call__(self, data):
        for key in self.keys:
            data[key] = self.transform_image(data[key])
        return data

class GetThirdChannel(torch.nn.Module):
    """Computes the third channel of SRH image

    Compute the third channel of SRH images by subtracting CH3 and CH2. The
    channel difference is added to the subtracted_base.

    """

    def __init__(self, subtracted_base: float = 5000 / 65536.0):
        super().__init__()
        self.subtracted_base = subtracted_base

    def __call__(self, two_channel_image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            two_channel_image: a 2 channel np array in the shape H * W * 2
            subtracted_base: an integer to be added to (CH3 - CH2)

        Returns:
            A 3 channel np array in the shape H * W * 3
        """
        ch2 = two_channel_image[0, :, :]
        ch3 = two_channel_image[1, :, :]
        ch1 = ch3 - ch2 + self.subtracted_base

        return torch.stack((ch1, ch2, ch3), dim=0)

def create_srh_hdf5(filepath, force_overwrite=False, width=300, channels=3):
    if os.path.exists(filepath) and not force_overwrite:
        raise Exception(f"{filepath} exists already. Set force_overwrite to overwrite")
    with h5py.File(filepath, "w") as hf:
        hf.create_dataset(
            "image",
            data=np.empty((0, channels, width, width)),
            dtype="float16",
            compression="lzf",
            chunks=(1, 3, width, width),
            maxshape=(None, 3, width, width),
        )
        hf.create_dataset(
            "label",
            (0,),
            dtype="u1",
            compression="lzf",
            maxshape=(None,),
        )
        hf.create_dataset(
            "orig_path",
            (0,),
            dtype=h5py.special_dtype(vlen=str),
            compression="lzf",
            chunks=True,
            maxshape=(None,),
        )


def prepare_opensrh_h5(h5_path, data_path, transforms, override_h5=False, subset="train", restrict_classes=None, get_all_patches=False):
    if os.path.exists(h5_path):
        if override_h5:
            create_srh_hdf5(h5_path, channels=3, force_overwrite=True)

        with h5py.File(h5_path, 'r') as data:
            prev_lst = [d.decode() for d in data["orig_path"]]
    else:
        prev_lst = []
        create_srh_hdf5(h5_path, channels=3)


    ds = SRHClassificationDataset(data_path, subset, restrict_classes=restrict_classes, transform=transforms, already_processed=prev_lst, get_all_patches=get_all_patches)
    with open(h5_path[:-3]+".json", "w") as f:
        json.dump(ds.class_to_idx_, f)

    
    for i, dat in enumerate(ds):
        while dat["image"]:
            dat = ds[i]
        
        if dat["image"] is not None:
            append = {"image": [dat["image"].numpy().astype('float16')],
                    "label": [dat["label"]],
                    "orig_path": dat["path"]}
        
            try:
                append_to_hdf(h5_path, append)
                append_success = True
            except Exception as e:
                error_retry -= 1