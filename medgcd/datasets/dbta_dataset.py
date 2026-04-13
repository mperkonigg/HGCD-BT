from lightning import LightningDataModule
import torch
from torch.utils.data import Dataset, Sampler, DataLoader
import numpy as np
import random
import h5py
from lightning import LightningDataModule
from typing import Optional
import pandas as pd
import time
from glob import glob
from sklearn.preprocessing import LabelEncoder
from datetime import timedelta
import h5py
from trident.slide_encoder_models.load import encoder_factory
from .knn import KNNDataset


class DBTATokenizerDataset(Dataset):
    def __init__(self,
                 h5_paths,
                 transforms = None):
        self.h5_paths = h5_paths

        self.idx_map = [] 
        for fi, path in enumerate(h5_paths):
            with h5py.File(path, 'r') as f:
                n = len(f['imgs'])
                self.idx_map.extend([(fi, i) for i in range(n)])
        
        self.transforms = transforms
    
    def __len__(self):
        return len(self.idx_map)
    
    def __getitem__(self, idx):
        file_idx, im_idx = self.idx_map[idx]

        with h5py.File(self.h5_paths[file_idx], 'r') as f:
            img = f['imgs'][im_idx]
        
        if self.transforms is None:
            img = torch.tensor(img, dtype=torch.float32)
        else:
            img = self.transforms(img)

        return img, file_idx


class GroupedBatchSampler(Sampler):
    def __init__(self, dataset: DBTATokenizerDataset, batch_size: int, imgs_per_file: int=4):
        assert batch_size % imgs_per_file == 0, f"Batch size {batch_size} must be a multiple of imgs_per_file {imgs_per_file}"
        self.dataset = dataset
        self.batch_size = batch_size
        self.imgs_per_file = imgs_per_file

        fid = [i[0] for i in dataset.idx_map]
        self.fid_range = {}
        for id in np.unique(fid):
            first = fid.index(id)
            last = len(fid) - 1 - fid[::-1].index(id)
            self.fid_range[id] = (first, last)        

        self.batches = self._pre_compute_batches()


    def _pre_compute_batches(self):

        start_cb = time.time()

        start_groups = time.time()
        self.all_groups = []
        for fk, fr in self.fid_range.items():
            gid_file = list(range(fr[0], fr[1]))
            random.shuffle(gid_file)
            #print(len(gid_file))
            chunks = [gid_file[i:i + self.imgs_per_file] for i in range(0, max(200, len(gid_file)- self.imgs_per_file + 1), self.imgs_per_file)]#len(gid_file) - self.imgs_per_file + 1, self.imgs_per_file)]
            self.all_groups.extend((fk, c) for c in chunks)

        random.shuffle(self.all_groups)

        end_groups = time.time()
        print('time groups', timedelta(seconds=end_groups-start_groups))

        current_files = set()
        batch = []
        batches = []

        start_batches = time.time()

        for file_idx, group in self.all_groups:
            if file_idx in current_files:
                continue  # skip, already in this batch

            batch.extend(group)
            current_files.add(file_idx)

            if len(batch) == self.batch_size:
                batches.append(batch)
                batch = []
                current_files = set()
        end_batches = time.time()

        print('time batches', timedelta(seconds=end_batches-start_batches))
        print('time cb', timedelta(seconds=end_batches-start_cb))
        return batches
    

    def __iter__(self):
        self.batches = self._pre_compute_batches()

        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)
    


class DBTATokenizerDataModule(LightningDataModule):
    def __init__(
        self,
        datadir: str,
        train_csv: str,
        #train_h5: str,
        val_csv: str,
        traintransforms: torch.nn.Module,
        batch_size: int,
        num_workers: int,
        imgs_per_file: int = 4, 
    ):
        super().__init__()

        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)
        self.train_h5s = [f"{datadir}/{uuid}.h5" for uuid in train_df.uuid.tolist()]
        self.val_h5s = [f"{datadir}/{uuid}.h5" for uuid in val_df.uuid.tolist()]

        #self.train_h5 = train_h5

        self.traintransforms = traintransforms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.imgs_per_file = imgs_per_file
        self.datasets = {}

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = DBTATokenizerDataset(self.train_h5s, self.traintransforms)
        #self.train_dataset = DBTATokenizerDataset(self.train_h5, self.traintransforms)
        self.train_batchsampler = GroupedBatchSampler(self.train_dataset, batch_size=self.batch_size)

        #self.val_dataset = DBTATokenizerDataset(self.val_h5s, self.traintransforms)
        #self.val_batchsampler = GroupedBatchSampler(self.val_dataset, batch_size=self.batch_size)

            
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=self.train_batchsampler,
            num_workers=self.num_workers,
            pin_memory=False,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    #def val_dataloader(self):
    #    return DataLoader(
    #            self.val_dataset,
    #            num_workers=self.num_workers,
    #            batch_sampler=self.val_batchsampler,
    #            pin_memory=False,
    #            persistent_workers=True if self.num_workers > 0 else False,
    #    )

class DBTAFeaturesDataset(Dataset):
    def __init__(self,
                 features_path,
                 annot_file,
                 transforms = None):
        self.features_path = features_path

        self.filelist = glob(f'{features_path}/*.pt')
        
        ids = [f.split('/')[-1][:-3] for f in self.filelist]
        annot_df = pd.read_csv(annot_file)
        diag = [annot_df[annot_df.uuid==i].iloc[0].diagnosis for i in ids] 
        encoder = LabelEncoder()
        self.classes = encoder.fit_transform(diag)   

        self.transforms = transforms
    
    def __len__(self):
        return len(self.filelist)
    
    def __getitem__(self, idx):
        features = torch.load(self.filelist[idx], weights_only=False)
        
        if self.transforms is not None:
            features = self.transforms(features)

        class_tens = torch.nn.functional.one_hot(torch.tensor(self.classes[idx]), num_classes=10)
        class_tens = class_tens.float()
        return features, class_tens



class DBTAFeaturesDataModule(LightningDataModule):
    def __init__(
        self,
        features_path: str,
        annot_file: str,
        batch_size: int,
        num_workers: int,
        transforms: torch.nn.Module=None,
    ):
        super().__init__()
        self.features_path = features_path
        self.annot_file = annot_file
        self.batch_size = batch_size
        self.num_workers=num_workers
        self.transforms = transforms

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = DBTAFeaturesDataset(self.features_path, self.annot_file)

            
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=True if self.num_workers > 0 else False,
        )

class DBTASlideGCDDataset(Dataset):
    def __init__(
        self,
        dataset_basepath: str,
        slideinfo: str,
        diagnosis_labelled: str,
        transforms: Optional[torch.nn.Sequential] = None,
        prop_train_labels=0.8,
        seed: int=1,
    ) -> None:
        super().__init__()

        self.dataset_basepath = dataset_basepath
        self.metadf = pd.read_csv(slideinfo)
        self.diagnosis_labelled = pd.read_csv(diagnosis_labelled)
        self.transforms = transforms

        unique_diag = self.diagnosis_labelled.sort_values(by=["labelled", "diagnosis"], ascending=False)["diagnosis"].tolist()
        diag_to_id = {cls: idx for idx, cls in enumerate(unique_diag)}
        self.diagnosis_labelled["diagnosis_id"] = self.diagnosis_labelled["diagnosis"].map(diag_to_id)

        self.restricted_classes_mapping = self.diagnosis_labelled[self.diagnosis_labelled.labelled].diagnosis_id.tolist()

        self.metadf = self.metadf.merge(self.diagnosis_labelled, how="inner", on="diagnosis")[["uuid", "diagnosis", "labelled", "diagnosis_id"]]
        for d in self.diagnosis_labelled.loc[self.diagnosis_labelled["labelled"], "diagnosis"]:
            indices = self.metadf[self.metadf.diagnosis == d].index.tolist()
            k = int(len(indices) * (1-prop_train_labels))
            random.seed(seed)
            flip_indices = random.sample(indices, k)
            self.metadf.loc[flip_indices, "labelled"] = False

    def __len__(self):
        return len(self.metadf)

    def __getitem__(self, idx):
        
        entry = self.metadf.iloc[idx]
        features = h5py.File(f"{self.dataset_basepath}/{entry.uuid}.h5")['features'][::]

        if self.transforms is not None:
            features = self.transforms(features)
        else:
            features = torch.Tensor(features)

        return features, entry.diagnosis_id, idx, entry.labelled
    


class DBTAPatchToSlideGCDDataset(Dataset):
    def __init__(
        self,
        dataset_basepath: str,
        slideinfo: str,
        diagnosis_labelled: str,
        transforms: Optional[torch.nn.Sequential] = None,
        prop_train_labels=0.8,
        slide_encoder: str = 'titan',
        multi_view: int = 1,
        seed: int=1,
        subset_limits: tuple[float, float]= None,
    ) -> None:
        super().__init__()

        self.dataset_basepath = dataset_basepath
        self.metadf = pd.read_csv(slideinfo)
        self.diagnosis_labelled = pd.read_csv(diagnosis_labelled)
        self.transforms = transforms

        unique_diag = self.diagnosis_labelled.sort_values(by=["labelled", "diagnosis"], ascending=False)["diagnosis"].tolist()
        diag_to_id = {cls: idx for idx, cls in enumerate(unique_diag)}
        self.diagnosis_labelled["diagnosis_id"] = self.diagnosis_labelled["diagnosis"].map(diag_to_id)

        self.restricted_classes_mapping = self.diagnosis_labelled[self.diagnosis_labelled.labelled].diagnosis_id.tolist()

        self.metadf = self.metadf.merge(self.diagnosis_labelled, how="inner", on="diagnosis")[["uuid", "diagnosis", "labelled", "diagnosis_id"]]
        for d in self.diagnosis_labelled.loc[self.diagnosis_labelled["labelled"], "diagnosis"]:
            indices = self.metadf[self.metadf.diagnosis == d].index.tolist()
            k = int(len(indices) * (1-prop_train_labels))
            random.seed(seed)
            flip_indices = random.sample(indices, k)
            self.metadf.loc[flip_indices, "labelled"] = False
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.slide_encoder = encoder_factory(slide_encoder)
        # Set the slide encoder model to device and eval
        self.slide_encoder.to(device)
        self.slide_encoder.eval()

        self.multi_view = multi_view
        if subset_limits is None:
            self.subset_limits = [1., 1.]
        else:
            self.subset_limits = subset_limits

    def __len__(self):
        return len(self.metadf)
    
    def extract_slide_features(
        self,
        patch_features_path: str,
        random_subset: tuple[float, float],
        slide_encoder: str,
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ) -> str:

        # Load patch-level features from h5 file
        with h5py.File(patch_features_path, 'r') as f:
            coords = f['coords'][:]
            patch_features = f['features'][:]
            coords_attrs = dict(f['coords'].attrs)


        if random_subset[0]!=1.0:
            fraction = np.random.uniform(random_subset[0], random_subset[1])
            # Number of samples based on that fraction
            n_samples = int(fraction * len(patch_features))
        else:
            n_samples = len(patch_features)

        # Generate random indices (without replacement)
        indices = np.random.choice(len(patch_features), size=n_samples, replace=False)

        # Apply same indices to both arrays
        patch_features = patch_features[indices]
        coords = coords[indices]

        # Convert slide_features to tensor
        patch_features = torch.from_numpy(patch_features).float().to(device)
        patch_features = patch_features.unsqueeze(0)  # Add batch dimension

        coords = torch.from_numpy(coords).to(device)
        coords = coords.unsqueeze(0)  # Add batch dimension

        # Prepare input batch dictionary
        batch = {
            'features': patch_features,
            'coords': coords,
            'attributes': coords_attrs
        }

        # Generate slide-level features
        with torch.autocast(device_type=device, enabled=(self.slide_encoder.precision != torch.float32)):
            features = self.slide_encoder(batch, device)
        features = features.float().cpu().numpy().squeeze()

        return features

    def __getitem__(self, idx):
        entry = self.metadf.iloc[idx]
        features = []
        for i in range(self.multi_view):
            feat = self.extract_slide_features(f"{self.dataset_basepath}/{entry.uuid}.h5", 
                                                random_subset=self.subset_limits, 
                                                slide_encoder="titan", device ='cuda' if torch.cuda.is_available() else 'cpu'
)

            if self.transforms is not None:
                feat = self.transforms(feat)
            else:
                feat = torch.Tensor(feat)
            features.append(feat)
        
        if self.multi_view ==1:
            features = features[0]

        return features, entry.diagnosis_id, idx, entry.labelled
    
class DBTASlideGCDDatamodule(LightningDataModule):
    def __init__(
        self,
        dataset_basepath: str,
        slideinfo_train: str,
        slideinfo_val: str,
        diagnosis_labelled: str,
        prop_train_labels: float,
        traintransforms: torch.nn.Module,
        valtransforms: Optional[torch.nn.Module]=None,
        batch_size: int=64,
        num_workers: int=8,
        seed: int=1,
        slide_encoder: str="titan",
        subset_limits: tuple[float, float]=None,
        multi_view: int=2,
        wrap_knn: bool=False,
        knn_k: int=10,
        use_train_as_val: bool=False,
    ):
        super().__init__()

        self.dataset_basepath = dataset_basepath
        self.slideinfo_train = slideinfo_train
        self.slideinfo_val = slideinfo_val
        self.diagnosis_labelled = diagnosis_labelled
        self.prop_train_labels = prop_train_labels
        self.traintransforms = traintransforms
        self.valtransforms = valtransforms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.slide_encoder = slide_encoder
        self.subset_limits = subset_limits
        self.multi_view = multi_view
        self.wrap_knn = wrap_knn
        self.knn_k = knn_k
        self.use_train_as_val = use_train_as_val

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = DBTAPatchToSlideGCDDataset(self.dataset_basepath, self.slideinfo_train,  self.diagnosis_labelled, 
                                                 self.traintransforms, prop_train_labels=self.prop_train_labels,
                                                seed=self.seed, slide_encoder=self.slide_encoder, subset_limits=self.subset_limits, multi_view=self.multi_view
                                                )
        
        if self.use_train_as_val:
            self.val_dataset = DBTASlideGCDDataset("/gpfs/data/fs72359/matthias_p/titan_dbta/20x_512px_0px_overlap/slide_features_titan/", self.slideinfo_train,  self.diagnosis_labelled, 
                                               self.valtransforms, seed=self.seed) #val dataset is not restricted
        else:
            self.val_dataset = DBTASlideGCDDataset("/gpfs/data/fs72359/matthias_p/titan_dbta/20x_512px_0px_overlap/slide_features_titan/", self.slideinfo_val,  self.diagnosis_labelled, 
                                               self.valtransforms, seed=self.seed) #val dataset is not restricted
        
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
            multiprocessing_context="spawn"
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