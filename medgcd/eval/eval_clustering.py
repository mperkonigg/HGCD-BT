import os
default_n_threads = 32
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['MKL_NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"

import torch
import numpy as np
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from trainer_utils import parse_config
from medgcd.clustering import SemiSupKMeans
import os
import pickle
import pandas as pd
import random
from collections.abc import Mapping

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def update_deep(d, u):
    for k, v in u.items():
        if not isinstance(d, Mapping):
            d = u
        elif isinstance(v, Mapping):
            r = update_deep(d.get(k, {}), v)
            d[k] = r
        else:
            d[k] = u[k]

    return d

def collect_features(model, dataloader, device=torch.device('cuda'), norm=True):
    model.eval()

    feats = []
    labels = []
    for batch in dataloader:
        imgs, label, _, is_labelled = batch
        imgs = imgs.to(device)

        feats.extend(model(imgs))
        labels.extend(label.cpu().numpy())
    
    feats = torch.concat(feats)
    
    if norm:
        feats = torch.nn.functional.normalize(feats, dim=-1)

    return feats.cpu().numpy(), labels
        

@torch.no_grad()
def test_kmeans(features, labels, train_classes, k=10):

    kmeans = KMeans(n_clusters=k, random_state=0).fit(features)
    preds = kmeans.labels_

    return accs_from_preds(labels, preds, train_classes)


def accs_from_preds(labels, preds, train_classes):

    mask = np.array([l in train_classes for l in labels])
    old_classes_gt = set(labels[mask])
    new_classes_gt = set(labels[~mask])

    dim = max(preds.max(), labels.max()) + 1

    w = np.zeros((dim, dim), dtype=int)
    for yp, yt in zip(preds, labels):
        w[yp, yt] += 1

    ind = linear_sum_assignment(w.max() - w)
    ind = np.vstack(ind).T

    ind_map = {j: i for i, j in ind}
    total_acc = sum([w[i, j] for i, j in ind]) * 1.0 / labels.size

    old_acc = 0
    total_old_instances = 0
    for i in old_classes_gt:
        old_acc += w[ind_map[i], i]
        total_old_instances += sum(w[:, i])
    if total_old_instances:
        old_acc /= total_old_instances

    new_acc = 0
    total_new_instances = 0
    for i in new_classes_gt:
        new_acc += w[ind_map[i], i]
        total_new_instances += sum(w[:, i])
    if total_new_instances:
        new_acc /= total_new_instances


    return total_acc, old_acc, new_acc


def fit_predict_semikmeans(feats, labels, labelled_idx, feats_val=None, k_kmeans=7, return_all_preds=False):
    if type(feats) is list:
        feats = torch.stack(feats)
    feats = torch.nn.functional.normalize(feats, dim=-1).numpy()        

    labels = np.array(labels)

    features_labelled = feats[labelled_idx]
    labels_labelled = labels[labelled_idx]

    features_unlabelled= np.array([f for i, f in enumerate(feats) if i not in labelled_idx])
    labels_unlabelled= np.array([l for i, l in enumerate(labels) if i not in labelled_idx])


    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    kmeans = SemiSupKMeans(k=k_kmeans, tolerance=1e-4, max_iterations=10, init='k-means++',
                            n_init=10, random_state=None, n_jobs=None, pairwise_batch_size=1024, mode=None)

    l_feats, u_feats, l_targets, u_targets = (torch.from_numpy(x).to(device) for
                                                x in (features_labelled, features_unlabelled, labels_labelled, labels_unlabelled))

    print(l_feats.shape, u_feats.shape, l_targets.shape)
    kmeans.fit_mix(u_feats, l_feats, l_targets)
    all_preds = kmeans.labels_.cpu().numpy()
    u_targets = u_targets.cpu().numpy()

    l_num = len(l_targets)
    u_preds = all_preds[l_num:]

    #predict val dataloader
    if feats_val is not None:
        feats_val = torch.stack(feats_val)
        feats_val = torch.nn.functional.normalize(feats_val, dim=-1).numpy()
        val_preds = kmeans.predict(feats_val, device=device)

        return u_preds, u_targets, val_preds
    return u_preds, u_targets

def class_to_idx(all_labels):
    """Look for all the labels in the dataset.

    Creates the classes_, and class_to_idx_ attributes"""
    classes_ = sorted(set(all_labels))
    class_to_idx_ = {c: i for i, c in enumerate(classes_)}
    return class_to_idx_


def get_labelled_idx_random(labels, classes_in_h5 = ["hgg", "lgg", "mening", "metast", "normal", "pituita", "schwan"], restricted_classes = ["hgg", "mening", "metast", "normal"], seed=0):

    class2idx = class_to_idx(classes_in_h5)
    class2idx_restrict = class_to_idx(restricted_classes) #we have to update the classes to have the restricted in the beginning

    restricted_classes_mapping = {class2idx[r]: class2idx_restrict[r] for r in restricted_classes}
    labelled_idx = [i for i, x in enumerate(labels) if x in restricted_classes_mapping]


    np.random.seed(seed)
    labelled_idx = np.array(sorted(np.random.choice(range(len(labelled_idx)), replace=False,
                                size=(int(0.5 * len(labelled_idx)),))))
    
    return labelled_idx


def accs_from_yaml(config_file, dl, val_dl=None, random_labelled_idx=False, device=torch.device('cuda'), use_cache=False, save_preds=False):
    trainer = parse_config(config_file)
    model = trainer.load_model()
    model.to(device)
    model.eval()
    feats = []
    labels = []
    is_lab = []

    val_feats = []
    val_labels = []

    with torch.no_grad():

    
        for batch in dl:
            imgs, label, idx, is_labelled = batch
            labels.extend(label.detach().numpy())
            if type(imgs) is list:
                out = model(imgs[0].to(device)).detach().cpu() # only one view is enough, actually it should be without transform...
            else:
                out = model(imgs.to(device)).detach().cpu()
            feats.extend(out)
            is_lab.extend(is_labelled.detach().numpy())

        val_cache_f = f"{trainer.output_path}/val_features.pkl"
        val_cache_labels = f"{trainer.output_path}/val_labels.pkl"

        if use_cache and os.path.exists(val_cache_f):
            with open(val_cache_f, 'rb') as f:
                val_feats = pickle.load(f)
            with open(val_cache_labels, 'rb') as f:
                val_labels = pickle.load(f)

        else:
            if val_dl is not None:
                for batch in val_dl:
                    imgs, label, idx, is_labelled = batch
                    val_labels.extend(label.detach().numpy())
                    if type(imgs) is list:
                        out = model(imgs[0].to(device)).detach().cpu() # only one view is enough, actually it should be without transform...
                    else:
                        out = model(imgs.to(device)).detach().cpu()
                    val_feats.extend(out)
                if use_cache:
                    with open(val_cache_f, 'wb') as f:
                        pickle.dump(val_feats, f)
                    with open(val_cache_labels, 'wb') as f:
                        pickle.dump(val_labels, f)
    
    if random_labelled_idx:
        labelled_idx = get_labelled_idx_random(labels, seed=0)
    else:
        labelled_idx = np.where(is_lab)[0]

    if val_dl is not None:
        val_labels = np.array(val_labels)
        u_preds, u_targets, val_preds  = fit_predict_semikmeans(feats, labels, labelled_idx, feats_val=val_feats)
        if save_preds:
            pd.DataFrame({"target": u_targets, "pred": u_preds}).to_csv(f"{trainer.output_path}/unlabelled_res.csv")
            pd.DataFrame({"target": val_labels, "pred": val_preds.cpu().numpy()}).to_csv(f"{trainer.output_path}/val_res.csv")

        accs_unlabelled = accs_from_preds(u_targets, u_preds, train_classes=[0, 2, 3, 4])
        accs_val = accs_from_preds(val_labels, val_preds, train_classes=[0, 2, 3, 4])

        accs_overall = accs_from_preds(np.concatenate([u_targets, val_labels]), np.concatenate([u_preds, val_preds.cpu().numpy()]),train_classes=[0, 2, 3, 4])

        return accs_unlabelled, accs_val, accs_overall
    else:
        u_preds, u_targets  = fit_predict_semikmeans(feats, labels, labelled_idx)
        if save_preds:
            pd.DataFrame({"target": u_targets, "pred": u_preds}).to_csv(f"{trainer.output_path}/unlabelled_res.csv")


        return accs_from_preds(u_targets, u_preds, train_classes=[0, 2, 3, 4])