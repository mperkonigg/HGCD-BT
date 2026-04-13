from typing import Callable

import torch
from medgcd.losses import tree_loss
from medgcd.models import MedGCDLightningModule



class MedHierarchicalGCDLightningModule(MedGCDLightningModule):
    def __init__(
        self,
        model: torch.nn.Module,
        projectors: list[torch.nn.Module],
        optimizer: torch.optim.Optimizer | dict,
        loss: torch.nn.Module,
        scheduler: torch.optim.lr_scheduler.LRScheduler = None,
        metrics: list[torch.nn.Module | Callable] = [],
        seed: int=0,
        sup_con_weight: float=0.35,
        model_pretrain_path: str=None,
        grad_from_block: int=11,
        k_gt: int=7,
        tree_level: int = 3,
        warmup_epochs: int =50,
        semi_sup_tree_loss: bool=True,
        use_contrastive_loss: bool=True,
        weight_contrastive: float=1.0,
        tree_reg_weight: float=None,
        use_kl_reg_loss: bool=False,
    ):
        """_summary_

        Args:
            model (torch.nn.Module): _description_
            optimizer (torch.optim.Optimizer | dict): _description_
            loss (torch.nn.Module): _description_
            scheduler (torch.optim.lr_scheduler.LRScheduler, optional): _description_. Defaults to None.
            metrics (list[torch.nn.Module  |  Callable], optional): _description_. Defaults to [].
            seed (int, optional): _description_. Defaults to -1.
        """

        super().__init__(model=model, projectors=projectors, loss=loss, scheduler=scheduler, optimizer=optimizer, 
                    metrics=metrics, sup_con_weight=sup_con_weight, grad_from_block=grad_from_block, k_gt=k_gt, 
                    model_pretrain_path=model_pretrain_path, seed=seed)
        
        
        self.tree_level = tree_level
        self.warmup_epochs = warmup_epochs
        self.semi_sup_tree_loss = semi_sup_tree_loss
        self.use_contrastive_loss = use_contrastive_loss
        self.weight_contrastive = weight_contrastive
        self.tree_reg_weight = tree_reg_weight
        self.use_kl_reg_loss = use_kl_reg_loss

    def compute_hierarchical_tree_loss(self, tree_features, labels, label_mask):
        tree_feat_1, tree_feat_2 = tree_features.chunk(2)
       
        if self.semi_sup_tree_loss:
            sup_labels = torch.clone(labels)
            sup_labels[~label_mask] = -1
        else:
            sup_labels = None

        if self.use_kl_reg_loss:
            t_loss, reg_loss = tree_loss(tree_feat_1, tree_feat_2, self.tree_level, use_reg_loss=False, use_kl_reg_loss=True, sup_labels=labels)
        else:
            t_loss, reg_loss = tree_loss(tree_feat_1, tree_feat_2, self.tree_level, use_reg_loss=True, sup_labels=labels)
        if self.tree_reg_weight is None:
            hierarchical_loss = t_loss + (2**(-self.tree_level)*reg_loss) # this is how https://arxiv.org/pdf/2303.03389 is suggesting to set it
        else:
            hierarchical_loss = t_loss + (self.tree_reg_weight*reg_loss)

        self.log('reg_loss', reg_loss)
        self.log("raw_tree_loss", t_loss)

        return hierarchical_loss

    def project_features(self, feat, projector_idx, norm=True, ema=False):
        if ema:
            feat = self.ema.model[projector_idx+1](feat)
        else:
            self.projectors[projector_idx].to(self.device)
            feat = self.projectors[projector_idx](feat)
        if norm:
            feat = torch.nn.functional.normalize(feat, dim=-1)

        return feat


    def training_step(self, batch, batch_idx):
        feat, feat_proj_lst, y, label_masks, uqidxs = self.get_normalized_batch(batch)

        feat_proj = feat_proj_lst[0]
        feat_tree = feat_proj_lst[1]

        total_loss = 0.0

        if self.use_contrastive_loss:
            ic_loss = self.compute_instance_constrastive_loss(feat_proj, y, label_masks)
            total_loss += self.weight_contrastive * ic_loss # instance_contrastive_loss
            self.log('train_ic_loss', ic_loss)

        if self.current_epoch >= self.warmup_epochs:
            tree_loss = self.compute_hierarchical_tree_loss(feat_tree, y, label_masks)
            total_loss += tree_loss
            self.log('train_tree_loss', tree_loss)

            self.log('train_loss', total_loss)
            
        return total_loss