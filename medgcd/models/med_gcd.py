from typing import Callable

import lightning as L
import torch
from medgcd.losses import info_nce_logits, SupConLoss
import numpy as np
from warmup_scheduler import GradualWarmupScheduler
from medgcd.eval import test_kmeans
from medgcd.eval.eval_clustering import seed_everything
from tqdm import tqdm


class MedGCDLightningModule(L.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module,
        projectors: list[torch.nn.Module],
        optimizer: torch.optim.Optimizer | dict,
        loss: torch.nn.Module,
        scheduler: torch.optim.lr_scheduler.LRScheduler = None,
        metrics: list[torch.nn.Module | Callable] = [],
        sup_con_weight: float=0.35,
        model_pretrain_path: str=None,
        grad_from_block: int=11,
        k_gt: int=7,
        seed: int=0,
        ce_label_smoothing: float=0.0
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

        super().__init__()

        self.model = model
        self.projectors = torch.nn.ModuleList(projectors)
        self.loss = loss
        self.scheduler = scheduler
        self.optimizer = optimizer
        self.metrics = metrics
        self.sup_con_weight=sup_con_weight
        self.grad_from_block = grad_from_block
        self.k_gt = k_gt

        self.sup_con_loss = SupConLoss(self.device)
        self.ce_loss = torch.nn.CrossEntropyLoss(label_smoothing=ce_label_smoothing)
        
        seed_everything(seed)

        if model_pretrain_path is not None:
            pretrain_weights = torch.load(model_pretrain_path)
            if 'state_dict' in pretrain_weights:
                pretrain_weights = pretrain_weights['state_dict']
            
            final_weights_model = {}
            projector_weights = [{} for i in range(len(self.projectors))]
            for n, w in pretrain_weights.items():
                if n.startswith("model"):
                    final_weights_model[n.replace("model.", "")] = w
                elif n.startswith("projectors"):
                    proj_idx = int(n.split(".")[1])
                    projector_weights[proj_idx][n.replace(f"projectors.{proj_idx}.", "")] = w
                elif not n.startswith("memory"):
                    final_weights_model[n] = w

            for i, pw in enumerate(projector_weights):
                if pw!={}:
                    self.projectors[i].load_state_dict(pw)
            self.model.load_state_dict(final_weights_model)

        self.set_trainable_params()

        self.validation_feats = []
        self.validation_labels = []

    
    def extract_all_features(self, dataloader='train_dataloader'):
        self.model.eval()
        features = []
        labels = []
        if_labeled = []
        uq_indices = []
        with torch.no_grad():
            for batch in tqdm(getattr(self.trainer, dataloader)):
                imgs, targets, uqidx, if_train = batch
                if type(imgs) is list:
                    imgs = imgs[0] #only first view
                imgs = imgs.to(self.device)
                outputs = self.model(imgs)
                outputs = outputs.data.cpu()
                features.extend(outputs)
                labels.extend(targets)
                if_labeled.extend(if_train)
                uq_indices.extend(uqidx.numpy())

        self.set_trainable_params()

        return features, labels, if_labeled, uq_indices

    def set_trainable_params(self):
        self.model.train()
        if self.grad_from_block!=-1:
            for m in self.model.parameters():
                m.requires_grad = False

            # Only finetune layers from block 'args.grad_from_block' onwards
            for name, m in self.model.named_parameters():
                if 'block' in name:
                    block_num = int(name.split('.')[1])
                    if block_num >= self.grad_from_block:
                        m.requires_grad = True

    def on_fit_start(self) -> None:
        if type(self.trainer.datamodule.train_dataset.restricted_classes_mapping) is dict:
            self.old_class_labels = self.trainer.datamodule.train_dataset.restricted_classes_mapping.keys()
        else:
            self.old_class_labels = self.trainer.datamodule.train_dataset.restricted_classes_mapping
        return super().on_fit_start()

    def forward(self, x):
        return self.model(x)

    def compute_instance_constrastive_loss(self, features, labels, label_mask, temperature=1.0, features_teacher=None, unsup_con_weight=None):
        #features teachers only used for PROMPTCAL2

        self.sup_con_loss.device = self.device

        # Contrastive loss for all examples
        contrastive_logits, contrastive_labels = info_nce_logits(features, temperature=temperature, device=self.device, features_teacher=features_teacher)
        contrastive_loss = self.ce_loss(contrastive_logits, contrastive_labels)

        # Supervised contrastive loss
        f1, f2 = [f[label_mask] for f in features.chunk(2)]
        sup_con_feats = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
        sup_con_labels = labels[label_mask]

        if features_teacher is not None:
            f1, f2 = [f[label_mask] for f in features_teacher.chunk(2)]
            features_teacher = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)

        if len(sup_con_labels)>0:
            sup_con_loss = self.sup_con_loss(sup_con_feats, labels=sup_con_labels, features_teacher=features_teacher)
        else:
            sup_con_loss = 0.0

        if unsup_con_weight is None:
            global_contrastive_loss = (1 - self.sup_con_weight) * contrastive_loss + self.sup_con_weight * sup_con_loss
        else:
            global_contrastive_loss = (1 - self.sup_con_weight) * unsup_con_weight * contrastive_loss + self.sup_con_weight * sup_con_loss

        return global_contrastive_loss

    def project_features(self, feat, projector_idx, norm=True):

        self.projectors[projector_idx].to(self.device)
        feat = self.projectors[projector_idx](feat)
        
        if norm and type(feat) is not tuple:
            feat = torch.nn.functional.normalize(feat, dim=-1)

        return feat

    def get_normalized_batch(self, batch):
        self.set_trainable_params() 
        imgs, y, uqidxs, label_masks = batch
        uqidxs = uqidxs.cpu().numpy()

        if isinstance(imgs, (list, tuple)):  # concat multiview
            imgs = torch.cat(imgs, dim=0).to(self.device) 
        else:
            imgs = imgs.to(self.device)
        
            
        y = y.to(self.device)
        label_masks = label_masks.bool()

        feat = self.model(imgs)
        if len(self.projectors)>1:
            feat_proj = [self.project_features(feat, i, norm=True) for i in range(len(self.projectors))]
        else:
            feat_proj = self.project_features(feat, 0, norm=True)
        feat = torch.nn.functional.normalize(feat, dim=-1)

        return feat, feat_proj, y, label_masks, uqidxs

    def training_step(self, batch, batch_idx):
        feat, feat_proj, y, label_masks, _ = self.get_normalized_batch(batch)

        ic_loss = self.compute_instance_constrastive_loss(feat_proj, y, label_masks)
        self.log('train_ic_loss', ic_loss)
   
        return ic_loss

    def validation_step(self, batch, batch_idx):
        # the validation step is just collecting the features
        imgs, label, _, _ = batch
        feats = self.model(imgs)

        self.validation_feats.extend(feats.cpu().detach())
        self.validation_labels.extend(label.cpu().detach().numpy())
    
    def on_validation_epoch_end(self):
        feats = torch.stack(self.validation_feats)
        labels = np.array(self.validation_labels)
        self.validation_feats.clear()
        self.validation_labels.clear()

        feats = torch.nn.functional.normalize(feats, dim=-1).numpy()

        total_acc, old_acc, new_acc = test_kmeans(feats, labels, self.old_class_labels, self.k_gt)

        self.log('val_total_acc', total_acc)
        self.log('val_old_acc', old_acc)
        self.log('val_new_acc', new_acc)

        print('total_acc', total_acc, 'old_acc', old_acc, 'new_acc', new_acc)


    def test_step(self, batch, batch_idx):
        pass

    def configure_optimizers(self):
        if type(self.optimizer) is dict:
            opt = self.optimizer
            if opt['opt_class'] == 'sgd':

                opt_params = [{'params': p.parameters(), 'lr': opt['lr_projectors']} for p in self.projectors]
                opt_params.append({'params': self.model.parameters(),})

                self.optimizer = torch.optim.SGD(
                    opt_params, lr=opt['lr'], weight_decay=opt['weight_decay'], momentum=opt['momentum'])
                

                if 'scheduler' in opt:
                    if opt['scheduler'] == 'cosineannealing':
                        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                            self.optimizer,
                            T_max=opt['epochs'],
                            eta_min=opt['lr_min'],
                        )
  
                        if 'warmup' in opt:
                            self.scheduler = GradualWarmupScheduler(self.optimizer, multiplier=1,
                                                        total_epoch=opt['warmup'],
                                                        after_scheduler=self.scheduler)


                    else:
                        raise NotImplementedError(f"scheduler type {opt['scheduler']} not implemented")
                    
                    return [self.optimizer], [self.scheduler]

            else:
                raise NotImplementedError(f"optimizer type {opt['opt_class']} not implemented")
        else:
            if self.scheduler:
                return [self.optimizer], [self.scheduler]
            return self.optimizer
