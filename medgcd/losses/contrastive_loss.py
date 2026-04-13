import torch
import numpy as np
import torch.nn.functional as F


def info_nce_logits(features, temperature, device, n_views=2, features_teacher=None, confusion_factor=None):
    b_ = 0.5 * int(features.size(0))  # features:[B*2/expert_num] , b_: B/expert_num

    labels = torch.cat([torch.arange(b_) for i in range(n_views)], dim=0)  # [2*b_]
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()  # [2*b_, 2*b_]
    labels = labels.to(device)

    features = F.normalize(features, dim=1)

    if features_teacher is None:
        similarity_matrix = torch.matmul(features, features.T)
    else:
        similarity_matrix = torch.matmul(features, features_teacher.T)

    # discard the main diagonal from both: labels and similarities matrix
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
    # assert similarity_matrix.shape == labels.shape

    # select and combine multiple positives
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

    # select only the negatives the negatives
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device) # always the first should be the most similar as we order it that way

    logits = logits / temperature

    if confusion_factor is not None: #specific to selex!
        confusion_factor = confusion_factor[~mask].view(confusion_factor.shape[0], -1)
        pos_confs= confusion_factor[labels.bool()].view(confusion_factor.shape[0], -1)
        neg_confs= confusion_factor[~labels.bool()].view(confusion_factor.shape[0], -1)
        log_confs = torch.cat([pos_confs, neg_confs], dim=1)

        return logits, labels, log_confs

    return logits, labels


class SupConLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    From: https://github.com/HobbitLong/SupContrast"""

    def __init__(self, device=None, temperature=0.1, contrast_mode='all',
                 base_temperature=0.1, is_code=False):
        """_summary_

        Args:
            device (_type_, optional): _description_. Defaults to None.
            temperature (float, optional): _description_. Defaults to 0.1.
            contrast_mode (str, optional): _description_. Defaults to 'all'.
            base_temperature (float, optional): _description_. Defaults to 0.1.
            is_code (bool, optional): for infosieve!!. Defaults to False.
        """
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.device = device
        self.is_code = is_code

    def forward(self, features, labels=None, mask=None, features_teacher=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        if self.device is None:
            self.device = (torch.device('cuda')
                    if features.is_cuda
                    else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(self.device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(self.device)
        else:
            mask = mask.float().to(self.device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))
        
        # This is for the teacher-student learning in promptcal
        if (features_teacher is not None):
            contrast_feature = torch.cat(torch.unbind(features_teacher, dim=1), dim=0) ### [B*nview, D]

        # compute logits
        if self.is_code:
            dist = torch.cdist(anchor_feature, contrast_feature)
            dist=-dist/(dist.sum(dim=1)+1e-10)
            anchor_dot_contrast = torch.div(dist, self.temperature)
        else:
            anchor_dot_contrast = torch.div(
                torch.matmul(anchor_feature, contrast_feature.T),
                self.temperature)
        
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(self.device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss
