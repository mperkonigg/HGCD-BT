
import torch
import torch.nn.functional as F

# this is taken from: https://github.com/MichalZnalezniak/Contrastive-Hierarchical-Clustering/
# https://arxiv.org/pdf/2303.03389 
# and then adapted


def probability_vec_with_level(feature, level):
        prob_vec = torch.tensor([], requires_grad=True).cuda()
        for u in torch.arange(2**level-1, 2**(level+1) - 1, dtype=torch.long):
            probability_u = torch.ones_like(feature[:, 0], dtype=torch.float32).cuda()
            while(u > 0):
                if u/2 > torch.floor(u/2):
                    # Go left
                    u = torch.floor(u/2) 
                    u = u.long()
                    probability_u *= feature[:, u]
                elif u/2 == torch.floor(u/2):
                    # Go right
                    u = torch.floor(u/2) - 1
                    u = u.long()
                    probability_u *=  1 - feature[:, u]
            prob_vec = torch.cat((prob_vec, probability_u.unsqueeze(1)), dim=1)
        return prob_vec

# original include: compute_hierarchical_tree_loss, which is used for pruning, i don't think i want it
def tree_loss(tree_output1, tree_output2, tree_level, use_reg_loss=True, use_kl_reg_loss=False, sup_labels=None, mask_for_level=None, device=torch.device('cuda')):
    ## TREE LOSS
    loss_value = torch.tensor(0, dtype=torch.float32, requires_grad=True).to(device)
    if use_reg_loss or use_kl_reg_loss:
        loss_reg = torch.tensor(0, dtype=torch.float32, requires_grad=True).to(device)


    labels = torch.cat([torch.arange(len(tree_output1)) for i in range(2)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels * ~mask

    if sup_labels is not None: 
        #masking out the -1 labels, they are not labelled
        mask_labels = torch.where(sup_labels==-1)[0]
        mask[mask_labels, :] = True
        mask[:, mask_labels] = True

        sup_labels = sup_labels.repeat(2)
        sup_labels = sup_labels.contiguous().view(-1, 1)
        sup_labels = torch.eq(sup_labels, sup_labels.T).float().to(device)

        sup_labels = sup_labels * ~mask

        labels += sup_labels

    out_tree = torch.cat([tree_output1, tree_output2], dim=0)

    for level in range(1, tree_level + 1):
        prob_features = probability_vec_with_level(out_tree, level)
        if mask_for_level is not None:
            prob_features = prob_features * mask_for_level[level]
        #if level == tree_level:
        #    mean_of_probs_per_level_per_epoch[tree_level] += torch.mean(prob_features, dim=0)
        # Calculate loss on positive classes
        # To avoid nan while calculating sqrt https://discuss.pytorch.org/t/runtimeerror-function-sqrtbackward-returned-nan-values-in-its-0th-output/48702  https://github.com/richzhang/PerceptualSimilarity/issues/69
        
        idx_pos = torch.where(labels > 0)


        loss_positive = torch.mean((torch.bmm(torch.sqrt(prob_features[idx_pos[0]].unsqueeze(1) + 1e-8), torch.sqrt(prob_features[idx_pos[1]].unsqueeze(2) + 1e-8))))
        loss_value -= .5*loss_positive

        idx_neg = torch.where(labels == 0)
        # Calculate loss on negative classes
        neg_loss = torch.mean((torch.bmm(torch.sqrt(prob_features[idx_neg[0]].unsqueeze(1) + 1e-8), torch.sqrt(prob_features[idx_neg[1]].unsqueeze(2) + 1e-8))))
        loss_value += neg_loss

        if use_reg_loss:
            probability_leaves = torch.mean(prob_features, dim=0)
            if mask_for_level is not None:
                probability_leaves = mask_for_level[level] * probability_leaves
            eps = 1e-8
            for leftnode in range(0,int((2**level)/2)):
                if (mask_for_level is None) or (not (mask_for_level[level][2*leftnode] == 0 or mask_for_level[level][2*leftnode+1] == 0)):
                    loss_reg -=   (1/(2**level)) * (0.5 * torch.log(probability_leaves[2*leftnode] + eps) + 0.5 * torch.log(probability_leaves[2*leftnode+1]+eps))
        elif use_kl_reg_loss:
            probability_leaves = torch.mean(prob_features, dim=0)
            #if level==1:
            #    print("prob leaves", probability_leaves)
            target_dist = torch.tensor([0.5]*len(probability_leaves)).to(device)
            loss_reg += (1/(2**level)) * F.kl_div(probability_leaves.log(), target_dist, reduction="batchmean")


    if use_reg_loss or use_kl_reg_loss:
        return loss_value, loss_reg
    else:
        return loss_value
