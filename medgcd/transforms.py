
import torch

class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for i in range(self.n_views)]
    


class NumericTransforms(torch.nn.Module):
    def __init__(self, noise_std=0.01, dropout_prob=0.1, scale_range=(0.9, 1.1), shift_range=(-0.05, 0.05)):
        super().__init__()
        self.noise_std = noise_std
        self.dropout_prob = dropout_prob
        self.scale_range = scale_range
        self.shift_range = shift_range

    def add_noise(self, x):
        noise = torch.randn_like(x) * self.noise_std
        return x + noise

    def feature_dropout(self, x):
        mask = (torch.rand_like(x) > self.dropout_prob).float()
        return x * mask

    def scale_and_shift(self, x):
        scale = torch.empty(x.size(0), 1, device=x.device).uniform_(*self.scale_range)
        shift = torch.empty(x.size(0), 1, device=x.device).uniform_(*self.shift_range)
        return x * scale + shift

    def forward(self, x):
        # Apply a sequence of augmentations
        x = torch.Tensor(x)
        x = x.unsqueeze(0)
        x = self.add_noise(x)
        x = self.feature_dropout(x)
        x = self.scale_and_shift(x)
        x = x.squeeze()
        return x