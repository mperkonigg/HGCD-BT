import torch.nn as nn

class TreeProjector(nn.Module):

    def __init__(self, in_dim, tree_level):
        super(TreeProjector, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(in_dim, 128), 
            nn.ReLU(),
            nn.Linear(128, ((2**(tree_level+1))-1) - 2**tree_level),
            nn.Sigmoid())

    def forward(self, x):
        return self.model(x)
