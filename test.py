import numpy as np
from matplotlib import pyplot as plt
from torch import nn
from net_plotter import plotNetwork
from matplotlib import pyplot as plt

net = nn.Sequential(
        nn.Linear(2, 8),
        nn.ReLU(),
        nn.Linear(8, 12),
        nn.ReLU(),
        nn.Linear(12, 2),
        nn.ReLU()
    )
class substractWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.substract = nn.Linear(2,1,bias=True)
        self.substract.weight.requires_grad=False
        self.substract.weight[0][0] = 1
        self.substract.weight[0][1] = -1
        self.substract.bias.requires_grad=False
        self.substract.bias[0] = 0

    def forward(self, x):
        return self.substract(self.net(x))

net = substractWrapper(net)

plotNetwork(net, x_min=0, x_max=1, y_min=0, y_max=1, coloredLines=False)
plt.show()