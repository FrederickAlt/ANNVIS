import numpy as np
from matplotlib import pyplot as plt
from torch import nn
from net_plotter import plotNetwork
from matplotlib import pyplot as plt

net = nn.Sequential(
        nn.Linear(2, 8),
        nn.ReLU(),
        nn.Linear(8, 120),
        nn.ReLU(),
        nn.Linear(120, 120),
        nn.ReLU(),
        nn.Linear(120, 12),
        nn.ReLU(),
        nn.Linear(12, 1)
)

plotNetwork(net, x_min=-10, x_max=10, y_min=-10, y_max=10, coloredLines=False, progress_bar=True)
plt.colorbar()
plt.show()