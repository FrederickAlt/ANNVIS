import numpy as np
from matplotlib import pyplot as plt
from torch import nn
from net_plotter import markov_reduce, plotNetworkApprox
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

reduced = markov_reduce(net, x_min=-10, x_max=10, y_min=-10, y_max=10)

# Plot the reduced network

plotNetworkApprox(reduced, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=1000)