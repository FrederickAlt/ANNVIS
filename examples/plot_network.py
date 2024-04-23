# This script demonstrates how to plot a neural network using pyplot.

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from net_plotter.visualizer import plotPolys

# Define the network
net = nn.Sequential(
    nn.Linear(2, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 2)
)

# This plots the networks polys using cuda if available
plotPolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10)
plt.show()

# This plots the networks polys with colored lines indicating which layer they were induced by. Currently only cpu support
plotPolys(net, coloredLines=True, x_min=-10, x_max=10, y_min=-10, y_max=10)
plt.show()