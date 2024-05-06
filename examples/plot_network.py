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
    nn.Linear(50, 1) # The output dimension is only relevant for the visualization
)

# This plots the networks polys using cuda if available
device = next(net.parameters()).device
plotPolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10)
plt.show()

# This plots the networks polys with colored lines indicating which layer they were induced by. Currently only cpu support
plotPolys(net, coloredLines=True, x_min=-10, x_max=10, y_min=-10, y_max=10)
plt.show()

# It is also possible to provide an axis object to plot on
fig, ax = plt.subplots()
X = torch.linspace(-10, 10, 100)
Y = torch.linspace(-10, 10, 100)
X, Y = torch.meshgrid(X, Y)
XY = torch.stack([X, Y], dim=-1).view(-1, 2)
Z = net(XY).detach().numpy()

ax.contourf(X.numpy(), Y.numpy(), Z[:, 0].reshape(100, 100), levels=50)
plotPolys(net, ax=ax, x_min=-10, x_max=10, y_min=-10, y_max=10)
plt.show()