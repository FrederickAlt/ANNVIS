# This script demonstrates how to plot a neural network using pyplot.

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from net_plotter import plotPolys, generate_random_linear_space, project_to_2d,linear_space_from_samples


# Define the network as a convolutional network with striding and no pooling
net = nn.Sequential(
            # First convolutional layer with striding
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Second convolutional layer with striding
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Third convolutional layer with striding
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # flatten the output of the convolutional layers
            nn.Flatten(),
            # Fully connected layer
            nn.Linear(64 * 4 * 4, 1)
        )

samples = torch.randn(3, 3, 32, 32).to('cuda')

# project the network to 2d
lin_space = linear_space_from_samples(samples)
net = project_to_2d(net, lin_space).to('cuda')

print(net(torch.ones(1,2).to('cuda')))

# This plots the networks polys using cuda if available
plotPolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10)
plt.show()

