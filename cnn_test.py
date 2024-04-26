# This script demonstrates how to plot a neural network using pyplot.

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from net_plotter import project_to_2d,linear_space_from_samples, generate_polys_cuda, get_volumes,mark_used_points,weighted_poly_count, plotPolys

def plot_loghist(x, bins):
  hist, bins = np.histogram(x, bins=bins)
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  plt.hist(x, bins=logbins)
  plt.xscale('log')

# Define the network as a convolutional network with striding and no pooling
net = nn.Sequential(
            # First convolutional layer with striding
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Second convolutional layer with striding
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Third convolutional layer with striding
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # flatten the output of the convolutional layers
            nn.Flatten(),
            # Fully connected layer
            nn.Linear(32 * 4 * 4, 1)
        )

samples = torch.randn(3, 3, 32, 32).to('cuda')

# project the network to 2d
lin_space = linear_space_from_samples(samples)
net = project_to_2d(net, lin_space).to('cuda')
proj_samples = lin_space.project(samples)

# plot projected samples and network
plt.figure()
X = torch.linspace(-1, 1, 100).to('cuda')
Y = torch.linspace(-1, 1, 100).to('cuda')
X, Y = torch.meshgrid(X, Y)
XY = torch.stack([X, Y], dim=-1).view(-1, 2)
Z = net(XY).view(100, 100).cpu().detach().numpy()
plt.contourf(X.cpu().numpy(), Y.cpu().numpy(), Z, levels=20)
plt.scatter(proj_samples.cpu().numpy()[:,0], proj_samples.cpu().numpy()[:,1])
plt.show()

# This plots the networks polys using cuda if available
points,poly_idx = generate_polys_cuda(net, x_min=-10, x_max=10, y_min=-10, y_max=10)

used_mask = np.zeros(len(points), dtype=np.int32)
mark_used_points(points.astype(np.float32), poly_idx, used_mask)
print(len(points) - used_mask.sum())

volumes = -np.ones(len(points), dtype=np.float32)
get_volumes(points.astype(np.float32), poly_idx,volumes)
volumes = volumes[volumes >= 0]
plt.hist(volumes, bins=[0] + [1.2**(i-200) for i in range(200)])
ax = plt.gca()
ax.set_xscale('log',base=1.5)
plt.show()

print(weighted_poly_count(points.astype(np.float32), poly_idx, proj_samples.cpu().numpy().astype(np.float32)))