# This script demonstrates how to plot a neural network using pyplot.

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from net_plotter import project_to_2d,linear_space_from_samples, generate_polys_cuda, get_volumes,used_points_count,density_around_samples

def plot_loghist(x, bins):
  hist, bins = np.histogram(x, bins=bins)
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  plt.hist(x, bins=logbins)
  plt.xscale('log')

# Define the network as a convolutional network with striding and no pooling
# net = nn.Sequential(
#             # First convolutional layer with striding
#             nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(),
#             # Second convolutional layer with striding
#             nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(),
#             # Third convolutional layer with striding
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(),
#             # flatten the output of the convolutional layers
#             nn.Flatten(),
#             # Fully connected layer
#             nn.Linear(64 * 4 * 4, 1)
#         )

# samples = torch.randn(3, 3, 32, 32).to('cuda')

net = nn.Sequential(
  nn.Linear(10, 256),
  nn.ReLU(),
  nn.Linear(256, 256),
  nn.ReLU(),
  nn.Linear(256, 256),
  nn.ReLU(),
  nn.Linear(256, 1)
).to('cuda')

samples = torch.randn(3, 10).to('cuda')

# project the network to 2d
lin_space = linear_space_from_samples(samples)
net = project_to_2d(net, lin_space).to('cuda')
proj_samples = lin_space.project(samples)

# plot the network with its samples
X = np.linspace(-1, 1, 100)
Y = np.linspace(-1, 1, 100)
X, Y = np.meshgrid(X, Y)
XY = np.stack([X, Y], axis=-1)
XY = torch.tensor(XY, dtype=torch.float32).to('cuda')
Z = net(XY).cpu().detach().numpy()
Z = Z.reshape(100, 100)
plt.contourf(X, Y, Z, levels=100)
plt.scatter(proj_samples.cpu().numpy()[:, 0], proj_samples.cpu().numpy()[:, 1], c='r')
plt.show()


# This plots the networks polys using cuda if available
points,poly_idx = generate_polys_cuda(net, x_min=-10, x_max=10, y_min=-10, y_max=10)

used_points = used_points_count(poly_idx, len(points))
print(f"unused_points = {1-used_points/len(points):.3f}%")

volumes = -np.ones(len(points), dtype=np.float32)
get_volumes(points.astype(np.float32), poly_idx,volumes)
volumes = volumes[volumes >= 0]
plt.hist(volumes, bins=[0] + [1.2**(i-200) for i in range(200)])
ax = plt.gca()
ax.set_xscale('log',base=1.5)
plt.show()

print(density_around_samples(points.astype(np.float32), poly_idx, proj_samples.cpu().numpy().astype(np.float32)))
