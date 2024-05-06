# This script demonstrates how to plot a neural network using pyplot.

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from net_plotter import project_to_2d,linear_space_from_samples, generate_polys_cuda, get_volumes, density_around_samples, plotPolys

def plot_loghist(x, bins):
  hist, bins = np.histogram(x, bins=bins)
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  plt.hist(x, bins=logbins)
  plt.xscale('log')

with torch.no_grad():

  # Define the network as a convolutional network with striding and no pooling
  net = nn.Sequential(
              # First convolutional layer with striding
              nn.Conv2d(in_channels=3, out_channels=4, kernel_size=3, stride=2, padding=1),
              nn.ReLU(),
              # Second convolutional layer with striding
              nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3, stride=2, padding=1),
              nn.ReLU(),
              # flatten the output of the convolutional layers
              nn.Flatten(),
              # Fully connected layer
              nn.Linear(8 * 8 * 8, 1)
  )

  samples = torch.randn(3, 3, 32, 32).to('cuda')/55

  # project the network to 2d
  lin_space = linear_space_from_samples(samples)
  net = project_to_2d(net, lin_space).to('cuda')
  proj_samples = lin_space.project(samples)

  # plot the network with its samples
  X = np.linspace(-1, 1, 500)
  Y = np.linspace(-1, 1, 500)
  X, Y = np.meshgrid(X, Y)
  XY = np.stack([X, Y], axis=-1)
  XY = torch.tensor(XY, dtype=torch.float32).to('cuda')
  Z = net(XY).cpu().detach().numpy()
  Z = Z.reshape(500, 500)
  plt.contourf(X, Y, Z, levels=100)
  plt.scatter(proj_samples.cpu().numpy()[:, 0], proj_samples.cpu().numpy()[:, 1], c='r')
  plt.show()


  # This generates the polygons
  points,poly_idx = generate_polys_cuda(net, x_min=-1, x_max=1, y_min=-1, y_max=1)

  volumes = get_volumes(points, poly_idx)
  plt.hist(volumes, bins=[0] + [1.2**(i-200) for i in range(200)])
  ax = plt.gca()
  ax.set_xscale('log',base=1.5)
  plt.show()

  print(density_around_samples(points, poly_idx, proj_samples.cpu().numpy(), 1e-2))

  relus = [i for i, layer in enumerate(net) if isinstance(layer, nn.ReLU)]

  results_2 = net[:relus[0]](XY).cpu().numpy() > 0
  results_4 = net[:relus[1]](XY).cpu().numpy() > 0

  sums_2 = results_2.reshape(results_2.shape[0],-1).sum(axis=1)
  sums_4 = results_4.reshape(results_2.shape[0],-1).sum(axis=1)

  Z = (sums_2 + sums_4).reshape(500, 500)
  plt.contourf(X, Y, Z, levels=100, cmap='jet')
  plt.colorbar()

  ax = plt.gca()
  plotPolys(net,ax=ax, x_min=-1, x_max=1, y_min=-1, y_max=1)
  plt.show()