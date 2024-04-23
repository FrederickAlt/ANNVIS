import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from net_plotter import getPolys

# Define the network
net = nn.Sequential(
    nn.Linear(2, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 2)
)

# Get the polys. First dimension is the polygon index, second dimension enumerates the corners of the polygon
polys = getPolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10)

# example plot of 5 polygons
for n,poly in enumerate(polys[5:10]):
    plt.figure()
    plt.title(f"Polygon {n}")
    for i in range(len(poly)):
        p1 = poly[i]
        p2 = poly[(i + 1) % len(poly)]
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], label=f"line {i}")
        plt.legend()
    plt.show()