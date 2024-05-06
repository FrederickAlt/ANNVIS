import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from net_plotter import getLines, getLinesWithLabels

# Define the network
net = nn.Sequential(
    nn.Linear(2, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 2) 
)

# Get the lines of the network. First dimension is the line index, second dimension are the two points of the line which each are a 2D point
net.to('cuda')
lines = getLines(net, x_min=-10, x_max=10, y_min=-10, y_max=10)

# example plot of 500 lines
for n,line in enumerate(lines[:500]):
    p1 = line[0]
    p2 = line[1]
    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], label=f"line {n}")
plt.show()

# It is also possible to get the lines with labels corresponding to the layer they were induced by. Only CPU support currently
net.to('cpu')
lines, labels = getLinesWithLabels(net, x_min=-10, x_max=10, y_min=-10, y_max=10)

# example plot of 500 lines with labels colorcoded
colors = ['red', 'green', 'blue']
print(min(labels), max(labels))
for n,line in enumerate(lines[:500]):
    p1 = line[0]
    p2 = line[1]
    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], label=f"line {n}", color=colors[labels[n]])
plt.show()