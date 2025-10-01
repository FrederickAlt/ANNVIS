import torch
from matplotlib import pyplot as plt
from torch import nn
from net_plotter import plotNetworkApprox, generate_random_linear_space, project_to_2d,linear_space_from_samples
from matplotlib import pyplot as plt

net = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 120),
        nn.ReLU(),
        nn.Linear(120, 120),
        nn.ReLU(),
        nn.Linear(120, 12),
        nn.ReLU(),
        nn.Linear(12, 1)
)

random_samples = torch.randn(100, 4)

lin_space = linear_space_from_samples(random_samples)
net = project_to_2d(net, lin_space)

plt.figure()
ax = plt.gca()
plotNetworkApprox(net, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=1000)
random_samples = lin_space.project(random_samples)
plt.scatter(random_samples[:,0], random_samples[:,1], c='r', s=10)
plt.show()