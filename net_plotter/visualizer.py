from .wrapper import _computePolys, getLines
from .cuda_wrapper import generate_polys as _generate_polys_cuda, poly_idxs_to_lines as _poly_to_lines_cuda
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
import torch
import torch.nn as nn
from copy import deepcopy

def _convert_network_to_count(original_net):
    # Deep copy the original network to retain its structure and parameters
    new_net = deepcopy(original_net)
    
    # Modify the copied network
    class CountingNetwork(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model  # The deep-copied original network

        def forward(self, x):
            total_activated = 0
            # Iterate over each layer in the model
            for layer in self.model:
                x = layer(x)
                if isinstance(layer, nn.ReLU):
                    # Count activated neurons (post-ReLU activation)
                    total_activated += torch.count_nonzero(x, dim=1)
            # Return total count of activated neurons
            return total_activated.view(-1, 1),x  # Ensure output shape consistency

    # Return the modified network wrapped in the CountingNetwork class
    return CountingNetwork(new_net)
    
@torch.no_grad()
# ax: can be a matplotlib axis object to plot on
# coloredLines: if True, the lines will be colored according to the layer they were induced by
# x_min, x_max, y_min, y_max: the range of the plot
# lw: the linewidth of the lines
def plotPolys(net,ax = None, coloredLines = False, x_min=-10, x_max=10, y_min=-10, y_max=10,lw=1):
    if torch.cuda.is_available() and not coloredLines:
        points, poly_idxs =_generate_polys_cuda(net, x_min, x_max, y_min, y_max)
        lines = _poly_to_lines_cuda(points, poly_idxs)
    else:
        if torch.cuda.is_available():
            print (Warning("CUDA is available but does not support colored lines yet."))
        _computePolys(net, x_min, x_max, y_min, y_max)        
        lines, layer_labels = getLines(net,call_computePolys=False)
    N = max(layer_labels)
    if coloredLines:
        color_pallet = plt.get_cmap('hsv')(np.linspace(0, 1, N+1))
        line_colors = [color_pallet[i] for i in layer_labels]
    else:
        line_colors = ['black' for i in layer_labels]
    line_segments = [((line[0][0], line[0][1]), (line[1][0], line[1][1])) for line in lines]
    lc = LineCollection(line_segments, colors=line_colors, linewidths=lw)
    if ax is None:
        fig, ax = plt.subplots()
    ax.add_collection(lc)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.axis('off')
