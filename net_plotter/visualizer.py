from .wrapper import _computePolys, getLines,getLinesWithLabels
from .cuda_wrapper import generate_polys as _generate_polys_cuda, poly_idxs_to_lines as _poly_to_lines_cuda
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
import torch

    
@torch.no_grad()
# ax: can be a matplotlib axis object to plot on
# coloredLines: if True, the lines will be colored according to the layer they were induced by
# x_min, x_max, y_min, y_max: the range of the plot
# lw: the linewidth of the lines
def plotPolys(net,ax = None, coloredLines = False, x_min=-10, x_max=10, y_min=-10, y_max=10,lw=1):
    device = next(net.parameters()).device
    if torch.cuda.is_available() and not coloredLines:        
        net.to('cuda')
        points, poly_idxs =_generate_polys_cuda(net, x_min, x_max, y_min, y_max)
        lines = _poly_to_lines_cuda(points, poly_idxs)
        line_colors = 'black'        
    else:
        net.to('cpu')
        _computePolys(net, x_min, x_max, y_min, y_max)        
        if coloredLines:
            lines, layer_labels = getLinesWithLabels(net,x_min, x_max, y_min, y_max)
            N = max(layer_labels)        
            color_pallet = plt.get_cmap('hsv')(np.linspace(0, 1, N+1))
            line_colors = [color_pallet[i] for i in layer_labels]            
        else:
            lines = getLines(net, x_min, x_max, y_min, y_max)            
            line_colors = 'black'
    
    line_segments = [((line[0][0], line[0][1]), (line[1][0], line[1][1])) for line in lines]
    lc = LineCollection(line_segments, colors=line_colors, linewidths=lw)
    if ax is None:
        fig, ax = plt.subplots()
    ax.add_collection(lc)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.axis('off')
    net.to(device)
