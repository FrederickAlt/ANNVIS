from .wrapper import _computePolys, getLines, getPolys
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
import torch
import matplotlib.colors as mcolors
from torch.func import grad
from math import pi

def _vector_to_rgb(vector):
    # Calculate the angle (hue) and magnitude (brightness) of the vector
    hue = np.arctan2(vector[1], vector[0]) / (2 * np.pi) + 0.5
    # if inaccuracies cause it to pass 1...
    brightness = min(np.linalg.norm(vector),1)
    # Convert hue and magnitude to RGB using HSV color space
    color = mcolors.hsv_to_rgb([hue, 1, brightness])
    return color

def _vector_to_grayscale(vector):
    angle = pi/2 - np.arctan2(vector[1], vector[0])
    return np.cos(angle)
    

@torch.no_grad()
def plotPolys(net,ax = None, coloredLines = True, x_min=-10, x_max=10, y_min=-10, y_max=10,lw=1,progress_bar=False):
    _computePolys(net, x_min, x_max, y_min, y_max,progress_bar=progress_bar)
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

# Plot the gradients of the network as Background
@torch.no_grad()
def plotGradients(net, ax = None,coloredLines = True, x_min=-10, x_max=10, y_min=-10, y_max=10, lw=1,progress_bar=False):
    _computePolys(net, x_min, x_max, y_min, y_max,progress_bar=progress_bar)
    lines, layer_labels = getLines(net,call_computePolys=False)
    polys = getPolys(net,call_computePolys=False)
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
    poly_collection = PolyCollection(polys, edgecolor='black')
    # Assign different colors to each polygon
    colors = []
    vectors = []
    for p in polys:
        t = torch.tensor(np.mean(p,axis=0),requires_grad=True,dtype=torch.float32)
        vectors.append(grad(lambda x: net(x).squeeze())(t).numpy())

    max_mag = max([np.linalg.norm(v) for v in vectors])
    max_mag = max_mag if max_mag != 0 else 1
    vectors = [v/max_mag for v in vectors]
    colors = [_vector_to_rgb(v) for v in vectors]
    
    poly_collection.set_color(colors)

    ax.add_collection(poly_collection)
    ax.autoscale_view()

# Plot the network as a graph with the predicted output as the background
@torch.no_grad()
def plotNetwork(net, ax = None,coloredLines = True, x_min=-10, x_max=10, y_min=-10, y_max=10,lw=1,progress_bar=False):
    _computePolys(net, x_min, x_max, y_min, y_max,progress_bar=progress_bar)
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

    spacing = min(x_max - x_min, y_max - y_min) / 100

    # Plot the output of the network as the background
    XX, YY = np.meshgrid(np.arange(x_min, x_max, spacing),
                            np.arange(x_min, x_max, spacing))

    data = np.hstack((XX.ravel().reshape(-1, 1), 
                        YY.ravel().reshape(-1, 1)))

    data_t = torch.FloatTensor(data)
    y = net(data_t)

    Z = y.detach().numpy().reshape(XX.shape)
    
    plt.contourf(XX, YY, Z, 100,cmap='jet')
    
@torch.no_grad()
def plotInclination(net, ax = None,coloredLines = True, x_min=-10, x_max=10, y_min=-10, y_max=10, lw=1,progress_bar=False):
    _computePolys(net, x_min, x_max, y_min, y_max,progress_bar=progress_bar)
    lines, layer_labels = getLines(net,call_computePolys=False)
    polys = getPolys(net,call_computePolys=False)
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
    poly_collection = PolyCollection(polys, edgecolor='black')
    # Assign different colors to each polygon
    colors = []
    vectors = []
    for p in polys:
        t = torch.tensor(np.mean(p,axis=0),requires_grad=True,dtype=torch.float32)
        vectors.append(grad(lambda x: net(x).squeeze())(t).numpy())

    max_mag = max([np.linalg.norm(v) for v in vectors])
    max_mag = max_mag if max_mag != 0 else 1
    vectors = [v/max_mag for v in vectors]
    colors = [_vector_to_grayscale(v) for v in vectors]
    colors = [(c,c,c,1) for c in colors]
    
    poly_collection.set_color(colors)

    ax.add_collection(poly_collection)
    ax.autoscale_view()
