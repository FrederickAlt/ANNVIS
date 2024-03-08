from .wrapper import _computePolys, getLines, getPolys
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
import torch
import matplotlib.colors as mcolors
from torch.func import grad
from math import pi
from torch.nn import functional as F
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

@torch.no_grad()
def plotNetworkApprox(net,output_reducer=None, rgb=False, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=1000, batch_size=1000):
    device = next(net.parameters()).device
    net = _convert_network_to_count(net)
    coords = torch.stack(torch.meshgrid(
        torch.linspace(x_min, x_max, steps=resolution),
        torch.linspace(y_min, y_max, steps=resolution)), dim=-1).reshape(-1, 2).to(device)
    coords.requires_grad_(True)  # Enable gradient computation on GPU
    # Process in batches and collect gradients
    # Initialize texture for gradient magnitudes
    act_texture = torch.zeros(resolution * resolution, device=device,dtype=torch.int32)
    if output_reducer is not None:
        if rgb:
            out_texture = torch.zeros(resolution * resolution,3, device=device)
        else:
            out_texture = torch.zeros(resolution * resolution, device=device)
    
    # Process in batches
    for i in range(0, coords.size(0), batch_size):
        batch_coords = coords[i:i+batch_size].requires_grad_(True)
        batch_act,batch_output = net(batch_coords)        
        act_texture[i:i+batch_size] = batch_act.squeeze()
        if output_reducer is not None:
            out_texture[i:i+batch_size] = output_reducer(batch_output.squeeze())

    # Move texture to CPU and reshape
    act_texture = act_texture.view(resolution, resolution).swapaxes(0,1).cpu()
    if output_reducer is not None:
        if rgb:
            out_texture = out_texture.view(resolution, resolution,3).swapaxes(0,1).cpu()
        else:
            out_texture = out_texture.view(resolution, resolution).swapaxes(0,1).cpu()
    
    # Define the filters
    filter_x = torch.tensor([-1, 0, 1], dtype=torch.int32).repeat(3, 1).view(1, 1, 3, 3)
    filter_y = filter_x.transpose(2, 3)  # Transpose to get the y-direction filter

    # Ensure 'texture' is 4D: (batch_size, channels, height, width)
    texture_4d = act_texture.unsqueeze(0).unsqueeze(0)

    # Apply the filters
    grad_x = F.conv2d(texture_4d, filter_x, padding=1).squeeze()
    grad_y = F.conv2d(texture_4d, filter_y, padding=1).squeeze()

    edges = torch.zeros((*grad_x.shape,4), dtype=torch.float32)
    edges[...,3] = 1
    edges[...,3] = (grad_x != 0 ) | (grad_y != 0)

    if output_reducer is not None:
        if rgb:
            out_texture=out_texture.detach().reshape(resolution,resolution,3)
        else:
            out_texture=out_texture.detach().reshape(resolution,resolution)
    # Visualization
        plt.imshow(out_texture.cpu().numpy(), extent = [x_min,x_max,y_min,y_max],origin="lower")  # Display the output
    plt.imshow(edges.numpy(),extent = [x_min,x_max,y_min,y_max],origin="lower")  # Display the edges
    plt.title('Detected Edges in Texture')
    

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

@torch.no_grad()
def plotNetworkActivations(net,rgb=False, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=1000, batch_size=1000):
    device = next(net.parameters()).device
    net = _convert_network_to_count(net)
    coords = torch.stack(torch.meshgrid(
        torch.linspace(x_min, x_max, steps=resolution),
        torch.linspace(y_min, y_max, steps=resolution)), dim=-1).reshape(-1, 2).to(device)
    coords.requires_grad_(True)  # Enable gradient computation on GPU
    # Process in batches and collect gradients
    # Initialize texture for gradient magnitudes
    act_texture = torch.zeros(resolution * resolution, device=device,dtype=torch.int32)
    
    # Process in batches
    for i in range(0, coords.size(0), batch_size):
        batch_coords = coords[i:i+batch_size].requires_grad_(True)
        batch_act,batch_output = net(batch_coords)        
        act_texture[i:i+batch_size] = batch_act.squeeze()

    # Move texture to CPU and reshape
    act_texture = act_texture.view(resolution, resolution).swapaxes(0,1).cpu()
    
    # Define the filters
    filter_x = torch.tensor([-1, 0, 1], dtype=torch.int32).repeat(3, 1).view(1, 1, 3, 3)
    filter_y = filter_x.transpose(2, 3)  # Transpose to get the y-direction filter

    # Ensure 'texture' is 4D: (batch_size, channels, height, width)
    texture_4d = act_texture.unsqueeze(0).unsqueeze(0)

    # Apply the filters
    grad_x = F.conv2d(texture_4d, filter_x, padding=1).squeeze()
    grad_y = F.conv2d(texture_4d, filter_y, padding=1).squeeze()

    # Calculate the magnitude of the gradient

    edges = torch.zeros((*grad_x.shape,4), dtype=torch.float32)
    edges[...,3] = 1
    edges[...,3] = (grad_x != 0 ) | (grad_y != 0)

    # Visualization
    plt.imshow(act_texture.cpu().numpy(), extent = [x_min,x_max,y_min,y_max],origin="lower")  # Display the output
    plt.colorbar()
    plt.imshow(edges.numpy(),extent = [x_min,x_max,y_min,y_max],origin="lower")  # Display the edges
    plt.title('Detected Edges in Texture')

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
