import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.nn.functional as F
import matplotlib
import os
import shutil
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from net_plotter import linear_space_from_samples, project_to_2d,density_around_samples,generate_polys_cuda,get_volumes
from net_plotter.cuda_wrapper import poly_idxs_to_lines
from torch.utils.data import DataLoader
from matplotlib.collections import LineCollection
import numpy as np


@torch.no_grad()
# ax: can be a matplotlib axis object to plot on
# coloredLines: if True, the lines will be colored according to the layer they were induced by
# x_min, x_max, y_min, y_max: the range of the plot
# lw: the linewidth of the lines
def plotPolys(points, poly_idxs, ax = None, x_min=-10, x_max=10, y_min=-10, y_max=10,lw=1):            
    lines = poly_idxs_to_lines(points, poly_idxs)
    line_colors = 'black'        
    
    line_segments = [((line[0][0], line[0][1]), (line[1][0], line[1][1])) for line in lines]
    lc = LineCollection(line_segments, colors=line_colors, linewidths=lw)
    if ax is None:
        fig, ax = plt.subplots()
    ax.add_collection(lc)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.axis('off')


@torch.no_grad()
#classes contains 3 (not necessarily unique) classes
def plotNetwork(net, points, poly_idxs, classes, x_min=-10, x_max=10, y_min=-10, y_max=10, samples=None):
    classes = set(classes)
    X = np.linspace(x_min, x_max, 500)
    Y = np.linspace(y_min, y_max, 500)
    X, Y = np.meshgrid(X, Y)
    XY = np.stack([X, Y], axis=-1)
    XY = torch.tensor(XY, dtype=torch.float32).to('cuda')
    
    # Forward pass through the network
    Z = net(XY).cpu()

    classes = list(classes)
    
    # Extract the outputs for the specified classes
    R = torch.nn.Softmax(dim=-1)(Z)[...,classes[0]].view(500, 500)
    if(len(classes) > 1):
        G = torch.nn.Softmax(dim=-1)(Z)[...,classes[1]].view(500, 500)
    else:
        G = torch.zeros(500, 500)
    if(len(classes) > 2):
        B = torch.nn.Softmax(dim=-1)(Z)[...,classes[2]].view(500, 500)
    else:
        B = torch.zeros(500, 500)

    if samples is not None:
        #color black for samples in a radius of 10
        for sample in samples:
            x = sample[0].item()
            y = sample[1].item()
            x_idx = int((x - x_min) / (x_max - x_min) * 500)
            y_idx = int((y - y_min) / (y_max - y_min) * 500)
            R[y_idx-15:y_idx+15,x_idx-15:x_idx+15] = 0
            G[y_idx-15:y_idx+15,x_idx-15:x_idx+15] = 0
            B[y_idx-15:y_idx+15,x_idx-15:x_idx+15] = 0
            


    plt.imshow(torch.stack([R, G, B], dim=-1).cpu().flip(0).numpy(), extent=(x_min, x_max, y_min, y_max), aspect='auto')
    ax = plt.gca()
    plotPolys(points, poly_idxs, ax=ax, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)


# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
matplotlib.use('Agg')

# Hyperparameters
input_size = 28 * 28  # images are 28x28 pixels
hidden_size = 200
hidden_depth = 3
num_classes = 10
num_epochs = 40
batch_size = 128
learning_rate = 0.001

# MNIST dataset
train_dataset = MNIST(root='data', train=True, transform=transforms.ToTensor(), download=True)
test_dataset = MNIST(root='data', train=False, transform=transforms.ToTensor())

# Optional: Create DataLoader for training (with shuffling)
train_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

model = nn.Sequential(
    nn.Conv2d(1, 4, kernel_size=3, stride=2, padding=1),  # 1 input channel, 4 output channels, 3x3 kernel, stride 2
    nn.ReLU(),
    nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=1),  # 4 input channels, 8 output channels, 3x3 kernel, stride 2
    nn.ReLU(),
    nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1), # 8 input channels, 16 output channels, 3x3 kernel, stride 2
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(16 * 4 * 4, 10),  # Fully connected layer, the output feature map size is 4x4
)


# layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
# for i in range(hidden_depth - 1):
#     layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
# layers.append(nn.Linear(hidden_size, num_classes))

# # Fully connected neural network model
# model = nn.Sequential(*layers).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

if os.path.exists('results_conv'):
    shutil.rmtree('results_conv')

os.makedirs('results_conv')

num_polys = []
densities = []

def get_stats(model,epoch):
    train_volumes_avg = []
    num_polys_avg = []
    train_density_avg = []

    for sample_tuple_idx in range(5):
    # get 3 samples from the dataset
        train_samples = []
        train_classes = []
        for i in range(3):
            #sample random image from the dataset
            i = torch.randint(0,len(train_dataset),(1,)).item()
            sample = train_dataset[i][0].to(device)
            train_samples.append(sample)
            train_classes.append(train_dataset[i][1])
        print(f"Sampled {len(set(train_classes))} classes")
        train_samples = torch.stack(train_samples, dim=0)
        train_class_N = len(set(train_classes))
                
        train_linear_space = linear_space_from_samples(train_samples)
        train_projected = train_linear_space.project(train_samples).cpu()
        projected_net_train = project_to_2d(model, train_linear_space)

        x_min = torch.min(train_projected[:,0]).item()
        x_max = torch.max(train_projected[:,0]).item()
        y_min = torch.min(train_projected[:,1]).item()
        y_max = torch.max(train_projected[:,1]).item()

        x_delta = x_max - x_min
        y_delta = y_max - y_min
        
        x_min -= 0.1 * x_delta
        x_max += 0.1 * x_delta
        y_min -= 0.1 * y_delta
        y_max += 0.1 * y_delta

        train_points,train_poly_idx = generate_polys_cuda(projected_net_train, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)
        train_volumes = get_volumes(train_points, train_poly_idx)
        #points, poly_idxs, samples, kernel_scale
        train_density = density_around_samples(train_points, train_poly_idx, train_projected.numpy(), 1e-1)
        # num_polys.append(len(train_volumes))
        # densities.append(train_density)
        # print(f"Epoch {epoch} - Train - Number of polys: {len(train_volumes)}, Density: {train_density}")
        # plt.hist(train_volumes, bins=[0] + [1.2**(i-150) for i in range(150)])
        # ax = plt.gca()
        # ax.set_xscale('log',base=1.5)
        # plt.close()
        

        plotNetwork(projected_net_train,train_points,train_poly_idx, train_classes, x_min, x_max, y_min, y_max,samples=train_projected)        
        plt.scatter(train_projected[0,0],train_projected[0,1],c='r')
        plt.scatter(train_projected[1,0],train_projected[1,1],c='g')
        plt.scatter(train_projected[2,0],train_projected[2,1],c='b')
        plt.savefig(f'results_conv/vis_{epoch}_{train_class_N}.png')
        plt.close()

        train_volumes_avg.append(train_volumes)
        num_polys_avg.append(len(train_volumes))
        train_density_avg.append(train_density)

    num_polys.append(np.mean(num_polys_avg))
    densities.append(np.mean(train_density_avg))

    train_volumes_avg = np.concatenate(train_volumes_avg)
    train_volumes_avg = train_volumes_avg.reshape(-1)
    plt.hist(train_volumes_avg, bins=[0] + [1.2**(i-150) for i in range(150)])    
    ax = plt.gca()
    ax.set_xscale('log',base=1.5)
    plt.savefig(f'results_conv/hist_{epoch}.png')
    plt.close()


train_losses = []
train_accs = []
test_losses = []
test_accs = []

# Train the model
for epoch in range(num_epochs):
    total_loss = 0
    total = 0
    correct = 0
    
    # Train the model
    model.train()
    model.to(device)
    for batch_idx, (data, targets) in enumerate(train_loader):
        data = data.to(device)  # Flatten the data
        targets = targets.to(device)

        # Forward pass
        scores = model(data)
        loss = criterion(scores, targets)

        total += targets.size(0)
        _, predictions = scores.max(1)
        correct += (predictions == targets).sum().item()

        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}', end='\r')
    print()
    if epoch % 1 == 0:
        print("generating plot",end='\r')
        get_stats(model,epoch)    
        print("plot generated")
    train_losses.append(total_loss / len(train_loader))
    test_accs.append(100 * correct / total)

    # Test the model
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for data, targets in test_loader:
            # Move data to device and flatten
            data = data.to(device)  # Flatten the data
            targets = targets.to(device)
            scores = model(data)
            _, predictions = scores.max(1)
            loss = criterion(scores, targets)
            total_loss += loss.item()
            total += targets.size(0)
            correct += (predictions == targets).sum().item()

        print(f'Accuracy of the network on the 10000 test images: {100 * correct / total}%')
        test_losses.append(total_loss / len(test_loader))
        test_accs.append(100 * correct / total)

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train loss')
plt.plot(test_losses, label='Test loss')
plt.legend()
plt.savefig('results_conv/losses.png')
plt.close()
plt.figure(figsize=(10, 5))
plt.plot(test_accs, label='Test accuracy')
plt.plot(train_accs, label='Train accuracy')
plt.legend()
plt.savefig('results_conv/accuracy.png')
plt.close()
plt.figure(figsize=(10, 5))
plt.plot(num_polys, label='Number of polys')
plt.legend()
plt.savefig('results_conv/num_polys.png')
plt.close()
plt.figure(figsize=(10, 5))
plt.plot(densities, label='Density')
plt.legend()
plt.savefig('results_conv/density.png')
plt.close()
# create_gif('train_out', 'results_fc')
# create_gif('test_out', 'results_fc')
# create_gif('train_act', 'results_fc')
# create_gif('test_act', 'results_fc')