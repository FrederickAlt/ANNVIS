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
from net_plotter import plotNetworkApprox, linear_space_from_samples, project_to_2d,create_gif,plotNetworkActivations
from torch.utils.data import DataLoader
from torch.utils.data import Subset

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
matplotlib.use('Agg')

# Hyperparameters
input_size = 28 * 28  # images are 28x28 pixels
hidden_size = 200
hidden_depth = 2
num_classes = 10
effective_epochs = 10
num_epochs = 25000
batch_size = 250
learning_rate = 0.0005
weight_decay = 0

# MNIST dataset
train_dataset = MNIST(root='data', train=True, transform=transforms.ToTensor(), download=True)
test_dataset = MNIST(root='data', train=False, transform=transforms.ToTensor())

# draw 1k samples from the dataset
indices_per_class = {i: [] for i in range(10)}
# Sort data into classes
for idx, (_, label) in enumerate(train_dataset):
    indices_per_class[label].append(idx)

# Select 100 random samples from each class
selected_indices = []
for i in range(10):
    indices = indices_per_class[i]
    torch.randperm(len(indices))[:100]
    selected_indices.extend(indices[:100])

# Now create the reduced dataset
reduced_train_dataset = Subset(train_dataset, selected_indices)

# Optional: Create DataLoader for training (with shuffling)
train_loader = DataLoader(reduced_train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# get 3 samples from the dataset
train_samples = []
train_classes = []
for i in range(3):
    sample = train_dataset[i][0].view(1, -1).to(device)
    train_samples.append(sample)
    train_classes.append(train_dataset[i][1])
print(f"Sampled {len(set(train_classes))} classes")
train_samples = torch.cat(train_samples, dim=0)
test_samples = []
test_classes = []
for i in range(3):
    sample = test_dataset[i][0].view(1, -1).to(device)
    test_samples.append(sample)
    test_classes.append(test_dataset[i][1])
test_samples = torch.cat(test_samples, dim=0)
print(f"Sampled {len(set(test_classes))} classes")

layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
for i in range(hidden_depth - 1):
    layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
layers.append(nn.Linear(hidden_size, num_classes))

# Fully connected neural network model
model = nn.Sequential(*layers).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate,weight_decay=weight_decay)

if os.path.exists('results_fc'):
    shutil.rmtree('results_fc')

os.makedirs('results_fc')

def generate_plot(model,epoch,activations):
    train_linear_space = linear_space_from_samples(train_samples)
    test_linear_space = linear_space_from_samples(test_samples)
    train_projected = train_linear_space.project(train_samples).cpu()
    test_projected = test_linear_space.project(test_samples).cpu()
    projected_net_train = project_to_2d(model, train_linear_space)
    projected_net_test = project_to_2d(model, test_linear_space)
    output_train_reducer = lambda X: F.softmax(torch.stack((X[:, train_classes[0]], X[:, train_classes[1]], X[:, train_classes[2]]), dim=-1), dim=-1)
    output_test_reducer = lambda X: F.softmax(torch.stack((X[:, test_classes[0]], X[:, test_classes[1]], X[:, test_classes[2]]), dim=-1), dim=-1)

    plt.figure(figsize=(10, 10),dpi=100)
    if activations:
        plotNetworkActivations(projected_net_train,rgb=True,resolution=1000)
    else:
        plotNetworkApprox(projected_net_train, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=1000, output_reducer=output_train_reducer,rgb=True)
    plt.scatter(train_projected[0, 0], train_projected[0, 1], marker='X', color='r', label=str(train_classes[0]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(train_projected[1, 0], train_projected[1, 1], marker='X', color='g', label=str(train_classes[1]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(train_projected[2, 0], train_projected[2, 1], marker='X', color='b', label=str(train_classes[2]),edgecolors='k',s=1000,linewidth=5)
    plt.legend()
    plt.title(f'Train samples - epoch={epoch}')
    if activations:
        plt.savefig(f"results_fc/train_act{epoch}.png")
    else:
        plt.savefig(f"results_fc/train_out{epoch}.png")
    plt.close()
    plt.figure(figsize=(10, 10),dpi=100)    
    if activations:
        plotNetworkActivations(projected_net_test,rgb=True, resolution=1000)
    else:
        plotNetworkApprox(projected_net_test, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=1000, output_reducer=output_test_reducer,rgb=True)
    plt.scatter(test_projected[0, 0], test_projected[0, 1], marker='X', color='r', label=str(test_classes[0]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(test_projected[1, 0], test_projected[1, 1], marker='X', color='g', label=str(test_classes[1]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(test_projected[2, 0], test_projected[2, 1], marker='X', color='b', label=str(test_classes[2]),edgecolors='k',s=1000,linewidth=5)
    plt.legend()
    plt.title('Test samples')    
    if activations:
        plt.savefig(f"results_fc/test_act{epoch}.png")
    else:
        plt.savefig(f"results_fc/test_out{epoch}.png")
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
    for iters in range(int(num_epochs/effective_epochs)):
        for batch_idx, (data, targets) in enumerate(train_loader):
            data = data.view(data.size(0), -1).to(device)  # Flatten the data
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

    print(f'Epoch [{epoch}/{int(num_epochs/effective_epochs)}], Loss: {total_loss / len(train_loader):.4f}, Accuracy: {100 * correct / total:.2f}%')
    print("generating plot",end='\r')
    generate_plot(model,epoch,activations=False)
    generate_plot(model,epoch,activations=True)
    print("plot generated")
    train_losses.append(total_loss / len(train_loader)*int(num_epochs/effective_epochs))
    train_accs.append(100 * correct / total)

    # Test the model
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for data, targets in test_loader:
            # Move data to device and flatten
            data = data.view(data.size(0), -1).to(device)  # Flatten the data
            targets = targets.to(device)
            scores = model(data)
            _, predictions = scores.max(1)
            loss = criterion(scores, targets)
            total_loss += loss.item()
            total += targets.size(0)
            correct += (predictions == targets).sum().item()

        print(f'Accuracy on test images: {100 * correct / total}%')
        test_losses.append(total_loss / len(test_loader))
        test_accs.append(100 * correct / total)

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train loss')
plt.plot(test_losses, label='Test loss')
plt.legend()
plt.savefig('results_fc/losses.png')
plt.close()
plt.figure(figsize=(10, 5))
plt.plot(test_accs, label='Test accuracy')
plt.plot(train_accs, label='Train accuracy')
plt.legend()
plt.savefig('results_fc/accuracy.png')
plt.close()
create_gif('train_out', 'results_fc')
create_gif('test_out', 'results_fc')
create_gif('train_act', 'results_fc')
create_gif('test_act', 'results_fc')