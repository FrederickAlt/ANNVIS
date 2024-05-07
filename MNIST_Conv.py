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
from torch.utils.data import DataLoader
from net_plotter import plotPolys, linear_space_from_samples, project_to_2d

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
matplotlib.use('Agg')

# Hyperparameters
input_size = 28 * 28  # images are 28x28 pixels
num_classes = 10
num_epochs = 2000
min_filters = 2
batch_size = 128
learning_rate = 0.001

# MNIST dataset
train_dataset = MNIST(root='data', train=True, transform=transforms.ToTensor(), download=True)
test_dataset = MNIST(root='data', train=False, transform=transforms.ToTensor())

# Optional: Create DataLoader for training (with shuffling)
train_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# get 3 samples from the dataset
train_samples = []
train_classes = []
for i in range(3):
    sample = train_dataset[i][0].to(device)
    train_samples.append(sample)
    train_classes.append(train_dataset[i][1])
print(f"Sampled {len(set(train_classes))} classes")
train_samples = torch.cat(train_samples, dim=0)
test_samples = []
test_classes = []
for i in range(3):
    sample = test_dataset[i][0].to(device)
    test_samples.append(sample)
    test_classes.append(test_dataset[i][1])
test_samples = torch.cat(test_samples, dim=0)
print(f"Sampled {len(set(test_classes))} classes")

import torch.nn as nn
import torch.nn.functional as F

# Define the CNN architecture
class ConvNet(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(ConvNet, self).__init__()
        # Convolutional layers
        self.layer1 = nn.Conv2d(input_channels, min_filters, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Conv2d(min_filters, min_filters*2, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)        
        # Fully connected layer
        self.fc = nn.Linear(min_filters*2*input_size//16, num_classes) 
        # Adjust the linear layer size according to your final feature map dimensions

    def forward(self, x):
        # Apply conv followed by pooling layers
        x = self.pool(self.relu1(self.layer1(x)))
        x = self.pool(self.relu1(self.layer2(x)))
        # Flatten the output for the FC layer
        x = x.view(x.size(0), -1)  # Flatten
        # Apply the fully connected layer and return the output
        x = self.fc(x)
        return x

# Create the CNN model
model = ConvNet(1, num_classes).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

if os.path.exists('results'):
    shutil.rmtree('results')

os.makedirs('results')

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
        plotNetworkActivations(projected_net_train,rgb=True,resolution=2000)
    else:
        plotNetworkApprox(projected_net_train, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=2000, output_reducer=output_train_reducer,rgb=True)
    plt.scatter(train_projected[0, 0], train_projected[0, 1], marker='X', color='r', label=str(train_classes[0]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(train_projected[1, 0], train_projected[1, 1], marker='X', color='g', label=str(train_classes[1]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(train_projected[2, 0], train_projected[2, 1], marker='X', color='b', label=str(train_classes[2]),edgecolors='k',s=1000,linewidth=5)
    plt.legend()
    plt.title(f'Train samples - epoch={epoch}')
    if activations:
        plt.savefig(f"results/train_act{epoch}.png")
    else:
        plt.savefig(f"results/train_out{epoch}.png")
    plt.close()
    plt.figure(figsize=(10, 10),dpi=100)    
    if activations:
        plotNetworkActivations(projected_net_test,rgb=True, resolution=2000)
    else:
        plotNetworkApprox(projected_net_test, x_min=-10, x_max=10, y_min=-10, y_max=10, resolution=2000, output_reducer=output_test_reducer,rgb=True)
    plt.scatter(test_projected[0, 0], test_projected[0, 1], marker='X', color='r', label=str(test_classes[0]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(test_projected[1, 0], test_projected[1, 1], marker='X', color='g', label=str(test_classes[1]),edgecolors='k',s=1000,linewidth=5)
    plt.scatter(test_projected[2, 0], test_projected[2, 1], marker='X', color='b', label=str(test_classes[2]),edgecolors='k',s=1000,linewidth=5)
    plt.legend()
    plt.title('Test samples')    
    if activations:
        plt.savefig(f"results/test_act{epoch}.png")
    else:
        plt.savefig(f"results/test_out{epoch}.png")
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
    for batch_idx, (data, targets) in enumerate(train_loader):
        data = data.to(device) 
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
    print("generating plot",end='\r')
    generate_plot(model,epoch,activations=False)
    generate_plot(model,epoch,activations=True)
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
plt.savefig('results/loss_acc.png')
plt.close()
plt.figure(figsize=(10, 5))
plt.plot(test_accs, label='Test accuracy')
plt.plot(train_accs, label='Train accuracy')
plt.legend()
plt.savefig('results/loss_acc.png')
plt.close()
# create_gif('train_out', 'results')
# create_gif('test_out', 'results')
# create_gif('train_act', 'results')
# create_gif('test_act', 'results')