import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from net_plotter import plotNetworkApprox, linear_space_from_samples, project_to_2d,plotInclinationApprox

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyperparameters
input_size = 28 * 28  # images are 28x28 pixels
hidden_size = 500
num_classes = 10
num_epochs = 1
batch_size = 64
learning_rate = 0.001

# MNIST dataset
train_dataset = MNIST(root='data', train=True, transform=transforms.ToTensor(), download=True)
test_dataset = MNIST(root='data', train=False, transform=transforms.ToTensor())

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# get 3 samples from the dataset
train_samples = []
train_classes = []
for i in range(3):
    sample = train_dataset[i][0].view(1, -1)
    train_samples.append(sample)
    train_classes.append(train_dataset[i][1])
print(f"Sampled {len(set(train_classes))} classes")
train_samples = torch.cat(train_samples, dim=0)
test_samples = []
test_classes = []
for i in range(3):
    sample = test_dataset[i][0].view(1, -1)
    test_samples.append(sample)
    test_classes.append(test_dataset[i][1])
test_samples = torch.cat(test_samples, dim=0)
print(f"Sampled {len(set(test_classes))} classes")

# Fully connected neural network model
model = nn.Sequential(
    nn.Linear(input_size, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, num_classes)
).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Train the model
for epoch in range(num_epochs):
    for batch_idx, (data, targets) in enumerate(train_loader):
        data = data.view(data.size(0), -1).to(device)  # Flatten the data
        targets = targets.to(device)

        # Forward pass
        scores = model(data)
        loss = criterion(scores, targets)

        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}', end='\r')

print()

# Test the model
with torch.no_grad():
    correct = 0
    total = 0
    for data, targets in test_loader:
        # Move data to device and flatten
        data = data.view(data.size(0), -1).to(device)  # Flatten the data
        targets = targets.to(device)
        scores = model(data)
        _, predictions = scores.max(1)
        total += targets.size(0)
        correct += (predictions == targets).sum().item()

    print(f'Accuracy of the network on the 10000 test images: {100 * correct / total}%')

train_linear_space = linear_space_from_samples(train_samples)
test_linear_space = linear_space_from_samples(test_samples)
train_projected = train_linear_space.project(train_samples)
test_projected = test_linear_space.project(test_samples)
projected_net_train = project_to_2d(model.cpu(), train_linear_space)
projected_net_test = project_to_2d(model.cpu(), test_linear_space)
output_train_reducer = lambda X: F.softmax(torch.stack((X[:, train_classes[0]], X[:, train_classes[1]], X[:, train_classes[2]]), dim=-1), dim=-1)
output_test_reducer = lambda X: F.softmax(torch.stack((X[:, test_classes[0]], X[:, test_classes[1]], X[:, test_classes[2]]), dim=-1), dim=-1)


plt.figure()
plotNetworkApprox(projected_net_train,output_reducer=output_train_reducer,rgb=True,resolution=2000)
print(train_projected)
plt.scatter(train_projected[0, 0], train_projected[0, 1], marker='X', color='r', label=str(train_classes[0]),edgecolors='k',s=1000,linewidth=5)
plt.scatter(train_projected[1, 0], train_projected[1, 1], marker='X', color='g', label=str(train_classes[1]),edgecolors='k',s=1000,linewidth=5)
plt.scatter(train_projected[2, 0], train_projected[2, 1], marker='X', color='b', label=str(train_classes[2]),edgecolors='k',s=1000,linewidth=5)
plt.legend()
plt.title('Train samples')
plt.figure()
plotNetworkApprox(projected_net_test,output_reducer=output_test_reducer,rgb=True, resolution=2000)
print(test_projected)
plt.scatter(test_projected[0, 0], test_projected[0, 1], marker='X', color='r', label=str(test_classes[0]),edgecolors='k',s=1000,linewidth=5)
plt.scatter(test_projected[1, 0], test_projected[1, 1], marker='X', color='g', label=str(test_classes[1]),edgecolors='k',s=1000,linewidth=5)
plt.scatter(test_projected[2, 0], test_projected[2, 1], marker='X', color='b', label=str(test_classes[2]),edgecolors='k',s=1000,linewidth=5)
plt.legend()
plt.title('Test samples')
plt.show()