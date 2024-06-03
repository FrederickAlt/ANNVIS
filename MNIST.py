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
from torch.utils.data import DataLoader

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
matplotlib.use('Agg')

# Hyperparameters
input_size = 28 * 28  # images are 28x28 pixels
hidden_size = 200
hidden_depth = 3
num_classes = 10
num_epochs = 2000
batch_size = 128
learning_rate = 0.001

# MNIST dataset
train_dataset = MNIST(root='data', train=True, transform=transforms.ToTensor(), download=True)
test_dataset = MNIST(root='data', train=False, transform=transforms.ToTensor())

# Optional: Create DataLoader for training (with shuffling)
train_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)



layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
for i in range(hidden_depth - 1):
    layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
layers.append(nn.Linear(hidden_size, num_classes))

# Fully connected neural network model
model = nn.Sequential(*layers).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

if os.path.exists('results_fc'):
    shutil.rmtree('results_fc')

os.makedirs('results_fc')

num_polys = []
densities = []

def get_stats(model,epoch,activations):
    for _ in range(5):
    # get 3 samples from the dataset
        train_samples = []
        train_classes = []
        for i in range(3):
            #sample random image from the dataset
            i = torch.randint(0,len(train_dataset),(1,)).item()
            sample = train_dataset[i][0].view(1, -1).to(device)
            train_samples.append(sample)
            train_classes.append(train_dataset[i][1])
        print(f"Sampled {len(set(train_classes))} classes")        
        train_samples = torch.cat(train_samples, dim=0)
        train_class_N = len(set(train_classes))
                
        train_linear_space = linear_space_from_samples(train_samples)
        train_projected = train_linear_space.project(train_samples).cpu()
        projected_net_train = project_to_2d(model, train_linear_space)
        

        train_points,train_poly_idx = generate_polys_cuda(projected_net_train, x_min=-1, x_max=1, y_min=-1, y_max=1)
        train_volumes = get_volumes(train_points, train_poly_idx)
        train_density = density_around_samples(train_points, train_poly_idx, train_projected, 1e-2)
        num_polys.append(len(train_volumes))
        densities.append(train_density)
        print(f"Epoch {epoch} - Train - Number of polys: {len(train_volumes)}, Density: {train_density}")
        plt.hist(train_volumes, bins=[0] + [1.2**(i-200) for i in range(200)])
    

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
            data = data.view(data.size(0), -1).to(device)  # Flatten the data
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
plt.savefig('results_fc/losses.png')
plt.close()
plt.figure(figsize=(10, 5))
plt.plot(test_accs, label='Test accuracy')
plt.plot(train_accs, label='Train accuracy')
plt.legend()
plt.savefig('results_fc/accuracy.png')
plt.close()
# create_gif('train_out', 'results_fc')
# create_gif('test_out', 'results_fc')
# create_gif('train_act', 'results_fc')
# create_gif('test_act', 'results_fc')