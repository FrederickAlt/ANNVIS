import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from net_plotter import plotPolys, linear_space_from_samples, project_to_2d
from matplotlib import pyplot as plt


# Define data transforms with data augmentation
transform_train = transforms.Compose([
    # transforms.RandomCrop(32, padding=4),
    # transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Load CIFAR-10 dataset with train and test set
trainset = torchvision.datasets.MNIST(root='./data', train=True,
                                        download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=256,
                                          shuffle=True, num_workers=6)

testset = torchvision.datasets.MNIST(root='./data', train=False,
                                       download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=256,
                                         shuffle=False, num_workers=6)

# Initialize the model, loss function, and optimizer
model = nn.Sequential(
              # First convolutional layer with striding
              nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=2, padding=1),
              nn.ReLU(),
              # Second convolutional layer with striding
              nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3, stride=2, padding=1),
              nn.ReLU(),
              # flatten the output of the convolutional layers
              nn.Flatten(),
              # Fully connected layer
              nn.Linear(in_features=8*7*7, out_features=10),
              nn.Softmax(dim=1)
  ).cuda()

#extract 3 distinct class samples
samples = []
classes = [0, 4, 5]
for i, data in enumerate(trainloader, 0):
    inputs, labels = data
    for j in range(len(labels)):
        if labels[j] in classes:
            classes.remove(labels[j])
            samples.append(inputs[j])
    if len(samples) >= 3:
        break
classes = [0, 4, 5]

samples = torch.stack(samples).cuda()
linear_space = linear_space_from_samples(samples)
proj_samples = linear_space.project(samples)
x_min =proj_samples[:, 0].min().item()
x_max = proj_samples[:, 0].max().item()
y_min = proj_samples[:, 1].min().item()
y_max = proj_samples[:, 1].max().item()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
num_epochs = 50
for epoch in range(num_epochs):
    correct_train = 0
    total_train = 0
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        inputs, labels = inputs.cuda(), labels.cuda()
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
    
    # Evaluate the model on test set
    correct_test = 0
    total_test = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data
            inputs, labels = inputs.cuda(), labels.cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()

    print('Epoch %d: Test Accuracy: %d %%' % (epoch + 1, 100 * correct_test / total_test))

    if epoch % 10 == 0:
        with torch.no_grad():
            proj_net = linear_space.project_network(model)

            X = torch.linspace(x_min*1.5, x_max*1.5, 500).cuda()
            Y = torch.linspace(y_min*1.5, y_max*1.5, 500).cuda()
            X, Y = torch.meshgrid(X, Y)
            XY = torch.stack([X, Y], dim=-1)
            XY = XY.view(-1, 2)
            Z = proj_net(XY)
            R = torch.nn.Softmax(dim=-1)(Z)[...,classes[0]].view(500, 500)
            G = torch.nn.Softmax(dim=-1)(Z)[...,classes[1]].view(500, 500)
            B = torch.nn.Softmax(dim=-1)(Z)[...,classes[2]].view(500, 500)

            plt.imshow(torch.stack([R, G, B], dim=-1).cpu().swapaxes(0,1).numpy(), extent=(1.5*x_min, 1.5*x_max, 1.5*y_min, 1.5*y_max), aspect='auto', origin='lower')
            ax = plt.gca()
            
            plotPolys(proj_net, ax=ax, x_min=1.5*x_min, x_max=1.5*x_max, y_min=1.5*y_min, y_max=1.5*y_max)
            plt.scatter(proj_samples[:, 0].cpu().numpy(), proj_samples[:, 1].cpu().numpy(), c='white', s=80, linewidths=2, edgecolors='black')
            plt.show()

print('Finished Training')
