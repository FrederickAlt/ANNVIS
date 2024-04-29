import torch
from copy import deepcopy

# define a wrapper layer, that performs the embedding of the linear space followed by the original layer
class Embedding_Space_Layer(torch.nn.Module):
    def __init__(self, linear_space, orig_layer, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.linear_space = linear_space
        self.orig_layer = orig_layer

    def forward(self, x):
        return self.orig_layer.forward(self.linear_space.embed(x))
        
    def __call__(self, x):
        return self.forward(x)


class Linear_Space():
    def __init__(self, mean, directions, scalings):
        self.mean = mean
        self.directions = directions
        self.scalings = scalings
    
    def project(self, x):
        x = (x - self.mean).view(x.shape[0], -1)@self.directions.view(2,-1).T
        x = x / self.scalings
        return x
    
    def embed(self, x):
        x= x.view(-1,2)
        x1 = x[:,0].view(-1,1,1,1)
        x2 = x[:,1].view(-1,1,1,1)        
        y1 = x1 * self.directions[None,0,...] + self.mean[None,...]
        y2 = x2 * self.directions[None,1,...] + self.mean[None,...]
        y = y1 + y2
        return y

    
    # empedd the linear space into the network input domain to reduce the dimensionality of the input
    def project_network(self, net):
        net = deepcopy(net)
        if(isinstance(net[0], torch.nn.Linear)):

            linear_layer = net[0]
            if net[0].bias is not None:
                linear_layer.bias.data = net[0].bias.data - (net[0].weight @ self.mean).squeeze()
            linear_layer.weight.data = net[0].weight.data @ self.directions.T

            net[0] = torch.nn.Linear(2, linear_layer.out_features)
            net[0].weight.data = linear_layer.weight.data
            net[0].bias.data = linear_layer.bias.data
        
        else:
            net = torch.nn.Sequential(Embedding_Space_Layer(self, net[0]), *net[1:])
        
        return net
    

# perform a linear regression on the given samples
def linear_space_from_samples(samples):
    samples_shape = samples.shape
    samples = samples.view(samples_shape[0], -1)
    mean = torch.mean(samples, dim=0)
    centered_data = samples - mean

    X = centered_data @ centered_data.T

    # compute the eigenvalues and eigenvectors
    eigenvalues, eigenvectors = torch.linalg.eig(X)
    # sort the eigenvectors by the eigenvalues
    sorted_indices = torch.argsort(eigenvalues.real, descending=True)
    scalings = torch.sqrt(eigenvalues.real[sorted_indices[:2]])
    directions = eigenvectors[:, sorted_indices[:2]]
    directions = directions.real.T
    directions /= scalings[:,None]
    directions = directions @ centered_data

    directions = directions.view(-1,samples_shape[1], samples_shape[2], samples_shape[3]).to(samples.device)
    mean = mean.view(samples_shape[1], samples_shape[2], samples_shape[3]).to(samples.device)
    return Linear_Space(mean, directions, scalings)


def generate_random_linear_space(net):
    # Fetch the input layer
    input_layer = net[0]
    in_dim = input_layer.in_features

    # Generate a random linear space
    mean = torch.randn(in_dim)
    directions = torch.randn(in_dim, 2)

    #orthogonalize the directions
    directions, _ = torch.qr(directions)
    return Linear_Space(mean, directions)


def project_to_2d(net, linear_space):
    return linear_space.project_network(net)