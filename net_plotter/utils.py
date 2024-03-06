import torch
from copy import deepcopy

class Linear_Space():
    def __init__(self, mean, directions):
        self.support_vector = mean
        self.directions = directions
    
    def project(self, x):
        return ((x - self.support_vector)@self.directions)
    
    # empedd the linear space into the network input domain to reduce the dimensionality of the input
    def project_network(self, net):
        net = deepcopy(net)
        assert isinstance(net[0], torch.nn.Linear), "First layer must be a linear layer for project_network to work"

        linear_layer = net[0]
        if net[0].bias is not None:
            linear_layer.bias.data = net[0].bias.data - (net[0].weight @ self.support_vector).squeeze()
        linear_layer.weight.data = net[0].weight.data @ self.directions

        net[0] = torch.nn.Linear(2, linear_layer.out_features)
        net[0].weight.data = linear_layer.weight.data
        net[0].bias.data = linear_layer.bias.data
        
        return net
    

# perform a linear regression on the given samples
def linear_space_from_samples(samples):
    mean = torch.mean(samples, dim=0)
    centered_data = samples - mean

    U, EV, V = torch.linalg.svd(centered_data)
    components = V[:2,:].T
    #components = torch.sqrt(EV[:2])[None,:] * components
    return Linear_Space(mean, components)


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
        