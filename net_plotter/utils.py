import torch
from copy import deepcopy

class Linear_Space():
    def __init__(self, mean, directions):
        self.support_vector = mean
        self.directions = directions
    
    def project(self, x):
        return self.directions @ (x - self.support_vector)
    
    # empedd the linear space into the network input domain to reduce the dimensionality of the input
    def project_network(self, net):
        net = deepcopy(net)
        assert isinstance(net[0], torch.nn.Linear), "First layer must be a linear layer for project_network to work"
        new_weight = self.directions @ net[0].weight.data.T
        
        # Replace the original weight with the new weight matrix in the copied network
        net[0].weight.data = new_weight.T
        
        # If the original layer had a bias term, adjust it based on the support vector in the copied network
        if net[0].bias is not None:
            net[0].bias.data = net[0].bias.data - (self.directions @ self.support_vector).squeeze()
        
        # Return the modified copy of the network
        return net
    

# perform a linear regression on the given samples
def linear_space_from_samples(samples):
    data = torch.stack(samples)
    data = data.view(data.shape[0], -1)
    mean = torch.mean(data, dim=0)
    centered_data = data - mean

    U, _, _ = torch.linalg.svd(centered_data)
    components = U[:, :2]
    directions = components.transpose(0, 1).view(2, *samples.shape)
    return Linear_Space(mean, directions)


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
        