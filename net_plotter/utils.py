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
    
def markov_reduce(net, x_min,x_max,y_min,y_max, resolution=1000):
    net = deepcopy(net)
    device = net[0].weight.device
    # Create a meshgrid
    x = torch.linspace(x_min, x_max, resolution)
    y = torch.linspace(y_min, y_max, resolution)
    X, Y = torch.meshgrid(x, y)
    Z = torch.stack((X, Y), dim=-1).view(-1, 2)
    Z = Z.to(device)

    # Dictionary to store the activation information for batches
    activation_status = {f'relu_{i}': None for i, layer in enumerate(net) if isinstance(layer, torch.nn.ReLU)}

    # Define the hook function
    def record_activation_status(layer_name):
        def hook(module, input, output):
            condition = (output > 0).all(dim=0) | (output <= 0).all(dim=0)
            activation_status[layer_name] = condition if activation_status[layer_name] is None else activation_status[layer_name] & condition
        return hook

    # Attach the hook to each ReLU layer
    for i, layer in enumerate(net):
        if isinstance(layer, torch.nn.ReLU):
            layer_name = f'relu_{i}'
            net[i].register_forward_hook(record_activation_status(layer_name))

    # Forward pass
    with torch.no_grad():
        Z = net(Z)

    # Reducing the network
    reduced_layers = []
    for i, layer in enumerate(net):
        if isinstance(layer, torch.nn.Linear):
            next_is_relu = (i + 1 < len(net)) and isinstance(net[i + 1], torch.nn.ReLU)
            if next_is_relu:
                layer_name = f'relu_{i+1}'
                # Get the status of next ReLU layer
                status = activation_status[layer_name]
                if status is not None:
                    # Modify the weight and bias considering the status of ReLU neurons
                    # Remove neurons that are always inactive
                    active_neurons = status
                    if layer.out_features == len(active_neurons):
                        layer.weight = torch.nn.Parameter(layer.weight[active_neurons])
                        layer.bias = torch.nn.Parameter(layer.bias[active_neurons] if layer.bias is not None else None)
                        # Skip the next ReLU layer if all neurons are always active or always inactive
                        if not status.any() or status.all():
                            continue  # Skip adding ReLU to the reduced model
            reduced_layers.append(layer)
        elif not isinstance(layer, torch.nn.ReLU):  # Add non-ReLU, non-Linear layers directly
            reduced_layers.append(layer)

    # Create a new reduced model
    reduced_net = torch.nn.Sequential(*reduced_layers)
    return reduced_net   
