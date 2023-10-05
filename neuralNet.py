from torch import nn

class Net(nn.Module):

    def __init__(self, hidden_dim, hidden_num,input_dim=2,output_dim=1):
        super(Net, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.hidden_num = hidden_num
        
        self.layers = [nn.Linear(input_dim, hidden_dim)]
        for i in range(hidden_num - 1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.layers = nn.ModuleList(self.layers)
        
    def forward(self, x):
        for l in self.layers:
            x = l(x)
            if l is not self.layers[-1]:
                x = nn.functional.relu(x)
        return x
    
    def output_of_layer(self, i, x):
        for l in self.layers[:i]:
            x = l(x)
            if l is not self.layers[-1]:
                x = nn.functional.relu(x)
        return x