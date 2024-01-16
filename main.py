from torch import nn
import torch
import matplotlib.pyplot as plt
import matplotlib
import os
from net_plotter import createVideo,plotGradients,plotNetwork

class substractWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        return out[...,1] - out[...,0]


def main():
    sigma = nn.ReLU
    net = nn.Sequential(
        nn.Linear(2, 8),
        sigma(),
        nn.Linear(8, 12),
        sigma(),
        nn.Linear(12, 2),
        sigma()
    )

    combined = substractWrapper(net)

    loss_fn = nn.MSELoss()

    sampleSet = torch.tensor([[0.1,0.3,0.1,0.6,0.4,0.6,0.5,0.9,0.4,0.7],
                              [0.1,0.4,0.5,0.9,0.2,0.3,0.6,0.2,0.4,0.6]], dtype=torch.float32).T
    
    torch.use_deterministic_algorithms(True)
    Seed = torch.seed()
    Seed = 7554637439010071623
    _ = torch.manual_seed(Seed)
    print("Seed: %i"%Seed)
    # print("Seed: %i"%torch.seed())
    for i, layer in enumerate(net):
        if isinstance(layer, nn.Linear):
            print("random initialization layer ",i)
            nn.init.normal_(layer.weight, mean=0, std=0.5)
            nn.init.normal_(layer.bias, mean=0, std=0.5)

    labels = torch.tensor(   [[ 1. , 1. , 1. , 1. , 1. , 0. , 0. , 0. , 0. , 0.],
                             [ 0. , 0. , 0. , 0. , 0. , 1. , 1. , 1. , 1. , 1.]], dtype=torch.float32).T
    
    red = sampleSet[labels[:,0] == 1]
    blue = sampleSet[labels[:,1] == 1]

    iters = 3e4
    losses = torch.zeros(int(iters))
    print("run SGD (%i iteration)" % iters)
    optimizer = torch.optim.SGD(net.parameters(), lr=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,iters)

    for iter in range(int(iters)):
        if (iter+1) % 1000 == 0:
            print(f"{iter/iters*100:.2f}%", end='\r')
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.set_title(f"iteration {iter+1}.")
            plotNetwork(combined,ax = ax, x_min=0, x_max=1, y_min=0, y_max=1)
            ax.scatter(red[:,0],red[:,1],color='r')
            ax.scatter(blue[:,0],blue[:,1],color='b')
            fig.savefig(f"out/out_{iter+1}.png",bbox_inches='tight',dpi=320)

            fig, ax = plt.subplots(figsize=(10, 10))
            ax.set_title(f"iteration {iter+1}.")
            plotGradients(combined,ax = ax, x_min=0, x_max=1, y_min=0, y_max=1)
            ax.scatter(red[:,0],red[:,1],color='r')
            ax.scatter(blue[:,0],blue[:,1],color='b')
            fig.savefig(f"out/grad_{iter+1}.png",bbox_inches='tight',dpi=320)
        y_pred = net(sampleSet).squeeze()
        loss = loss_fn(y_pred, labels)
        loss.backward()
        losses[iter] = loss.detach()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    plt.figure()
    plt.plot(losses)
    plt.yscale('log')
    plt.title("Loss")
    plt.savefig("loss.png",bbox_inches='tight',dpi=320)

    
if __name__ == "__main__":
    matplotlib.use('Agg')
    
    if os.path.exists('out'):
        os.system('rm -r out')
    os.mkdir('out')    
    main()
    createVideo('out_',image_dir='out')
    createVideo('grad_',image_dir='out')