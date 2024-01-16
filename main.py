from torch import nn
import torch
import matplotlib.pyplot as plt
import matplotlib
import os
from net_plotter import createVideo,plotGradients,plotNetwork

def main():
    sigma = nn.Sigmoid
    net1 = nn.Sequential(
        nn.Linear(2, 4),
        sigma(),
        nn.Linear(4, 6),
        sigma(),
        nn.Linear(6, 2),
        sigma()
    )
    sigma = nn.ReLU
    net2 = nn.Sequential(
        nn.Linear(2, 8),
        sigma(),
        nn.Linear(8, 12),
        sigma(),
        nn.Linear(12, 2),
        sigma()
    )

    net = net2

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

    iters = 1e6
    if net == net1:
        iters = 5e5
    if net == net2:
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
            plotNetwork(net,ax = ax)
            ax.scatter(red[:,0],red[:,1],color='r')
            ax.scatter(blue[:,0],blue[:,1],color='b')
            fig.savefig(f"out/out_{iter+1}.png",bbox_inches='tight',dpi=320)
        y_pred = net(sampleSet).squeeze()
        loss = loss_fn(y_pred, labels)
        loss.backward()
        losses[iter] = loss.detach()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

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