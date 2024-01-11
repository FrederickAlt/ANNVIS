import torch
import queue
import numpy as np
import os
import matplotlib
from matplotlib import pyplot as plt
from torch import nn
#from geometry import point, poly, cut_poly, compute_new_kink, plotPolygones
#from videoCreator import createVideo
import torch.nn.init as init

np.set_printoptions(precision=3)

# @torch.no_grad()
# def plot_net(net,gt_data=None, iters=None, color=False):
#     init_poly = poly([
#         point([10.0, 10.0]), point([10.0, -10.0]), point([-10.0, -10.0]), point([-10.0, 10.0])
#                      ], torch.eye(2), torch.zeros(2))
#     old_polys = queue.Queue()
#     old_polys.put(init_poly)
#     layers = []
#     for module in net.modules():
#         if isinstance(module, nn.Linear):
#             layers.append(module)
#             continue
#         if not isinstance(module, nn.ReLU):
#             raise NotImplementedError(f"module {module} not implemented")

#     for h in range(len(layers)):
#         # these are newly created subpolys of the previous
#         new_polys = queue.Queue()
#         while not old_polys.empty():
#             P = old_polys.get()        
#             P.W = net.layers[h].weight @ P.W
#             P.b = net.layers[h].weight @ P.b + net.layers[h].bias

#             # initially P is the only subpolygone of itself
#             sub_polys = queue.Queue()
#             sub_polys.put(P)

#             # for every neurone there is can be a line that might cut the subpolygones
#             for i in range(len(P.b)):
#                 if((P.W[i,:] == 0).all()):
#                     #if the row is 0 we only have to update the bias to be nonnegative
#                     if P.b[i] < 0:
#                         P.b[i] = 0
#                     continue
#                 # otherwise there is a line at the level of 0
#                 l = compute_new_kink(P.W[i,:],P.b[i])
#                 new_sub_polys = queue.Queue()
#                 while not sub_polys.empty():
#                     sub_poly = sub_polys.get()
#                     split = cut_poly(sub_poly, l, i)
#                     new_sub_polys.queue.extend(split)
#                 sub_polys = new_sub_polys
#             new_polys.queue += sub_polys.queue

#         old_polys = new_polys

#     plotPolygones(old_polys.queue,outlayer=len(layers)+1,nn=net,color=color)
#     plt.title(f"iteration {iters+1}.")
#     plt.savefig(f"ANN_bg/{iters+1}.png",bbox_inches='tight',dpi=320)
#     return len(old_polys.queue)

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
            print(f"{(iter+1)/iters*100:.2f}%", end='\r')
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
    plt.show()

    XX, YY = np.meshgrid(np.arange(0, 1, .01),
                            np.arange(0, 1, .01))
    
    data = np.hstack((XX.ravel().reshape(-1, 1), 
                            YY.ravel().reshape(-1, 1)))
    softmax = torch.nn.Softmax(dim=1)
    y = softmax(net(torch.from_numpy(data.astype(np.float32)))).detach().numpy()
    if (y[...,0] == 0).all() or (y[...,1] == 0).all():
        print("output neurone dead")
    Z = y[...,1].reshape(XX.shape)
    plt.figure(figsize=(10, 10))
    plt.contourf(XX, YY, Z, 100)
    plt.colorbar()
    red = sampleSet[labels[:,0] == 1]
    blue = sampleSet[labels[:,1] == 1]
    plt.scatter(red[:,0],red[:,1],color='r')
    plt.scatter(blue[:,0],blue[:,1],color='b')
    #draw 0 level set
    plt.contour(XX, YY, Z, [0.5], colors='k')
    plt.title("Output")
    plt.show()

    
if __name__ == "__main__":
    #matplotlib.use('Agg')
    
    if os.path.exists('out'):
        os.system('rm -r out')
    os.mkdir('out')    
    main()
    #createVideo('out_',image_dir='out')
