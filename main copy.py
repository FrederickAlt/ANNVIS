import torch
import queue
import numpy as np
import matplotlib
import os
from matplotlib import pyplot as plt
from torch import nn
from math import pi
from torch.utils.data import Dataset, DataLoader
from geometry import point, poly, cut_poly, compute_new_kink, plotPolygones
from perlinNoise import generate_fractal_noise_2d
from neuralNet import Net
from videoCreator import createVideo
from line_profiler import LineProfiler
from line_profiler_decorator import profiler
from torch.utils.data import BatchSampler, RandomSampler
from numba import njit
import argparse


np.set_printoptions(precision=3)

def parse_args():
    parser = argparse.ArgumentParser(description="Your script description here")

    parser.add_argument("--hidden_num", type=int, required=True,
                        help="Number of hidden layers")
    parser.add_argument("--hidden_dim", type=int, required=True,
                        help="Dimension of each hidden layer")
    parser.add_argument("--iters", type=int, required=True,
                        help="Number of training iterations")
    parser.add_argument("--netplots", type=int, required=True,
                        help="Number of network plots")
    parser.add_argument("--batchsize", type=int, required=True,
                        help="Batch size")
    parser.add_argument("--workingDir", type=str, required=True,
                        help="Working directory path")
    parser.add_argument("--lr", type=float,
                        help="explicit learningrate")

    args = parser.parse_args()
    return args


@torch.no_grad()
@profiler
def plot_net(net,gt_data=None, iters=None, color=False):
    init_poly = poly([
        point([10.0, 10.0]), point([10.0, -10.0]), point([-10.0, -10.0]), point([-10.0, 10.0])
                     ], torch.eye(2), torch.zeros(2))
    old_polys = queue.Queue()
    old_polys.put(init_poly)
    inactive_neurones_count = 0

    for h in range(HIDDEN_NUM):
        # these are newly created subpolys of the previous
        new_polys = queue.Queue()
        inactive_neurones = set(range(HIDDEN_DIM))
        while not old_polys.empty():
            P = old_polys.get()        
            P.W = net.layers[h].weight @ P.W
            P.b = net.layers[h].weight @ P.b + net.layers[h].bias

            # initially P is the only subpolygone of itself
            sub_polys = queue.Queue()
            sub_polys.put(P)

            # for every neurone there is can be a line that might cut the subpolygones
            for i in range(len(P.b)):
                if((P.W[i,:] == 0).all()):
                    #if the row is 0 we only have to update the bias to be nonnegative
                    if P.b[i] < 0:
                        P.b[i] = 0
                    continue
                # otherwise there is a line at the level of 0
                l = compute_new_kink(P.W[i,:],P.b[i])
                new_sub_polys = queue.Queue()
                while not sub_polys.empty():
                    sub_poly = sub_polys.get()
                    split = cut_poly(sub_poly, l, i)
                    if len(split) > 1:
                        inactive_neurones.discard(i)
                    new_sub_polys.queue.extend(split)
                sub_polys = new_sub_polys
            new_polys.queue += sub_polys.queue

        old_polys = new_polys
        inactive_neurones_count += len(inactive_neurones)

    plotPolygones(old_polys.queue,outlayer=HIDDEN_NUM+1,nn=net,color=color)
    plt.title(f"iteration {iters+1} - {inactive_neurones_count} inactive neurones")
    if iters is not None:
        plt.savefig(f"ANN_bg/{iters+1}.png",bbox_inches='tight',dpi=320)
    if gt_data is not None:
        plt.figure(figsize=(10, 10))
        XX,YY,Z = gt_data
        plt.contourf(XX, YY, Z, 100)
        plotPolygones(old_polys.queue,outlayer=HIDDEN_NUM+1,nn=None,color=color)
        plt.title(f"groundtruth iteration {iters+1} - {inactive_neurones_count} inactive neurones")
        if iters is not None:
            plt.savefig(f"gt_bg/gt_{iters+1}.png",bbox_inches='tight',dpi=320)
    return len(old_polys.queue)



class CustomDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = torch.from_numpy(x_data.astype(np.float32))
        self.y_data = torch.from_numpy(y_data.astype(np.float32))
        self.length = len(x_data)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        x = self.x_data[index]
        y = self.y_data[index]
        return x,y


def main():
    global optimizer, scheduler
    print("generating noise")
    noise = generate_fractal_noise_2d([2000,2000],[2,2],octaves=2,persistence=.5)
    XX, YY = np.meshgrid(np.arange(-10, 10, .01),
                                np.arange(-10, 10, .01))
    data = np.hstack((XX.ravel().reshape(-1, 1), 
                            YY.ravel().reshape(-1, 1)))
    y = noise.reshape(-1, 1)
    Z = y.reshape(XX.shape)

    loss_fn = nn.MSELoss()
    custom_dataset = CustomDataset(data, y)
    data_loader = DataLoader(custom_dataset, 
                             sampler=BatchSampler(RandomSampler(custom_dataset), batch_size=BATCHSIZE,drop_last=False))

    # find the points where we draw the polygones by integrating the learningratescheduler and taking squareroot
    # seems to work somewhat okay to generate the frames
    lr_integral = lambda t : np.power(TRAININGITERS * np.sin(pi * t/TRAININGITERS)/(2* pi) + pi * t/2, 1/4)
    learning_rate_areas = [lr_integral(t) for t in range(TRAININGITERS)]
    max_area = learning_rate_areas[-1]
    net_creation_iters = {0}
    for t,area in enumerate(learning_rate_areas):
        if area >= len(net_creation_iters)/(NETPLOTS-1) * max_area:
            net_creation_iters.add(t)

    @torch.no_grad()
    def get_loss(net, samples=TRAININGITERS/10):
        losses = []
        net.eval()
        for iters, batch in enumerate(data_loader):
            if iters > samples:
                break
            x_batch, y_batch = batch
            prediction = net(x_batch)
            loss = loss_fn(prediction, y_batch)
            losses.append(loss)
        
        net.train()
        return np.mean(losses)


    def training_iteration(net, iters, batch, loss_running_mean = .95, net_creation_iters=net_creation_iters):   
        global optimizer, scheduler
        loss_mean = 1
        if(iters >= TRAININGITERS):
            return False
        x_batch, y_batch = batch
        prediction = net(x_batch)
        loss = loss_fn(prediction, y_batch)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss.detach()
        loss_mean = loss_mean * (1-loss_running_mean) + loss_running_mean* loss
        if iters in net_creation_iters:
            plot_net(net,gt_data = (XX, YY, Z), iters=iters)
            print(f"iter={iters+1}, loss={get_loss(net)}")
        optimizer.zero_grad()
        return True

    def tuneLr():
        global optimizer, scheduler
        # some candidates for learningrate:
        learningrates = [0.5**i for i in range(13)]
        test_losses = []

        for lr in learningrates:
            net = Net(HIDDEN_DIM,HIDDEN_NUM)
            print(f'testing learningrate={lr}')
            optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
            # not sure if the scheduler actually has to be reconstructed.
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,TRAININGITERS)
            for iters, batch in enumerate(data_loader):
                if not training_iteration(net,iters,batch,net_creation_iters=np.array([])):
                    break
            
            test_losses.append(get_loss(net))

        plt.xscale("log",base=.5)
        plt.xticks(learningrates)
        plt.plot(learningrates, test_losses)
        plt.title("loss vs. learningrate")
        plt.figure()

        return learningrates[np.nanargmin(test_losses)]
        
    net = Net(HIDDEN_DIM,HIDDEN_NUM)
    plot_net(net,gt_data = (XX, YY, Z), iters=-1)
    if args.lr == None:        
        lr = tuneLr()        
    else:
        lr = args.lr
    print(f"using learningrate={lr}")
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    # not sure if the scheduler actually has to be reconstructed.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,TRAININGITERS)
    
    for iters, batch in enumerate(data_loader):
        if not training_iteration(net,iters,batch,net_creation_iters=net_creation_iters):
            break


if __name__ == "__main__":
    matplotlib.use('Agg')
    args = parse_args()

    HIDDEN_NUM = args.hidden_num
    HIDDEN_DIM = args.hidden_dim
    TRAININGITERS = args.iters
    NETPLOTS = args.netplots
    BATCHSIZE = args.batchsize
    if not os.path.exists(args.workingDir):
        os.makedirs(args.workingDir)
    os.chdir(args.workingDir)

    if os.path.exists('ANN_bg'):
        os.system('rm -r ANN_bg')
    os.mkdir('ANN_bg')
    if os.path.exists('gt_bg'):
        os.system('rm -r gt_bg')
    os.mkdir('gt_bg')
    main()
    createVideo('',image_dir='ANN_bg/')
    createVideo('gt_',image_dir='gt_bg/')