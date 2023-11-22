import torch
import numpy as np
import matplotlib
import os
from matplotlib import pyplot as plt
from torch import nn
from math import pi
from perlinNoise import generate_fractal_noise_2d
from neuralNet import Net
from videoCreator import createVideo
from matplotlib.collections import LineCollection
import argparse
from wrapper import generateLines
import multiprocessing as mp

def save_plot_worker(queue):
    while True:
        task = queue.get()
        if task is None:  # A way to signal the process to end
            break
        fig, filename, dpi = task
        fig.savefig(filename, bbox_inches='tight', dpi=dpi)
        plt.close(fig)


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


def plot_net(net,prediction, gt_data=None, iteration=None):

    # use custom library to generate lines
    arr = generateLines(net)

    # Create a list of line segments of structure ((x1,y1),(x2,y2), ... )
    line_segments = [((line[0][0], line[0][1]), (line[1][0], line[1][1])) for line in arr]

    # Create a LineCollection object from it
    lc = LineCollection(line_segments, colors='green', linewidths=.8)
    
    # draw the background if gt_data is given
    if gt_data is not None:
        plt.figure(figsize=(10, 10))
        plt.imshow(gt_data, extent=(-10, 10, -10, 10), aspect='auto', interpolation='none', cmap='gray')

        # plot the lines
        plt.gca().add_collection(lc)
        plt.xlim(-10, 10)
        plt.ylim(-10, 10)
        plt.axis('off')
        if iteration is not None:
            fig = plt.gcf()
            save_queue.put((fig, f"gt_bg/gt_{iteration+1}.png", 320))

        # otherwise matplot complains
        lc = LineCollection(line_segments, colors='green', linewidths=.8)
    
    plt.figure(figsize=(10, 10))    
    plt.imshow(prediction, extent=(-10, 10, -10, 10), aspect='auto', interpolation='none', cmap='gray')

    # plot the lines
    plt.gca().add_collection(lc)
    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.axis('off')
    if iteration is not None:
        fig = plt.gcf()
        save_queue.put((fig, f"ANN_bg/ANN_{iteration+1}.png", 320))


# class CustomDataset(Dataset):
#     def __init__(self, x_data, y_data):
#         self.x_data = torch.from_numpy(x_data.astype(np.float32))
#         self.y_data = torch.from_numpy(y_data.astype(np.float32))
#         self.length = len(x_data)

#     def __len__(self):
#         return self.length

#     def __getitem__(self, index):
#         x = self.x_data[index]
#         y = self.y_data[index]
#         return x,y


class myDataLoader():

    def __init__(self, batchsize, data_x, data_y) -> None:
        self.batchsize = batchsize
        self.data_x = torch.tensor(data_x,dtype=torch.float32)
        self.data_y = torch.tensor(data_y,dtype=torch.float32)

    def __iter__(self):
        return self
    
    def __next__(self):
        indices = np.random.randint(0, len(self.data_x), size=self.batchsize)
        return self.data_x[indices], self.data_y[indices]


def main():
    global optimizer, scheduler
    print("generating noise")
    noise = generate_fractal_noise_2d([2000,2000],[2,2],octaves=2,persistence=.5)
    XX, YY = np.meshgrid(np.arange(-10, 10, .01,dtype=np.float32),
                                np.arange(-10, 10, .01,dtype=np.float32))
    data = np.hstack((XX.ravel().reshape(-1, 1), 
                            YY.ravel().reshape(-1, 1)),dtype=np.float32)
    data = torch.tensor(data,dtype=torch.float32)
    y = noise.reshape(-1, 1)

    loss_fn = nn.MSELoss()
    data_loader = myDataLoader(BATCHSIZE,data, y)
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
            print(f"iter={iters+1}, loss={get_loss(net)}")
            prediction = net(data).detach().numpy().reshape(XX.shape)
            plot_net(net,prediction,gt_data = noise, iteration=iters)
            print()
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
    if args.lr == None:        
        lr = tuneLr()        
    else:
        lr = args.lr
    print(f"using learningrate={lr}")
    print(f"iter=0, loss={get_loss(net)}")
    prediction = net(data).detach().numpy().reshape(XX.shape)
    plot_net(net,prediction,gt_data = noise, iteration=-1)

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
    save_queue = mp.Queue()
    save_process = mp.Process(target=save_plot_worker, args=(save_queue,))
    save_process.start()
    main()
    createVideo('ANN_',image_dir='ANN_bg/')
    createVideo('gt_',image_dir='gt_bg/')