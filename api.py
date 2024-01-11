import torch
import queue
import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from geometry import point, poly, cut_poly, compute_new_kink, plotPolygones
from neuralNet import Net
from videoCreator import createVideo

np.set_printoptions(precision=3)

@torch.no_grad()
def plot_net(net,use_agg=True,save_directory="."):
    assert isinstance(net, torch.nn.Sequential), 'net must be a torch.nn.Sequential'
    layers = []
    for layer in net.modules():
        if isinstance(layer, torch.nn.Linear):
            layers.append(layer)
            continue
        if not isinstance(layer, torch.nn.ReLU):
            raise NotImplementedError(f'layer {layer} is not supported')
    if use_agg:
        matplotlib.use('Agg')

    init_poly = poly([
        point([10.0, 10.0]), point([10.0, -10.0]), point([-10.0, -10.0]), point([-10.0, 10.0])
                     ], torch.eye(2), torch.zeros(2))
    old_polys = queue.Queue()
    old_polys.put(init_poly)

    for h in range(len(layers)):
        # these are newly created subpolys of the previous
        new_polys = queue.Queue()
        while not old_polys.empty():
            P = old_polys.get()        
            P.W = layers[h].weight @ P.W
            P.b = layers[h].weight @ P.b + layers[h].bias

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
                    new_sub_polys.queue.extend(split)
                sub_polys = new_sub_polys
            new_polys.queue += sub_polys.queue

        old_polys = new_polys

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


def main():
    net = Net(HIDDEN_DIM,HIDDEN_NUM)
    plot_net(net)

if __name__ == "__main__":
    main()
    createVideo('',image_dir='ANN_bg/')
    createVideo('gt_',image_dir='gt_bg/')