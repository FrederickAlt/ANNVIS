import torch
import numpy as np
from matplotlib import pyplot as plt
from neuralNet import Net
from numba import njit


def crange(start, stop, modulo):
    index = start
    while index != stop:
        yield index
        index = (index + 1) % modulo


class point():
    def __init__(self, data, atInfinity = False, isVirtual = False):
        self.data = torch.tensor(data) if not isinstance(data, torch.Tensor) else data            
        self.atInfinity = atInfinity
        self.isVirtual = isVirtual


class line:
    # a line is represented as an offset vector b and direction vector v
    def __init__(self, b, v, atInfinity = False, valid_t = lambda t : True):
        self.b = b
        self.v = v        
        self.atInfinity = atInfinity
        self.valid_t = valid_t

    @classmethod
    def line_from_x_to_y(cls,x,y):
        atInfinity = False
        if x.atInfinity:
            if y.atInfinity:
                b = x.data
                v = y.data-x.data
                valid_t = lambda t : 1>=t>=0
                atInfinity = True
            else:
                b = y.data
                #this way the lines are connecting the points in a circle
                v = -x.data
                valid_t = lambda t : t<=0
        else:
            if y.atInfinity:
                b = x.data
                v = y.data
                valid_t = lambda t : t>=0
            else:
                b = x.data
                v = y.data - x.data
                valid_t = lambda t : 1>t>=0

        return cls(b,v, atInfinity, valid_t)

    def __call__(self, t):
        return self.b + self.v * t

    @torch.no_grad()
    def compute_intersection(self, l):
        b = self.b - l.b if self.atInfinity == False else self.b
        A = torch.stack([-self.v,l.v],dim=1)
        d = (A[0,0]*A[1,1] - A[1,0]*A[0,1])
        if d == 0:
            return None
        t = (A[1,1]*b[0] - A[0,1] * b[1])/d
        if not self.valid_t(t):                
            return None        
        return point(self(t), atInfinity = self.atInfinity)
    # def compute_intersection(self, l):
    #     b = self.b - l.b if self.atInfinity == False else self.b
    #     A = torch.stack([-self.v,l.v],dim=1)
    #     try:
    #         t,_ = torch.linalg.solve(A,b)
    #         if not self.valid_t(t):                
    #             return None
    #         return point(self(t), atInfinity = self.atInfinity)
    #     except torch._C._LinAlgError as e:
    #         return None



class poly:
    def __init__(self, pointlist : list[point], weights : torch.tensor, bias : torch.tensor):
        # this is ment as a circular list. The edges are those that connect succesive nodes and the last with the first
        self.nodes = pointlist
        # Weight and bias for the affine map on the polygone (in euclidian coordinates)
        self.W = weights
        self.b = bias        

    # returns the next line of the polygone. Index i is the line from x_(i-1) -> x_i
    # in case that the line connects two points at infinity returns two lines
    def get_line(self,i):
        # this line computes for what t the intersection is valid
        return line.line_from_x_to_y(self.nodes[i-1],self.nodes[i])

    def get_lines(self):
        for i,_ in enumerate(self.nodes):
            yield self.get_line(i)

    @njit
    @torch.no_grad()
    def contains(self,X):        
        out = torch.ones(X.shape[0], dtype=torch.bool)
        for line in self.get_lines():            
            v = line.v.data
            v_rotate = torch.tensor([v[1], -v[0]])
            c = v_rotate.dot(line.b.data)
            out &= (X@v_rotate >= c)
        return out


# given an affine linear function with 1D output, find the line defined by b + wx = 0
# return directions v, offset c
@torch.no_grad()
def compute_new_kink(w,b):
    v = torch.tensor([1, -w[0]/w[1]])
    c = torch.tensor([0, -b/w[1]])
    return line(c,v)

@torch.no_grad()
def plotPolygones(l : list[poly],outlayer, nn=None, extent={'x_min': -10.0, 'x_max': 10.0, 'y_min': -10.0, 'y_max': 10.0}, 
                  num_samples=1000, levels=100, axis=None, color=False):
    x_min = extent['x_min']
    x_max = extent['x_max']
    y_min = extent['y_min']
    y_max = extent['y_max']

    if isinstance(nn,Net):
        spacing = min(x_max - x_min, y_max - y_min) / num_samples

        XX, YY = np.meshgrid(np.arange(x_min, x_max, spacing),
                             np.arange(y_min, y_max, spacing))

        data = np.hstack((XX.ravel().reshape(-1, 1), 
                          YY.ravel().reshape(-1, 1)))

        data_t = torch.FloatTensor(data)
        y = nn.output_of_layer(outlayer, data_t).sum(dim=1)

        Z = y.detach().numpy().reshape(XX.shape)

        plt.figure(figsize=(10, 10))
        plt.contourf(XX, YY, Z, levels)

    elif nn != None:        
        spacing = min(x_max - x_min, y_max - y_min) / num_samples

        XX, YY = np.meshgrid(np.arange(x_min, x_max, spacing),
                             np.arange(y_min, y_max, spacing))

        data = np.hstack((XX.ravel().reshape(-1, 1), 
                          YY.ravel().reshape(-1, 1)))

        data_t = torch.FloatTensor(data)
        y = torch.zeros(data_t.shape[0], len(l[0].b)).sum(dim=1)
        for p in l:
            mask = p.contains(data_t)
            Y = data_t @ p.W.T + p.b
            Y= Y.sum(dim=1)
            y[mask] =  Y[mask]

        Z = y.detach().numpy().reshape(XX.shape)

        plt.figure(figsize=(10, 10))
        plt.contourf(XX, YY, Z, levels)

    for p in l:
        X = [n.data[0] for n in p.nodes]
        X.append(p.nodes[0].data[0])
        Y = [n.data[1] for n in p.nodes]
        Y.append(p.nodes[0].data[1])
        if color:
            plt.plot(X,Y)
        else:
            plt.plot(X,Y, color='k', lw=.1)
            
    # if SAVEIMAGES:
    #     plt.savefig(f"iteration_{iters+1}.png")

@torch.no_grad()
def plotLine(line,color='blue'):
    v = line.v
    b = line.b
    v[1] = v[1]/v[0]
    plt.axline(b, slope=v[1],color=color)


# w is the direction in which we have inclination
@torch.no_grad()
def cut_poly(p : poly, l : line, n):
    w_n = p.W[n,:]
    b_n = p.b[n]
    cuts = []
    for i, poly_line in enumerate(p.get_lines()):
        cut = poly_line.compute_intersection(l)
        if cut is not None:
            cuts.append((i,cut))

    if len(cuts) not in (0,2):
        plt.title(f"Warning: There have been {len(cuts)} cuts in the polygone.")
        
    if len(cuts) == 2:        
        i0,c0 = cuts[0]
        i1,c1 = cuts[1]
        assert abs(p.W @ c0.data + p.b)[n] < 1e-3 and abs(p.W @ c1.data + p.b)[n] < 1e-3, "The cuts don't lie on the 0 level set"
        #this will be affine linear map for the relu deactivated part of the polygone
        W_zero = p.W.clone()
        W_zero[n,:] = 0.0
        b_zero = p.b.clone()
        b_zero[n] = 0.0
        #in case we cut exactly through a node we do not want to add it twice. Thus make sure the cut is distinct
        p0_list = [c0] if not (c0.data == p.nodes[i0].data).all() else []
        #if both cuts are at infinity the added line is parallel to all of the sides of the polygone. Thus we need
        #a virtual support point
        if c0.atInfinity and c1.atInfinity:
            for i in crange(i0,i1,len(p.nodes)):
                p0_list.append(p.nodes[i])
            p0_list.append(c1)
            p0_list.append(point(l.b,isVirtual = True))
        else:
        #otherwise we can remove any virtual point
            for i in crange(i0,i1,len(p.nodes)):
                if not p.nodes[i].isVirtual:
                    p0_list.append(p.nodes[i])
            if not (c1.data == p.nodes[i1].data).all():
                p0_list.append(c1)

        #same logic for the other split of the polygone
        p1_list = [c1]
        if c0.atInfinity and c1.atInfinity:
            for i in crange(i1,i0,len(p.nodes)):
                p1_list.append(p.nodes[i])
            p1_list.append(c0)
            p1_list.append(point(l.b,isVirtual = True))
        else:
            for i in crange(i1,i0,len(p.nodes)):
                if not p.nodes[i].isVirtual:
                    p1_list.append(p.nodes[i])
            p1_list.append(c0)

        #decide which polygone is smaller than 0
        if p.get_line(i0).v.dot(w_n) > 0:
            assert p.get_line(i1).v.dot(w_n) < 0, "the poly seems to be non circular"
            p0 = poly(p0_list, p.W.clone(), p.b.clone())
            p1 = poly(p1_list, W_zero, b_zero)
        elif p.get_line(i0).v.dot(w_n) < 0:
            assert p.get_line(i1).v.dot(w_n) > 0, "the poly seems to be non circular"
            p0 = poly(p0_list, W_zero, b_zero)
            p1 = poly(p1_list, p.W.clone(), p.b.clone())
        else:
            #this case should never happen
            print("Warning: w is orthogonal to new line.")
            print(w_n)
      
        return [p0,p1]
    else:
        #update the old polygone            
        #since we got no intersection we can just grab one non infinite point of the poly and check on which side
        #of the line it lies
        for node in p.nodes:
            if not node.atInfinity:
                x0 = node
                break
        test_line = line(x0.data, w_n, valid_t = lambda t: t <0)
        if test_line.compute_intersection(l) is None:
            p.W[n,:] = torch.zeros_like(w_n)
            p.b[n] = 0
        return [p]