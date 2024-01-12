import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from neuralNet import Net
from wrapper import generateLines

# Create your net and generate lines
net = Net(25, 5)
lineArray, layers = generateLines(net)

print(layers)

# Find the largest integer in layers
L = max(layers)

# Generate colors for all integers between 0 and L
colors = plt.cm.jet(np.linspace(0, 1, L+1)) # Using the jet colormap

# Create a list of line segments with corresponding colors
line_segments = [((line[0][0], line[0][1]), (line[1][0], line[1][1])) for line in lineArray]
line_colors = [colors[layers[i]] for i in range(len(lineArray))]

# Create a LineCollection object
lc = LineCollection(line_segments, colors=line_colors, linewidths=1)

fig, ax = plt.subplots()
ax.add_collection(lc)

# Set limits if necessary
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)

# Optional: remove axes for a cleaner look
ax.axis('off')

plt.show()
