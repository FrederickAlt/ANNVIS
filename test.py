import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from neuralNet import Net
from wrapper import generateLines

# Create your net and generate lines
net = Net(50, 5)
arr = generateLines(net)

# Create a list of line segments
line_segments = [((line[0][0], line[0][1]), (line[1][0], line[1][1])) for line in arr]

# Create a LineCollection object
lc = LineCollection(line_segments, colors='black', linewidths=1)

fig, ax = plt.subplots()
ax.add_collection(lc)

# Set limits if necessary
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)

# Optional: remove axes for a cleaner look
ax.axis('off')

plt.show()