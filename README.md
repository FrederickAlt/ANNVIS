## Requirements
You need to install numpy and pytorch. If you want to use cuda, install pytorch with cuda support. Otherwise the code default to cpu usuage.
The cuda binaries are compiled for SM61 so you need at minimum a gtx 1050 or similar for cuda support

## Install ##

Simply run:
```console
pip install git+https://zivgitlab.uni-muenster.de/f_altr02/annvis.git@v0.1.7#egg=net_plotter
```

## Examples ##

The usuage is very simple, you can check examples in the examples folder.

## The algorithm 
![test](images/algo.png)

## TODO
- [X] Unify repo
- [ ] Test Cuda code again
- [ ] Upload to PyPI