#include "utils.h"
#include <map>

#ifndef GEOMETRY_H
#define GEOMETRY_H

struct polygone {
    affine_linear L;
    DynamicArray<point> points;
    DynamicArray<line> lines;
};

struct point {
    vector v;
    DynamicArray<polygone*> polygones;
};

struct line{
    vector v,b;
    std::map <float, point*> points;
};

#endif