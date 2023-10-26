#include "utils.h"
#include <map>

#ifndef GEOMETRY_H
#define GEOMETRY_H

extern DynamicArray<Line> lines;
extern DynamicArray<Point> points;

//computes the intersection of the lines, generates a new point with the intersection coordinates and adds it to the points array and lines maps
std::pair<float,float> intersect_lines(const Line l1,const Line l2);

void cut_polygone(Polygone*& p, Line*& l, Point*& origin);

class Polygone {
    public:
    DynamicArray<Line*> edges;
    DynamicArray<Point*> corners;
    affine_linear L;
    Polygone(affine_linear L, DynamicArray<Line*> lines, DynamicArray<Point*> points) : L(L), edges(std::move(lines)), corners(std::move(points)) {}
    Polygone(affine_linear L) : L(L) {}
};

struct Point {
    Vector v;
    DynamicArray<Polygone*> member_polygones;
};

struct Line{
    Vector v,b;
    std::map <float, Point*> points;

    Vector eval(float t);
};

#endif