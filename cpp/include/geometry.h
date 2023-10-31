#include <map>
#include <unordered_set>
#include "utils.h"
#include "basic_math.h"

#ifndef GEOMETRY_H
#define GEOMETRY_H

class Line;
class Point;

class Polygone {
    public:
    DynamicArray<Line*> edges;
    DynamicArray<Point*> adj_points;
    affine_linear L;
    Polygone(affine_linear L, DynamicArray<Line*> lines, DynamicArray<Point*> points) : edges(std::move(lines)), adj_points(std::move(points)), L(std::move(L)) {}
    Polygone() : edges(4), adj_points(4) {};
};

struct Point {
    Vector v;
    std::unordered_set<Polygone*> member_polygones;
};

struct Line{
    Vector v,b;
    std::map <float, Point*> points;

    Vector eval(float t);
    Line(Vector v, Vector b, std::map<float, Point*>  p) : v(std::move(v)), b(std::move(b)), points(std::move(p)) {};
    Line() : v(2), b(2) {};
};

//computes the intersection of the lines, generates a new point with the intersection coordinates and adds it to the points array and lines maps
std::pair<float,float> intersect_lines(Line const* l1,Line const* l2);

std::pair<Point*,Point*> cut_polygone(Polygone *&p, Line *&l);

#endif