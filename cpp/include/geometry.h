#include <map>
#include <unordered_set>
#include "utils.h"
#include "basic_math.h"

#ifndef GEOMETRY_H
#define GEOMETRY_H

struct Line;
struct Point;
struct Polygone;

struct Polygone {
    DynamicArray<RelativePtr<Line>> edges;
    DynamicArray<RelativePtr<Point>> adj_points;
    affine_linear L;
    Polygone(affine_linear L, DynamicArray<RelativePtr<Line>> lines, DynamicArray<RelativePtr<Point>> points) : edges(std::move(lines)), adj_points(std::move(points)), L(std::move(L)) {}
    Polygone() : edges(), adj_points() {};
};

struct Point {
    Vector v;
    std::unordered_set<RelativePtr<Polygone>> member_polygones;
    
    Point(Vector v) : v(std::move(v)), member_polygones() {};
    Point() : v(2), member_polygones() {};
};

struct Line{
    Vector v,b;
    std::map <float, RelativePtr<Point>> points;

    Vector eval(float t);
    Line(Vector v, Vector b, std::map<float, RelativePtr<Point>>  p) : v(std::move(v)), b(std::move(b)), points(std::move(p)) {};
    Line() : v(2), b(2) {};
};

//computes the intersection of the lines, generates a new point with the intersection coordinates and adds it to the points array and lines maps
std::pair<float,float> intersect_lines(Line const* l1,Line const* l2);

std::pair<RelativePtr<Point>,RelativePtr<Point>> cut_polygone(RelativePtr<Polygone>p, RelativePtr<Line>l);

#endif