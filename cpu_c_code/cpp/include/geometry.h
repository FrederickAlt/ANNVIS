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
    //The int is a dirty way of remembering to which layer the line starting at this point belongs
    list<std::pair<Point*, int32_t>> adj_points;
    affine_linear L;
    Polygone(affine_linear L, list<std::pair<Point*, int>> points) : adj_points(std::move(points)), L(std::move(L)) {}
    Polygone() :adj_points() {};

    Line get_line(list<std::pair<Point*, int>>::iterator& it);
};

struct Point {
    Vector pos;
    Vector val; //holds a temporary value which represents the output of a hidden layer neurone for this point

    Point(Vector pos) : pos(std::move(pos)), val() {}
    Point() : pos(), val() {}
};

struct Line{
    std::pair<double,double> v, b;

    Vector eval(double t) const;
};

void cut_polygone(Polygone*p, int row, int layer);

#endif