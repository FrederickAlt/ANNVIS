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
    list<Line*> edges;
    list<Point*> adj_points;
    affine_linear L;
    Polygone(affine_linear L, list<Line*> lines, list<Point*> points) : edges(std::move(lines)), adj_points(std::move(points)), L(std::move(L)) {}
    Polygone() : edges(), adj_points() {};
};

struct Point {
    Vector v;
    deque<Polygone*> member_polygones;
    
    Point(Vector v) : v(std::move(v)), member_polygones() {};
    Point() : v(2), member_polygones() {};
};

struct Line{
    Vector v,b;
    FuzzyMap <double, Point*> points;

    Vector eval(double t) const;
    Line(Vector b,Vector v, FuzzyMap<double, Point*>  p) : v(std::move(v)), b(std::move(b)), points(std::move(p)) {};
    Line() : v(2), b(2) {};
};

bool pointOnLine(const Vector& point, const Line& line);

std::pair<std::pair<Point*,Point*>,std::pair<Polygone*,Polygone*>> cut_polygone(Polygone*p, Line*l,int row);

#if DEBUG>=1
void validityCheck(int row);
#endif

#endif