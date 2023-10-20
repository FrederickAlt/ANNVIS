#include <list>
#include "basic_math.h"

struct point {
    double x;
    double y;
    std::list<polygone> polygones;
};

struct line_point {
    double t;
    point* p;
};

struct polygone {    

};