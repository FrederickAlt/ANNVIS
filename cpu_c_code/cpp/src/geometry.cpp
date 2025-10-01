#include "geometry.h"
#include "basic_math.h"
#include <cmath>
#include <algorithm>
#include "neural_network.h"
extern Neural_Network nn;
extern deque<Polygone> polygones;
extern deque<Point> points;

std::pair<double,double> intersect_lines(Line& l1, Line& l2)
{    
    std::pair<double,double>& v1 = l1.v;
    std::pair<double,double>& v2 = l2.v;
    std::pair<double,double>& b1 = l1.b;
    std::pair<double,double>& b2 = l2.b;

    std::pair<double,double> b = {b2.first - b1.first,b2.second - b1.second};

    double d = v1.first*v2.second - v1.second*v2.first;

    if(fabs(d) < PRECISION)
        return std::pair<double,double>(std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity());

    double t1 = (v2.second * b.first - v2.first * b.second) / d;
    double t2;
    if (std::abs(v2.first) > std::abs(v2.second)) {
        // Use the x component if it's not too close to zero
        t2 = ((b1.first + v1.first * t1) - b2.first) / v2.first;
    } else {
        // Use the y component
        t2 = ((b1.second + v1.second * t1) - b2.second) / v2.second;
    }

    #if DEBUG==2
    if(std::isnan(t1) || std::isnan(t2))
        throw std::runtime_error("t_i is nan. This should never happen...");
    if(fabs(l1.eval(t1)[0] - l2.eval(t2)[0]) > PRECISION)
        throw std::runtime_error("Precision error: intersection point is not on both lines. Consider compiling with coarser precision. Difference between them is: "+std::to_string(fabs(l1.eval(t1)[0] - l2.eval(t2)[0])));
    #endif

    return std::pair<double,double>(t1,t2);
}

std::pair<std::pair<Point*,int>,std::pair<Point*,int>> find_intersection_with_poly(Line& l, Polygone* poly){
    
    static deque<std::pair<Point*,int>> visited_points;
    visited_points.clear();

    list<std::pair<Point*,int>>::iterator it = poly->adj_points.begin();
    bool terminate = false;
    
    do
    {
        int prevPointLayer = (*it).second;
        Line edge = poly->get_line(it); //this increases the iterator
        if(it == poly->adj_points.begin())
            terminate = true;
        auto [t_l,t_edge] = intersect_lines(l, edge);
        
        if(t_edge <= 1 && t_edge >=0){
            points.emplace_back(edge.eval(t_edge));
            visited_points.push_back(std::pair(&points.back(), prevPointLayer));
            poly->adj_points.insert(it,std::pair(&points.back(), prevPointLayer));
            points.back().val = poly->L.eval(points.back().pos);
        }
    } while(!terminate);
    if(visited_points.size() <= 1){
        if(visited_points.size() == 1){            
            points.pop_back();
        }
        return {{0,0},{0,0}};
    }
    #if DEBUG==2
    if(visited_points.size() > 2){
        std::wcout << "Warning: Intersection with more than two points occured or not 2 intersected edges." << std::endl;              
    }
    #endif
    return {visited_points[0], visited_points[1]};
}

void cut_polygone(Polygone*poly2cut, int row, int layer)
{   
    static Line l;
    l = poly2cut->L.find_level_set(row);
    auto [p1,p2] = find_intersection_with_poly(l, poly2cut);

    if(!p1.first)
        return;

    auto p1_it = std::find(poly2cut->adj_points.begin(), poly2cut->adj_points.end(), p1);
    auto p2_it = std::find(poly2cut->adj_points.begin(), poly2cut->adj_points.end(),  p2);

    polygones.emplace_back();
    Polygone* pnewPoly = &polygones.back();

    iterate_circular(p1_it, p2_it, poly2cut->adj_points, [&](std::pair<Point*,int> p){
        pnewPoly->adj_points.push_back(p);
    });
    pnewPoly->adj_points.back().second = layer;    

    list<std::pair<Point*,int>>& new_adj_points = *(new list<std::pair<Point*,int>>());
    iterate_circular(p2_it, p1_it, poly2cut->adj_points, [&](std::pair<Point*,int> p){
        new_adj_points.push_back(p);
    });
    new_adj_points.back().second = layer;

    pnewPoly->L = poly2cut->L;
    
    //replace the old polygone
    new (poly2cut) Polygone(poly2cut->L, std::move(new_adj_points));
}

Line Polygone::get_line(list<std::pair<Point*, int>>::iterator& it) 
{    
    std::pair<double,double> b = {(*it).first->pos[0],(*it).first->pos[1]};
    if(++it == adj_points.end())
        it = adj_points.begin();
    std::pair<double,double> v = {(*it).first->pos[0]-b.first, (*it).first->pos[1]-b.second};
    return Line{v, b};
}

Vector Line::eval(double t) const
{
    Vector result(2);
    
    result[0] = b.first + v.first * t;
    result[1] = b.second + v.second * t;

    return result;
}
