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
        throw std::runtime_error("Precision error: intersection point is not on both lines.");
    #endif

    return std::pair<double,double>(t1,t2);
}

std::optional<std::pair<list<Point*>::iterator,list<Point*>::iterator>> find_intersection_with_poly(Line& l, Polygone* poly){
    
    static deque<Point*> visited_points;
    static deque<list<Point*>::iterator> iterators;
    visited_points.clear();

    list<Point*>::iterator it = poly->adj_points.begin();
    
    do
    {
        Line edge = poly->get_line(it);
        auto [t_l,t_edge] = intersect_lines(l, edge);
        
        if(t_edge <= 1 && t_edge >=0){
            points.emplace_back(edge.eval(t_edge));
            visited_points.push_back(&points.back());
            iterators.push_back(it);
        }
    } while(it != poly->adj_points.begin());
    if(visited_points.size() <= 1){
        if(visited_points.size() == 1){            
            points.pop_back();
        }
        return {};
    }
    #if DEBUG==2
    if(visited_points.size() > 2){        
        std::cout << "Warning: Intersection with more than two points occured or not 2 intersected edges." << std::endl;              
    }
    if(iterators[0] == poly->adj_points.end() || iterators[1] == poly->adj_points.end()){
        throw std::runtime_error("Iterator is end iterator. This should never happen...");
    }
    #endif
    poly->adj_points.insert(iterators[0], visited_points[0]);
    poly->adj_points.insert(iterators[1], visited_points[1]);
    visited_points[0]->val = nn.evaluate(visited_points[0]->pos, true);
    visited_points[1]->val = nn.evaluate(visited_points[1]->pos, true);
    return {{iterators[0], iterators[1]}};
}

void cut_polygone(Polygone*poly2cut, int row)
{   
    static Line l;
    l = poly2cut->L.find_level_set(row);
    auto opt = find_intersection_with_poly(l, poly2cut);

    if(!opt.has_value())
        return;

    auto [p1_it,p2_it] = opt.value();
            
    polygones.emplace_back();
    Polygone* pnewPoly = &polygones.back();

    iterate_circular(p1_it, p2_it, poly2cut->adj_points, [&](Point* p){
        pnewPoly->adj_points.push_back(p);
    });        

    list<Point*>& new_adj_points = *(new list<Point*>());
    iterate_circular(p2_it, p1_it, poly2cut->adj_points, [&](Point* p){
        new_adj_points.push_back(p);
    });

    pnewPoly->L = poly2cut->L;
    
    //replace the old polygone
    new (poly2cut) Polygone(poly2cut->L, std::move(new_adj_points));
}

Line Polygone::get_line(list<Point*>::iterator& it) 
{    
    std::pair<double,double> b = {(*it)->pos[0],(*it)->pos[1]};
    if(++it == adj_points.end())
        it = adj_points.begin();
    std::pair<double,double> v = {(*it)->pos[0]-b.first, (*it)->pos[1]-b.second};
    return Line{v, b};
}

Vector Line::eval(double t) const
{
    Vector result(2);
    
    result[0] = b.first + v.first * t;
    result[1] = b.second + v.second * t;

    return result;
}
