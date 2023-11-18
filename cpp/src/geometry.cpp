#include "geometry.h"
#include "basic_math.h"
#include <cmath>
#include <algorithm>
#if DEBUG >= 2
#include <sstream>
#include "plotter.h"
#include "neural_network.h"

PolyPlotter lp(1920,1080);
extern Neural_Network nn;
#endif

extern deque<Polygone> polygones;
extern deque<Line> lines;
extern deque<Point> points;
extern bool plot;

Vector Line::eval(double t) const
{
    return v*t + b;
}

std::pair<double,double> intersect_lines(Line& l1, Line& l2)
{    
    Vector& v1 = l1.v;
    Vector& v2 = l2.v;
    Vector& b1 = l1.b;
    Vector& b2 = l2.b;

    Vector b = b2 - b1;

    double d = v1[0]*v2[1] - v1[1]*v2[0];

    if(fabs(d) < PRECISION)
        return std::pair<double,double>(std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity());

    double t1 = (v2[1] * b[0] - v2[0] * b[1]) / d;
    double t2;
    if (std::abs(v2[0]) > std::abs(v2[1])) {
        // Use the x component if it's not too close to zero
        t2 = ((b1[0] + v1[0] * t1) - b2[0]) / v2[0];
    } else {
        // Use the y component
        t2 = ((b1[1] + v1[1] * t1) - b2[1]) / v2[1];
    }

    #if DEBUG==2
    if(std::isnan(t1) || std::isnan(t2))
        throw std::runtime_error("t_i is nan. This should never happen...");
    if(fabs(l1.eval(t1)[0] - l2.eval(t2)[0]) > PRECISION)
        throw std::runtime_error("Precision error: intersection point is not on both lines.");
    #endif

    return std::pair<double,double>(t1,t2);
}

inline bool approximatelyEqual(double a, double b, double epsilon = PRECISION) {
    return fabs(a - b) <= epsilon;
}

bool pointOnLine(const Vector& point, const Line& line) {
    const Vector& v = line.v;
    const Vector& b = line.b;
    const Vector& p = point;

    if (v[0] == 0) {
        return approximatelyEqual(p[0], b[0]);
    } else if (v[1] == 0) {
        return approximatelyEqual(p[1], b[1]);
    } else {
        double t1 = (p[0] - b[0]) / v[0];
        double t2 = (p[1] - b[1]) / v[1];
        return approximatelyEqual(t1, t2);
    }
}

bool pointOnLine(const Point& point, const Line& line) {
    return pointOnLine(point.v, line);
}

#if DEBUG==2
void validityCheck(int row){
    for(auto& poly : polygones){
        for(auto& point : poly.adj_points){
            if(!point->member_polygones.contains(&poly))
                throw std::runtime_error("validitycheck failed: point belongs to polygone but polygone doesn't belong to point");
        }
    }
    for(auto& point : points){
        for(auto& poly : point.member_polygones){
            if(!poly->adj_points.contains(&point))
                throw std::runtime_error("validitycheck failed: polygone belongs to point but point doesn't belong to polygone");
        }
    }
    for(auto& line : lines){
        //make sure that no points that are not neighbors have the same polygone
        Point *prev=nullptr, *prev2=nullptr, *cur=nullptr;
        for(auto& pair : line.points){
            prev2 = prev;
            prev = cur;
            cur = pair.second;
        }
        if(prev2 != nullptr){
            if(prev2->member_polygones.contains_or(cur->member_polygones)){
                auto candidates = set_intersection(prev2->member_polygones, cur->member_polygones);
                if(!prev->member_polygones.contains_and(candidates))
                    throw std::runtime_error("validitycheck failed: line has a point that is not a neighbor but has the same polygone");
            }
                
        }

        //make sure all points that belong to the line actually lie on it
        for(auto& pair : line.points){
            const Point& point = *pair.second;
            if(!pointOnLine(point, line))
                throw std::runtime_error("validitycheck failed: point belongs to line but doesn't lie on it");
        }
    }

    //check that the polys are either positive or negative but not both    
    for(auto& poly : polygones)
    for(int i = 0; i < row; i++){
        bool positive=false,negative=false;
        for(auto& corner : poly.adj_points){
            double val = poly.L.eval(corner->v)[i];
            if(val < -PRECISION)
                negative = true;
            else if(val > PRECISION)
                positive = true;
        }
        if(positive && negative){
            std::cout << "polygone corners evaluated to: " << std::endl;
            for(auto& corner : poly.adj_points){
                std::cout << poly.L.eval(corner->v)[i] << std::endl;
            }
            std:: cout << "on row " << i << std::endl;
            lp.plotPolygone(poly, black);
            lp.display();
            throw std::runtime_error("validitycheck failed : polygone is both positive and negative");
        }
    }
}
#endif

void make_intersection_point(Line* edge, Line* l,double t_edge, double t_l, Point* plower_point, Point* pupper_point){
    
    //generate new Point
    points.emplace_back();
    auto p = &points.back();
    p->v = l->eval(t_l);
    #if DEBUG==2
    if(!pointOnLine(*p, *edge))
        throw std::runtime_error("evaluated point is not on line edge");
    #endif
    //find the neighbored polygones
    auto neighbor_polygones = set_intersection(pupper_point->member_polygones, plower_point->member_polygones);
    //add the point to the polygones
    for(auto poly : neighbor_polygones){
        auto found_it = poly->adj_points.find(pupper_point);         
        if(found_it == poly->adj_points.end())
            throw std::runtime_error("pupper_point not found in polygone");

        auto it = found_it;
        // does the next point follow?        
        if(++it == poly->adj_points.end())
            it = poly->adj_points.begin();
        if(*it == plower_point)
            //yes it does
            poly->adj_points.insert(it, p);
        else{
            //no it doesn't
            poly->adj_points.insert(found_it, p);
        }
            
    }

    //add the point to the lines
    l->points[t_l] = p;
    edge->points[t_edge] = p;

    //add the polygones to the point
    p->member_polygones+=neighbor_polygones;
}

struct status{
    uint8_t same : 1;
    uint8_t new_points : 1;
};

std::pair<std::pair<Point*, Point*>,std::pair<Line*,Line*>> find_intersection_with_poly(Line* l, Polygone* poly, status& s){
    
    static deque<Point*> visited_points;
    static deque<Line*> visited_edges;
    visited_points.clear();
    visited_edges.clear();
    s = {0};
    
    for(auto edge : poly->edges)
    {
        auto [t_l,t_edge] = intersect_lines(*l, *edge);
        //no intersection
        if(std::isinf(t_l)){
            if(pointOnLine(edge->b, *l))
                //this is used later to determine weither we create new poly's or find the
                //neighbors of the line that already existed as an edge
                s.same = true;
            
            continue;
        }
        //does the interssection point already exist?
        else if(edge->points.fuzzy_get(t_edge)){

            //the point is not an adjacent point to the polygone or already visited
            if(!edge->points.fuzzy_get(t_edge)->member_polygones.contains(poly) || visited_points.contains(edge->points.fuzzy_get(t_edge))){
                #if DEBUG==2
                std::cout << "point is no candidate" << std::endl;
                #endif
                continue;
            }
                        
            l->points[t_l] = edge->points.fuzzy_get(t_edge);
        }
        //point does not exist
        else{
            //check if the intersection is in the bounds of the polygone, substrack PRECISION
            //to find points that barely lie outside the polygone

            auto upper_it = edge->points.lower_bound(t_edge-PRECISION);
            
            //out of the confines of the polygone
            if (upper_it == edge->points.end() || upper_it == edge->points.begin())            
            {
                #if DEBUG==2
                std::cout << "intersection out of bounds" << std::endl;
                #endif
                continue;
            }
            
            auto lower_it = upper_it;
            lower_it--;

            //get the beneighbooring points
            auto [upper, pupper_point] = *upper_it;
            auto [lower, plower_point] = *lower_it;
        
            if(pupper_point->member_polygones.contains(poly) && plower_point->member_polygones.contains(poly)){    
                s.new_points = true;
                make_intersection_point(edge, l, t_edge, t_l, plower_point, pupper_point);
            }
            else{
                #if DEBUG==2
                std::cout << "intersection out of bounds" << std::endl;
                #endif
                continue;
            }
        }
        visited_points.push_back_unique(edge->points.fuzzy_get(t_edge));
        visited_edges.push_back_unique(edge);
        #if DEBUG ==0
        if (visited_edges.size() == 2)
            break;
        #else
        if(!pointOnLine(*edge->points.fuzzy_get(t_edge), *edge))
        throw std::runtime_error("intersectionpoint and edge don't intersect");
        #endif

    }
    if(visited_points.size() == 0){
        return {{nullptr, nullptr}, {nullptr, nullptr}};
    }
    if(visited_points.size() == 1){
        #if DEBUG==2
        std::cout << "Intersection with only one point occured." << std::endl;
        #endif
        return {{visited_points[0], nullptr}, {nullptr, nullptr}};
    }
    if(visited_points.size() > 2 || visited_edges.size() != 2){
        #if DEBUG==2
        std::cout << "Warning: Intersection with more than two points occured or not 2 intersected edges." << std::endl;
        #endif
        return {{visited_points[0], visited_points[1]}, {visited_edges[0], visited_edges[1]}};
    }
    return {{visited_points[0], visited_points[1]}, {visited_edges[0], visited_edges[1]}};
}

std::pair<std::pair<Point*,Point*>,std::pair<Polygone*,Polygone*>> cut_polygone(Polygone*poly2cut, Line* l, int row)
{    
    status s;
    
    auto[intersect_p, intersect_e] = find_intersection_with_poly(l, poly2cut, s);

    #if DEBUG>=1
    if(plot){
    for(auto edge : poly2cut->edges){
        if(edge == intersect_e.first || edge == intersect_e.second)
            lp.plotLine(*edge, red);
        else
            lp.plotLine(*edge, black);
    }
    for(auto point : poly2cut->adj_points)
    {       
        if(point == intersect_p.first || point == intersect_p.second)
            lp.plotPoint(*point, red);
        else 
            lp.plotPoint(*point, black);        
    }
    lp.plotLine(*l, blue);
    lp.display();
    }
    #endif
    
    #if DEBUG==2
    for(auto& edge : poly2cut->edges)
        if(edge == l)
            throw std::runtime_error("l is in poly2cut");
    

    if(intersect_p.first == nullptr)
        throw std::runtime_error("no intersection with poly occured.");
    #endif

    if(s.same){
        auto neighborPolys = set_intersection(intersect_p.first->member_polygones, intersect_p.second->member_polygones);
        #if DEBUG==2
        if(neighborPolys.size() ==0)
            throw std::runtime_error("neighborPolys.size() == 0");
        #endif
        if(neighborPolys.size()==1)
            return std::make_pair(intersect_p, std::make_pair(poly2cut, nullptr));
        
        return std::make_pair(intersect_p, std::make_pair(neighborPolys[0], neighborPolys[1]));
    }    

    if(!intersect_p.second)
        return std::make_pair(intersect_p, std::make_pair(poly2cut, nullptr));
    //we intersected our polygone
    else{
        auto p1_it = poly2cut->adj_points.find(intersect_p.first);
        auto p2_it = poly2cut->adj_points.find(intersect_p.second);

        #if DEBUG==2
        if(p1_it == poly2cut->adj_points.end()|| p2_it == poly2cut->adj_points.end())
            throw std::runtime_error("visited_points not found in polygone");
        #endif

        //remove the polygone from the points
        for(auto it = poly2cut->adj_points.begin(); it != poly2cut->adj_points.end(); it++){
            (*it)->member_polygones.remove(poly2cut);
        }
        
        polygones.emplace_back();
        Polygone* pnewPoly = &polygones.back();

        iterate_circular(p1_it, p2_it, poly2cut->adj_points, [&](Point* p){
            pnewPoly->adj_points.push_back(p);
            p->member_polygones.push_back(pnewPoly);
        });        

        list<Point*>& new_adj_points = *(new list<Point*>());
        iterate_circular(p2_it, p1_it, poly2cut->adj_points, [&](Point* p){
            new_adj_points.push_back(p);
            p->member_polygones.push_back(poly2cut);
        });

        auto l1_it = poly2cut->edges.find(intersect_e.first);
        auto l2_it = poly2cut->edges.find(intersect_e.second);

        #if DEBUG==2
        if(l1_it == poly2cut->edges.end()|| l2_it == poly2cut->edges.end())
            throw std::runtime_error("visited_edges not found in polygone");
        #endif

        pnewPoly->edges.push_back(l);
        iterate_circular(l1_it, l2_it, poly2cut->edges, [&](Line* pline){
            pnewPoly->edges.push_back(pline);
        });

        list<Line*>& new_edges = *(new list<Line*>());
        new_edges.push_back(l);
        iterate_circular(l2_it, l1_it, poly2cut->edges, [&](Line* pline){
            new_edges.push_back(pline);
        });
        pnewPoly->L = poly2cut->L;

        #if DEBUG==2
        if(poly2cut->edges.size() + 4 != pnewPoly->edges.size() + new_edges.size())
            throw std::runtime_error("something went wrong during poly cutting.");
        #endif
    
        //replace the old polygone
        new (poly2cut) Polygone(poly2cut->L, std::move(new_edges), std::move(new_adj_points));

        #if DEBUG>=1        
        if(plot){   
        for(auto it = poly2cut->edges.begin(); it != poly2cut->edges.end(); it++){
            lp.plotLine(**it, black);
        }        
        for(auto it = poly2cut->adj_points.begin(); it != poly2cut->adj_points.end(); it++){
            lp.plotPoint(**it, black);
        }
        lp.display();

        for(auto it = pnewPoly->edges.begin(); it != pnewPoly->edges.end(); it++){
            lp.plotLine(**it, black);
        }        
        for(auto it = pnewPoly->adj_points.begin(); it != pnewPoly->adj_points.end(); it++){
            lp.plotPoint(**it, black);
        }
        lp.display();
        }
        validityCheck(row);
        #endif     

        return std::make_pair(intersect_p, std::make_pair(poly2cut, pnewPoly));
    }
}
