#include "geometry.h"
#include "basic_math.h"
#include <cmath>
#ifdef DEBUG
#include "plotter.h"
#endif

extern DynamicArray<Polygone> polygones;
extern DynamicArray<Line> lines;
extern DynamicArray<Point> points;

Vector Line::eval(float t)
{
    return v*t + b;
}

std::pair<float,float> intersect_lines(Line& l1, Line& l2)
{
    if (&l1 == &l2)
        return std::pair<float,float>(std::nan("1"),std::nan("1"));

    Vector& v1 = l1.v;
    Vector& v2 = l2.v;
    Vector& b1 = l1.b;
    Vector& b2 = l2.b;

    Vector b = b2 - b1;

    float d = v1[0]*v2[1] - v1[1]*v2[0];
    float t1 = (v2[1] * b[0] - v2[0] * b[1]) / d;
    float t2;
    if (std::abs(v2[0]) > std::numeric_limits<float>::epsilon()) {
        // Use the x component if it's not too close to zero
        t2 = ((b1[0] + v1[0] * t1) - b2[0]) / v2[0];
    } else {
        // Use the y component
        t2 = ((b1[1] + v1[1] * t1) - b2[1]) / v2[1];
    }

    return std::pair<float,float>(t1,t2);
}

void make_intersection_point(RelativePtr<Line> edge, RelativePtr<Line> l,float t_edge, float t_l, RelativePtr<Point> plower_point, RelativePtr<Point> pupper_point){
    
    //generate new Point
    points.emplace_back();
    auto p = RelativePtr(points, points.get_size()-1);
    p->v = l->eval(t_l);
    //find the neighbored polygones
    auto neighbor_polygones = set_intersection(pupper_point->member_polygones, plower_point->member_polygones);
    //add the point to the polygones
    for(auto poly : neighbor_polygones){
        size_t min_idx = plower_point.getOffset() < pupper_point.getOffset() ? plower_point.getOffset() : pupper_point.getOffset();
        //this makes sure that the new point does not break the circular ordering of the points
        poly->adj_points.insert(min_idx, p);
        }

    //add the point to the lines
    l->points[t_l] = p;
    edge->points[t_edge] = p;

    //add the polygones to the point
    p->member_polygones += neighbor_polygones;
}

std::pair<RelativePtr<Point>,RelativePtr<Point>> cut_polygone(RelativePtr<Polygone>poly2cut, RelativePtr<Line>l)
{
    static DynamicArray<RelativePtr<Point>> visited_points(2);
    static DynamicArray<RelativePtr<Line>> visited_edges(2);

    #ifdef DEBUG
    if(visited_points.get_capacity() != 2)
        throw std::runtime_error("visited_points array larger than expected");
    #endif

    visited_points.clear();    
    visited_edges.clear();

    for(auto edge : poly2cut->edges)
    {
        #ifdef DEBUG
        //plot the lines of the polygone and the line we are cutting with
        LinePlotter lp(600, 800, "cutting Poly");
        
        lp.plotLine(edge.get(), 2, "black");
        lp.plotLine(l.get(), 2, "red");
        #endif

        auto [t_l,t_edge] = intersect_lines(l.get(), edge.get());
        //no intersection
        if(std::isinf(t_l) || std::isnan(t_l)){
            #ifdef DEBUG
            std::cout << "Lines don't intersect because t_lt is invalid " << std::endl;
            lp.display();
            #endif            
            continue;
        }


        #ifdef DEBUG
        lp.plotPoint(edge->eval(t_edge));
        std::cout << "Point is: (" << edge->eval(t_edge)[0] << "," << edge->eval(t_edge)[1] << ")" << std::endl;
        #endif

        //does the point already exist?
        if(edge->points.count(t_edge)){
            //the point is not an adjacent point to the polygone or already visited_points
            if(!edge->points[t_edge]->member_polygones.contains(poly2cut) || visited_points.contains(edge->points[t_edge]))
            {
                #ifdef DEBUG
                std::cout << "Point: (" << edge->points[t_edge]->v[0] << "," << edge->points[t_edge]->v[1] << ") is not an adjacent point to the polygone or already visited_points" << std::endl;
                lp.display();
                #endif
                continue;
            }
            //add the point to the line
            l->points[t_l] = edge->points[t_edge];
        }
        else{
            //check if the intersection is in the bounds of the polygone
            auto upper_it = edge->points.upper_bound(t_edge);
            auto lower_it = edge->points.lower_bound(t_edge);

            //out of the confines of the polygone
            if (upper_it == edge->points.end() || lower_it == edge->points.end())
            {
                #ifdef DEBUG
                std::cout << "lines don't intersect because the intersection is out of the bounds of the polygone" << std::endl;
                lp.display();
                #endif
                continue;
            }

            //get the beneighbooring points
            auto [upper, pupper_point] = *upper_it;
            auto [lower, plower_point] = *lower_it;

            //is the intersection within the confines of the polygone?
            if(pupper_point->member_polygones.contains(poly2cut) && plower_point->member_polygones.contains(poly2cut)){
                make_intersection_point(edge, l, t_edge, t_l, plower_point, pupper_point);
                #ifdef DEBUG
                lp.plotPoint(edge->points[t_edge].get());
                lp.display();
                #endif
            }
            else{
                #ifdef DEBUG
                std::cout << "lines don't intersect because the intersection is out of the bounds of the polygone" << std::endl;
                lp.display();
                #endif
                continue;
            }
        }
        visited_points.push_back_unique(edge->points[t_edge]);
        visited_edges.push_back_unique(edge);
        
        if (visited_points.get_size() == 2)
                break;
    }
    //we intersected our polygone
    if(visited_edges.get_size() >0){
        auto p1_it = poly2cut->adj_points.find(visited_points[0]);
        auto p2_it = poly2cut->adj_points.find(visited_points[1]);

        #ifdef DEBUG
        if(!p1_it.isValid()|| !p2_it.isValid())
            throw std::runtime_error("visited_points not found in polygone");
        #endif

        polygones.emplace_back();
        RelativePtr<Polygone> pnewPoly = RelativePtr<Polygone>(polygones, polygones.get_size()-1);

        size_t d1 = (p1_it <= p2_it) ? p2_it - p1_it : poly2cut->adj_points.get_size() - (p1_it - p2_it);
        size_t d2 = poly2cut->adj_points.get_size() - d1;

        pnewPoly->adj_points.reserve(d1);
        for(auto it = p1_it; it != p2_it;it++)
            pnewPoly->adj_points.push_back(*it);
        pnewPoly->adj_points.push_back(*p2_it);

        DynamicArray<RelativePtr<Point>>& new_adj_points = *(new DynamicArray<RelativePtr<Point>>(d2));
        for(auto it = p2_it; it != p1_it;it++)
            new_adj_points.push_back(*it);
        new_adj_points.push_back(*p1_it);

        auto l1_it = poly2cut->edges.find(visited_edges[0]);
        auto l2_it = poly2cut->edges.find(visited_edges[1]);

        #ifdef DEBUG
        if(!l1_it.isValid()|| !l2_it.isValid())
            throw std::runtime_error("visited_edges not found in polygone");
        #endif

        size_t d3 = (l1_it <= l2_it) ? l2_it - l1_it : poly2cut->edges.get_size() - (l1_it - l2_it);
        size_t d4 = poly2cut->edges.get_size() - d3;

        pnewPoly->edges.reserve(d3);
        for(auto it = l2_it; it != l1_it;it++)
            pnewPoly->edges.push_back(*it);
        pnewPoly->edges.push_back(*l1_it);

        DynamicArray<RelativePtr<Line>>& new_edges = *(new DynamicArray<RelativePtr<Line>>(d4));
        for(auto it = l1_it; it != l2_it;it++)
            new_edges.push_back(*it);
        new_edges.push_back(*l2_it);

        pnewPoly->L = poly2cut->L;

        //replace the old polygone
        new(&poly2cut.get()) Polygone(poly2cut->L, std::move(new_edges), std::move(new_adj_points));
   }

   return std::pair<RelativePtr<Point>,RelativePtr<Point>>(visited_points[0],visited_points[1]);
}
