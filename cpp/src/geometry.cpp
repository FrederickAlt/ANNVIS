#include "geometry.h"
#include "basic_math.h"
#include <cmath>
 
extern DynamicArray<Polygone> polygones;
extern DynamicArray<Line> lines;
extern DynamicArray<Point> points;

Vector Line::eval(float t)
{
    return v*t + b;
}

std::pair<float,float> intersect_lines(RelativePtr<Line> l1, RelativePtr<Line> l2)
{
    if (&l1 == &l2)
        return std::pair<float,float>(std::nan("1"),std::nan("1"));

    float v11 = l1->v[0];
    float v12 = l1->v[1];
    float v21 = l2->v[0];
    float v22 = l2->v[1];
    float b1 = l2->b[0] - l1->b[0];
    float b2 = l2->b[1] - l1->b[1];

    float d = v11*v22 - v12*v21;
    float t1 = (v22*b1 - v12*b2)/d;
    float t2 = (v11*b2 - v21*b1)/d;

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
        auto [t_l,t_edge] = intersect_lines(l, edge);
        //no intersection
        if(std::isinf(t_l) || std::isnan(t_l))            
            continue;

        //does the point already exist?
        if(edge->points.count(t_edge)){
            //the point is not a adjacent point to the polygone or already visited_points
            if(!edge->points[t_edge]->member_polygones.count(poly2cut) || visited_points.contains(edge->points[t_edge]))
                continue;
            //add the point to the line
            l->points[t_l] = edge->points[t_edge];
        }
        else{
            //check if the intersection is in the bounds of the polygone
            auto upper_it = edge->points.upper_bound(t_edge);
            auto lower_it = edge->points.lower_bound(t_edge);

            //out of the confines of the polygone
            if (upper_it == edge->points.end() || lower_it == edge->points.end())
                continue;

            //get the beneighbooring points
            auto [upper, pupper_point] = *upper_it;
            auto [lower, plower_point] = *lower_it;

            //is the intersection within the confines of the polygone?
            if(pupper_point->member_polygones.count(poly2cut) && plower_point->member_polygones.count(poly2cut))            
                make_intersection_point(edge, l, t_edge, t_l, plower_point, pupper_point);            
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
        polygones.emplace_back();
        RelativePtr<Polygone> pnewPoly = RelativePtr<Polygone>(polygones, polygones.get_size()-1);

        size_t d1 = (p1_it <= p2_it) ? p2_it - p1_it : poly2cut->adj_points.get_size() - (p1_it - p2_it);
        size_t d2 = poly2cut->adj_points.get_size() - d1;

        pnewPoly->adj_points.reserve(d1);                
        circularIterate(poly2cut->adj_points,p1_it,p2_it,[pnewPoly](RelativePtr<Point> val){
            pnewPoly->adj_points.push_back(val);
        });

        DynamicArray<RelativePtr<Point>>& new_adj_points = *(new DynamicArray<RelativePtr<Point>>(d2));
        circularIterate(poly2cut->adj_points,p2_it,p1_it,[&new_adj_points](RelativePtr<Point> val){
            new_adj_points.push_back(val);
        });

        auto l1_it = poly2cut->edges.find(visited_edges[0]);
        auto l2_it = poly2cut->edges.find(visited_edges[1]);

        size_t d3 = (l1_it <= l2_it) ? l2_it - l1_it : poly2cut->edges.get_size() - (l1_it - l2_it);
        size_t d4 = poly2cut->edges.get_size() - d3;

        pnewPoly->edges.reserve(d3);
        circularIterate(poly2cut->edges,l1_it,l2_it,[pnewPoly](RelativePtr<Line> val){
            pnewPoly->edges.push_back(val);
        });

        DynamicArray<RelativePtr<Line>>& new_edges = *(new DynamicArray<RelativePtr<Line>>(d4));
        circularIterate(poly2cut->edges,l2_it,l1_it,[&new_edges](RelativePtr<Line> val){
            new_edges.push_back(val);
        });

        pnewPoly->L = poly2cut->L;

        //replace the old polygone
        new(&poly2cut.get()) Polygone(poly2cut->L, std::move(new_edges), std::move(new_adj_points));
   }

   return std::pair<RelativePtr<Point>,RelativePtr<Point>>(visited_points[0],visited_points[1]);
}
