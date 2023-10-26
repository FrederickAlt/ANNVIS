#include "geometry.h"
#include "basic_math.h"
#include <cmath>


Vector Line::eval(float t)
{
    return v*t + b;
}

std::pair<float,float> intersect_lines(const Line l1, const Line l2)
{
    float v11 = l1.v[0];
    float v12 = l1.v[1];
    float v21 = l2.v[0];
    float v22 = l2.v[1];
    float b1 = l2.b[0] - l1.b[0];
    float b2 = l2.b[1] - l1.b[1];

    float d = v11*v22 - v12*v21;
    float t1 = (v22*b1 - v12*b2)/d;
    float t2 = (v11*b2 - v21*b1)/d;

    return std::pair<float,float>(t1,t2);
}

Point* add_intersection_point(Line*& edge, Line*& l, float t_edge, float t_l){
    auto find_it = edge->points.find(t_l);
    if(find_it != edge->points.end())
    {
        //it does not matter if the point exists at this point as we would just reassing a pointer to the same address
        l->points[t_l] = find_it->second;
        return find_it->second;
    }
    else
    {
        //generate new Point
        points.emplace_back();
        points.end()->v = l->eval(t_l);
        l->points[t_l] = &points.back();
        edge->points[t_edge] = &points.back();
        return &points.back();
    }
}

void cut_polygone(Polygone *&p, Line *&l)
{
    Point* intersect_p[2] = {nullptr,nullptr};
    //the intersection points on the new line init to NaN
    int point_counter = 0;

    for(auto edge : p->edges)
    {
        auto [t_l,t_edge] = intersect_lines(l, edge);
        //no intersection
        if(std::isinf(t_l))            
            continue;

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
        if(pupper_point->member_polygones.contains(p) && plower_point->member_polygones.contains(p) || lower == t_edge)
        {
            point_counter++;

            intersect_p[point_counter] = add_intersection_point(edge, l, t_edge, t_l);

            #ifndef DEBUG
                if (point_counter == 2)
                    break;
            #endif
        }        
    }

    //make the new polygones

    //add the new polygones to the points and delete the old one
}
