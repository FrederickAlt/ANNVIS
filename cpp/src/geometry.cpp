#include "geometry.h"
#include "basic_math.h"
#include <cmath>
#include <algorithm>
#ifdef DEBUG
#include "plotter.h"
LinePlotter lp(600, 800);
#endif

extern deque<Polygone> polygones;
extern deque<Line> lines;
extern deque<Point> points;

Vector Line::eval(float t)
{
    return v*t + b;
}

std::pair<float,float> intersect_lines(Line& l1, Line& l2)
{    
    Vector& v1 = l1.v;
    Vector& v2 = l2.v;
    Vector& b1 = l1.b;
    Vector& b2 = l2.b;

    Vector b = b2 - b1;

    float d = v1[0]*v2[1] - v1[1]*v2[0];

    if(d == 0)
        return std::pair<float,float>(std::numeric_limits<float>::infinity(),std::numeric_limits<float>::infinity());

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

bool approximatelyEqual(float a, float b, float epsilon = 0.0001f) {
    return std::abs(a - b) <= epsilon;
}

bool pointOnLine(const Point& point, const Line& line) {
    const Vector& v = line.v;
    const Vector& b = line.b;
    const Vector& p = point.v;

    if (v[0] == 0) {
        return approximatelyEqual(p[0], b[0]);
    } else if (v[1] == 0) {
        return approximatelyEqual(p[1], b[1]);
    } else {
        float t1 = (p[0] - b[0]) / v[0];
        float t2 = (p[1] - b[1]) / v[1];
        return approximatelyEqual(t1, t2);
    }
}

#ifdef DEBUG
void validityCheck(){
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
}
#endif

void make_intersection_point(Line* edge, Line* l,float t_edge, float t_l, Point* plower_point, Point* pupper_point){
    
    //generate new Point
    points.emplace_back();
    auto p = &points.back();
    p->v = l->eval(t_l);
    #ifdef DEBUG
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
            // #ifdef DEBUG
            
            // if(found_it == poly->adj_points.begin())
            //     it = poly->adj_points.end();
            // else{
            //     it = found_it;
            //     it--;
            // }
            // if (*it != plower_point)
            //     throw std::runtime_error("plower_point not found in polygone");            
            // #endif
        }
            
    }

    //add the point to the lines
    l->points[t_l] = p;
    edge->points[t_edge] = p;

    //add the polygones to the point
    p->member_polygones+=neighbor_polygones;
}

std::pair<std::pair<Point*,Point*>,std::pair<Polygone*,Polygone*>> cut_polygone(Polygone*poly2cut, Line*l)
{
    static deque<Point*> visited_points;
    static deque<Line*> visited_edges;

    #ifdef DEBUG
    static deque<Point*> neighbor_points;
    neighbor_points.clear();
    validityCheck();
    #endif

    visited_points.clear();    
    visited_edges.clear();
    
    for(auto edge : poly2cut->edges)
    {       
        auto [t_l,t_edge] = intersect_lines(*l, *edge);
        //no intersection
        if(std::isinf(t_l)){
            #ifdef DEBUG
            std::cout << "Lines are parallel" << std::endl;
            #endif
            //if the lines are the same we don't cut but we find the corner points such that the marching front
            //algorithm can continue
            if(pointOnLine(edge->b,*l)){
                #ifdef DEBUG
                std::cout << "Lines are the same" << std::endl;
                #endif
                visited_points.clear();
                for(auto edge_2: poly2cut->edges){
                    if(edge != edge_2){
                        auto [t_edge,t_edge_2] = intersect_lines(*edge, *edge_2);
                        if(std::isinf(t_edge))
                            continue;
                        if(edge->points.count(t_edge)){
                            if(edge->points[t_edge]->member_polygones.contains(poly2cut))
                                visited_points.push_back(edge->points[t_edge]);
                        }
                    }
                    if(visited_points.size() == 2)
                        break;
                }
                #ifdef DEBUG
                if(visited_points.size() != 2)
                    throw std::runtime_error("visited_points.size() != 2");
                #endif
                return std::pair<std::pair<Point*,Point*>, std::pair<Polygone*, Polygone*>>(
                    {visited_points[0],visited_points[1]},
                    {poly2cut,nullptr}
                );
            }
            continue;
        }

        #ifdef DEBUG
        if(std::isnan(t_l))
            throw std::runtime_error("t_l is nan. This should never happen...");
        if(l->eval(t_l) != edge->eval(t_edge))
            throw std::runtime_error("intersection point is not on both lines");
        if(!pointOnLine(l->eval(t_l), *l))
            throw std::runtime_error("evaluated point is not on line l");
        if(!pointOnLine(edge->eval(t_edge), *edge))
            throw std::runtime_error("evaluated point is not on line edge");
        #endif

        //does the point already exist?
        if(edge->points.count(t_edge)){
            //the point is not an adjacent point to the polygone or already visited_points
            if(!edge->points[t_edge]->member_polygones.contains(poly2cut) || visited_points.contains(edge->points[t_edge]))                            
                continue;
            
            //add the point to the line
            l->points[t_l] = edge->points[t_edge];
        }
        else{
            //check if the intersection is in the bounds of the polygone
            auto upper_it = edge->points.lower_bound(t_edge);
            
            //out of the confines of the polygone
            if (upper_it == edge->points.end() || (upper_it == edge->points.begin() && upper_it->first != t_edge))            
            {
                #ifdef DEBUG
                std::cout << "lines don't intersect because the intersection is out of the bounds of the polygone" << std::endl;
                #endif
                continue;
            }
            
            auto lower_it = upper_it;
            lower_it--;

            //get the beneighbooring points
            auto [upper, pupper_point] = *upper_it;
            auto [lower, plower_point] = *lower_it;
            std::cout << "upper: " << upper << " middle " << t_edge << " lower: " << lower << std::endl;

            //is the intersection within the confines of the polygone?
            if(pupper_point->member_polygones.contains(poly2cut) && plower_point->member_polygones.contains(poly2cut)){
                
                make_intersection_point(edge, l, t_edge, t_l, plower_point, pupper_point);
                #ifdef DEBUG
                neighbor_points.push_back(plower_point);
                neighbor_points.push_back(pupper_point);

                #ifdef DEBUG
                if(!l->points.contains(t_l))
                    throw std::runtime_error("point l->points[t_l]) was not inserted into line");

                if(!edge->points.contains(t_edge))
                    throw std::runtime_error("point edge->points[t_edge]) was not inserted into line");

                if(l->points[t_l] != edge->points[t_edge])
                    throw std::runtime_error("point l->points[t_l]) and edge->points[t_edge]) are not the same");
                
                if(!pointOnLine(*l->points[t_l], *l)){
                    std::cout << "(t_l,t_edge)=(" << t_l << "," << t_edge << ")" << std::endl;
                    std::cout << "point line: (" << l->points[t_l]->v[0] << "," << l->points[t_l]->v[1] << ")" << std::endl;
                    std::cout << "point edge: (" << edge->points[t_edge]->v[0] << "," << edge->points[t_edge]->v[1] << ")" << std::endl;
                    std::cout << "edge: v=(" << edge->v[0] << "," << edge->v[1] << ") b=(" << edge->b[0] << "," << edge->b[1] << ")" << std::endl;
                    std::cout << "line: v=(" << l->v[0] << "," << l->v[1] << ") b=(" << l->b[0] << "," << l->b[1] << ")" << std::endl;
                    throw std::runtime_error("point l->points[t_l]) is not on line l");
                }

                if(!pointOnLine(*edge->points[t_edge], *edge)){
                    std::cout << "(t_l,t_edge)=(" << t_l << "," << t_edge << ")" << std::endl;
                    std::cout << "point line: (" << l->points[t_l]->v[0] << "," << l->points[t_l]->v[1] << ")" << std::endl;
                    std::cout << "point edge: (" << edge->points[t_edge]->v[0] << "," << edge->points[t_edge]->v[1] << ")" << std::endl;
                    std::cout << "edge: v=(" << edge->v[0] << "," << edge->v[1] << ") b=(" << edge->b[0] << "," << edge->b[1] << ")" << std::endl;
                    std::cout << "line: v=(" << l->v[0] << "," << l->v[1] << ") b=(" << l->b[0] << "," << l->b[1] << ")" << std::endl;
                    throw std::runtime_error("point edge->points[t_edge]) is not on line edge");    
                }
                #endif

                if(!set_intersection(pupper_point->member_polygones, plower_point->member_polygones).contains(poly2cut))
                    throw std::runtime_error("poly2cut not in intersection of pupper_point and plower_point");

                if(!poly2cut->adj_points.contains(l->points[t_l]))
                    throw std::runtime_error("point l->points[t_l]) was not inserted into polygone");
                if(!poly2cut->adj_points.contains(edge->points[t_edge]))
                    throw std::runtime_error("point edge->points[t_edge]) was not inserted into polygone");
                #endif
            }
            else{
                #ifdef DEBUG
                std::cout << "lines don't intersect because the intersection is out of the bounds of the polygone" << std::endl;
                //lp.display();
                #endif
                continue;
            }
        }
                
        visited_points.push_back_unique(edge->points[t_edge]);
        visited_edges.push_back_unique(edge);        
        
        if (visited_points.size() == 2)
                break;
    }

    #ifdef DEBUG
    if(visited_points.size() != 2)
        throw std::runtime_error("visited_points.size() != 2");
    
    lp.plotLine(*l, "blue");
    std::cout<< "l: " << l << std::endl;
    for(auto edge : poly2cut->edges){
        std::cout<< "edge: " << edge << std::endl;
        if(edge == visited_edges[0] or edge == visited_edges[1])            
            lp.plotLine(*edge, "red");
        else
            lp.plotLine(*edge, "black");
    }
    for(auto point : poly2cut->adj_points)
    {
        if(point == visited_points[0] or point == visited_points[1])
            lp.plotPoint(*point, "red");
        else if(neighbor_points.contains(point))
            lp.plotPoint(*point, "green");
        else
            lp.plotPoint(*point, "black");        
    }
    lp.display();
    #endif

    //TODO: make sure that the visited points are not the same. Prior point existence is necessary

    //we intersected our polygone
    if(visited_edges.size() >1){
        #ifdef DEBUG
        validityCheck();
        #endif
        auto p1_it = poly2cut->adj_points.find(visited_points[0]);
        auto p2_it = poly2cut->adj_points.find(visited_points[1]);

        #ifdef DEBUG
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

        auto l1_it = poly2cut->edges.find(visited_edges[0]);
        auto l2_it = poly2cut->edges.find(visited_edges[1]);

        #ifdef DEBUG
        if(l1_it == poly2cut->edges.end()|| l2_it == poly2cut->edges.end())
            throw std::runtime_error("visited_edges not found in polygone");
        #endif

        auto it = l1_it;
        bool reverse = false;
        while(it != l2_it){
            it++;
            if(it == poly2cut->edges.end())
            {
                reverse = true;
                break;
            }
        }

        if (reverse)
            std::swap(l1_it, l2_it);

        iterate_circular(l1_it, l2_it, poly2cut->edges, [&](Line* l){
            pnewPoly->edges.push_back(l);
        });
        pnewPoly->edges.push_back(l);

        list<Line*>& new_edges = *(new list<Line*>());
        new_edges.push_back(l);
        iterate_circular(l2_it, l1_it, poly2cut->edges, [&](Line* l){
            new_edges.push_back(l);
        });

        pnewPoly->L = poly2cut->L;

    
        //replace the old polygone
        new (poly2cut) Polygone(poly2cut->L, std::move(new_edges), std::move(new_adj_points));

        #ifdef DEBUG        
        for(auto it = poly2cut->edges.begin(); it != poly2cut->edges.end(); it++){
            lp.plotLine(**it, "black");
        }        
        for(auto it = poly2cut->adj_points.begin(); it != poly2cut->adj_points.end(); it++){
            lp.plotPoint(**it, "black");
        }
        lp.display();

        for(auto it = pnewPoly->edges.begin(); it != pnewPoly->edges.end(); it++){
            lp.plotLine(**it, "black");
        }        
        for(auto it = pnewPoly->adj_points.begin(); it != pnewPoly->adj_points.end(); it++){
            lp.plotPoint(**it, "black");
        }
        lp.display();
        validityCheck();
        #endif     

        return std::pair<std::pair<Point*,Point*>, std::pair<Polygone*, Polygone*>>(
            {visited_points[0],visited_points[1]},
        {poly2cut, pnewPoly}
        );
    }

    return std::pair<std::pair<Point*,Point*>, std::pair<Polygone*, Polygone*>>(
        {nullptr,nullptr},
        {nullptr, nullptr}
    );

}
