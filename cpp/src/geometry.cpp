#include "geometry.h"
#include "basic_math.h"
#include <cmath>
#include <algorithm>
#ifdef DEBUG
#include <sstream>
#include "plotter.h"
LinePlotter lp(600, 800);
#endif

extern deque<Polygone> polygones;
extern deque<Line> lines;
extern deque<Point> points;

Vector Line::eval(double t)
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
    if (std::abs(v2[0]) > std::numeric_limits<double>::epsilon()) {
        // Use the x component if it's not too close to zero
        t2 = ((b1[0] + v1[0] * t1) - b2[0]) / v2[0];
    } else {
        // Use the y component
        t2 = ((b1[1] + v1[1] * t1) - b2[1]) / v2[1];
    }

    #ifdef DEBUG
    if(std::isnan(t1) || std::isnan(t2))
            throw std::runtime_error("t_i is nan. This should never happen...");
    #endif

    return std::pair<double,double>(t1,t2);
}

bool approximatelyEqual(double a, double b, double epsilon = PRECISION) {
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
        double t1 = (p[0] - b[0]) / v[0];
        double t2 = (p[1] - b[1]) / v[1];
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

void make_intersection_point(Line* edge, Line* l,double t_edge, double t_l, Point* plower_point, Point* pupper_point){
    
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

struct status{
    uint8_t same : 1;
};

std::pair<Point*, Point*> find_intersection_with_poly(Line* l, Polygone* poly, status& s){

    static deque<Point*> visited_points;
    visited_points.clear();
    
    for(auto edge : poly->edges)
    {
        auto [t_l,t_edge] = intersect_lines(*l, *edge);
        //no intersection
        if(std::isinf(t_l)){
            if(pointOnLine(edge->b, *l))
                //this is used later to determine weather we create new poly's or find the
                //neighbors of the line that already existed as an edge
                s.same = true;
            
            continue;
        }
        //does the interssection point already exist?
        else if(edge->points.fuzzy_get(t_edge)){

            //the point is not an adjacent point to the polygone or already visited
            if(!edge->points.fuzzy_get(t_edge)->member_polygones.contains(poly) || visited_points.contains(edge->points.fuzzy_get(t_edge))){
                #ifdef DEBUG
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
        }

    }
}

std::pair<std::pair<Point*,Point*>,std::pair<Polygone*,Polygone*>> cut_polygone(Polygone*poly2cut, Line*l)
{    
    static deque<Point*> visited_points;
    static deque<Line*> visited_edges;
    bool newPoints = false;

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
                        if(edge->points.fuzzy_get(t_edge)){
                            if(edge->points.fuzzy_get(t_edge)->member_polygones.contains(poly2cut))
                                visited_points.push_back(edge->points.fuzzy_get(t_edge));
                        }
                    }
                    if(visited_points.size() == 2)
                        break;
                }
                auto neighborPolys = set_intersection(visited_points[0]->member_polygones, visited_points[1]->member_polygones);
                #ifdef DEBUG
                if(visited_points.size() != 2)
                    throw std::runtime_error("visited_points.size() != 2 but hast size " + std::to_string(visited_points.size()));
                if(neighborPolys.size() !=2)
                    throw std::runtime_error("neighborPolys.size() != 2 but hast size " + std::to_string(neighborPolys.size()));
                #endif
                
                return std::pair<std::pair<Point*,Point*>, std::pair<Polygone*, Polygone*>>(
                    {visited_points[0],visited_points[1]},
                    {neighborPolys[0],neighborPolys[1]}
                );
            }
            continue;
        }

        #ifdef DEBUG        
        if(l->eval(t_l) != edge->eval(t_edge)){
            std::ostringstream oss;
            oss << "l->eval(t_l) != edge->eval(t_edge): (" << l->eval(t_l)[0] << "," << l->eval(t_l)[1] << ") != (" << edge->eval(t_edge)[0] << "," << edge->eval(t_edge)[1] << ")";
            throw std::runtime_error(oss.str());
        }
        if(!pointOnLine(l->eval(t_l), *l))
            throw std::runtime_error("evaluated point is not on line l");
        if(!pointOnLine(edge->eval(t_edge), *edge))
            throw std::runtime_error("evaluated point is not on line edge");
        #endif

        //does the point already exist?
        if(edge->points.fuzzy_get(t_edge)){

            #ifdef DEBUG
            std::cout << "point already exists" << std::endl;
            #endif
            //the point is not an adjacent point to the polygone or already visited_points
            if(!edge->points.fuzzy_get(t_edge)->member_polygones.contains(poly2cut) || visited_points.contains(edge->points.fuzzy_get(t_edge))){
                #ifdef DEBUG
                std::cout << "point is not an adjacent point to the polygone or already visited" << std::endl;
                #endif
                continue;
            }
            
            //add the point to the line
            l->points[t_l] = edge->points.fuzzy_get(t_edge);
        }
        else{
            #ifdef DEBUG
            std::cout << "point doesn't exist" << std::endl;
            #endif
            //check if the intersection is in the bounds of the polygone
            auto upper_it = edge->points.lower_bound(t_edge-PRECISION);
            
            //out of the confines of the polygone
            if (upper_it == edge->points.end() || upper_it == edge->points.begin())            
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
                newPoints = true;
                make_intersection_point(edge, l, t_edge, t_l, plower_point, pupper_point);
                #ifdef DEBUG
                neighbor_points.push_back(plower_point);
                neighbor_points.push_back(pupper_point);

                #ifdef DEBUG
                if(!l->points.fuzzy_get(t_l))
                    throw std::runtime_error("point l->points.fuzzy_get(t_l)) was not inserted into line");

                if(!edge->points.fuzzy_get(t_edge))
                    throw std::runtime_error("point edge->points.fuzzy_get(t_edge)) was not inserted into line");

                if(l->points.fuzzy_get(t_l) != edge->points.fuzzy_get(t_edge))
                    throw std::runtime_error("point l->points.fuzzy_get(t_l)) and edge->points.fuzzy_get(t_edge)) are not the same");
                
                if(!pointOnLine(*l->points.fuzzy_get(t_l), *l)){
                    std::cout << "(t_l,t_edge)=(" << t_l << "," << t_edge << ")" << std::endl;
                    std::cout << "point line: (" << l->points.fuzzy_get(t_l)->v[0] << "," << l->points.fuzzy_get(t_l)->v[1] << ")" << std::endl;
                    std::cout << "point edge: (" << edge->points.fuzzy_get(t_edge)->v[0] << "," << edge->points.fuzzy_get(t_edge)->v[1] << ")" << std::endl;
                    std::cout << "edge: v=(" << edge->v[0] << "," << edge->v[1] << ") b=(" << edge->b[0] << "," << edge->b[1] << ")" << std::endl;
                    std::cout << "line: v=(" << l->v[0] << "," << l->v[1] << ") b=(" << l->b[0] << "," << l->b[1] << ")" << std::endl;
                    throw std::runtime_error("point l->points.fuzzy_get(t_l)) is not on line l");
                }

                if(!pointOnLine(*edge->points.fuzzy_get(t_edge), *edge)){
                    std::cout << "(t_l,t_edge)=(" << t_l << "," << t_edge << ")" << std::endl;
                    std::cout << "point line: (" << l->points.fuzzy_get(t_l)->v[0] << "," << l->points.fuzzy_get(t_l)->v[1] << ")" << std::endl;
                    std::cout << "point edge: (" << edge->points.fuzzy_get(t_edge)->v[0] << "," << edge->points.fuzzy_get(t_edge)->v[1] << ")" << std::endl;
                    std::cout << "edge: v=(" << edge->v[0] << "," << edge->v[1] << ") b=(" << edge->b[0] << "," << edge->b[1] << ")" << std::endl;
                    std::cout << "line: v=(" << l->v[0] << "," << l->v[1] << ") b=(" << l->b[0] << "," << l->b[1] << ")" << std::endl;
                    throw std::runtime_error("point edge->points.fuzzy_get(t_edge)) is not on line edge");    
                }
                #endif

                if(!set_intersection(pupper_point->member_polygones, plower_point->member_polygones).contains(poly2cut))
                    throw std::runtime_error("poly2cut not in intersection of pupper_point and plower_point");

                if(!poly2cut->adj_points.contains(l->points.fuzzy_get(t_l)))
                    throw std::runtime_error("point l->points.fuzzy_get(t_l)) was not inserted into polygone");
                if(!poly2cut->adj_points.contains(edge->points.fuzzy_get(t_edge)))
                    throw std::runtime_error("point edge->points.fuzzy_get(t_edge)) was not inserted into polygone");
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
                
        visited_points.push_back_unique(edge->points.fuzzy_get(t_edge));
        visited_edges.push_back_unique(edge);        
        
        if (visited_points.size() == 2){
            if(newPoints)
                break;
            else{
                #ifdef DEBUG
                std::cout << "visited_points.size() == 2 but no new points were created" << std::endl;
                #endif
                return std::pair<std::pair<Point*,Point*>, std::pair<Polygone*, Polygone*>>(
                    {visited_points[0],visited_points[1]},
                    {poly2cut, nullptr}
                );
            }
        }
    }

    #ifdef DEBUG
    lp.plotLine(*l, "blue");
    for(auto edge : poly2cut->edges){
        if(visited_edges.size() > 0 && (edge == visited_edges[0] or edge == visited_edges[1]))            
            lp.plotLine(*edge, "red");
        else
            lp.plotLine(*edge, "black");
    }
    for(auto point : poly2cut->adj_points)
    {
        if(visited_points.size()>0 && ( point == visited_points[0] or point == visited_points[1]))
            lp.plotPoint(*point, "red");
        else if(neighbor_points.contains(point))
            lp.plotPoint(*point, "green");
        else
            lp.plotPoint(*point, "black");        
    }
    lp.display();

    if(visited_points.size() != 2)
        throw std::runtime_error("visited_points.size() != 2 but has size " + std::to_string(visited_points.size()));
    #endif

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

        iterate_circular(l1_it, l2_it, poly2cut->edges, [&](Line* pline){
            pnewPoly->edges.push_back(pline);
        });
        pnewPoly->edges.push_back(l);

        list<Line*>& new_edges = *(new list<Line*>());
        new_edges.push_back(l);
        iterate_circular(l2_it, l1_it, poly2cut->edges, [&](Line* pline){
            new_edges.push_back(pline);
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

    #ifdef DEBUG
    if(visited_points.size() != 1)
        throw std::runtime_error("visited_points != 1 but no polygone creation.");
    if(visited_points.size() == 1)
        std::cout << "visited_points == 1" << std::endl;    
    #endif
    return std::pair<std::pair<Point*,Point*>, std::pair<Polygone*, Polygone*>>(
        {visited_points[0],nullptr},
        {poly2cut, nullptr}
    );
}
