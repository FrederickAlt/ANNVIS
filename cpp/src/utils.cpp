
#include <iomanip>
#include <unordered_set>
#include "utils.h"
#include <limits>
#include "geometry.h"
#include "basic_math.h"

extern deque<Line> lines;
extern deque<Point> points;
extern deque<Polygone> polygones;


void construct_initial_poly(double** buffers,int32_t** shapes,double x_min, double x_max, double y_min, double y_max){

    std::cout << "constructing initial points" << std::endl;
    //construct the corner points of the initial rectangle
    points.push_back({{x_min, y_max}});
    points.push_back({{x_max, y_max}});
    points.push_back({{x_max, y_min}});
    points.push_back({{x_min, y_min}});

    std::cout << "constructing initial lines" << std::endl;
    //construct the lines of the initial rectangle
    lines.push_back({
        {x_min, y_max}, {x_max, 0},{
            {0.0, &points[0]},
            {2.0, &points[1]}
        }
    });
    lines.push_back({
        {x_max, y_max}, {0, y_min},{
            {0.0, &points[1]},
            {2.0, &points[2]}
        }
    });
    lines.push_back({
        {x_max, y_min}, {x_min, 0},{
            {0.0, &points[2]},
            {2.0, &points[3]}
        }
    });
    lines.push_back({
        {x_min, y_min}, {0, y_max},{
            {0.0, &points[3]},
            {2.0, &points[0]}
        }
    });

    //construct the initial polygone
    Matrix W(shapes[0][0],shapes[0][1],buffers[0]);
    Vector b(shapes[1][0],buffers[1]);
    list<Line*> lines_pointers({&lines[0], &lines[1], &lines[2], &lines[3]});
    list<Point*> point_pointers({&points[0], &points[1], &points[2], &points[3]});
    Polygone p = Polygone(affine_linear(W,b),std::move(lines_pointers),std::move(point_pointers));

    for(auto& point : points)
        point.member_polygones.push_back(&polygones[0]);
        
    polygones.push_back(std::move(p));
}

bool evaluates_to_zero(Polygone* poly, int row){
    double min = std::numeric_limits<double>::max();
    double max = -std::numeric_limits<double>::max();
    for (auto& p : poly->adj_points)
    {
        double val = poly->L.eval(p->v)[row];
        if (val < min)
        {
            min = val;
        }
        if (val > max)
        {
            max = val;
        }
    }
    if (signum(max) != signum(min) or signum(max) == 0 or signum(min) == 0)
        return true;
    #ifdef DEBUG
    if(max > 1e10 or min < -1e10)
        throw std::runtime_error("evaluates_to_zero: max or min is too big");
    #endif
    return false;
}


Polygone* find_starting_polygone(int row, Polygone* start)
{
    static std::unordered_set<Polygone*> visited;
    visited.clear();
    auto cur_poly = start;
        
    while(1){
WHILE_START:
        Point* pmin_point = nullptr;
        Point* pmax_point = nullptr;
        double min = std::numeric_limits<double>::max();
        double max = -std::numeric_limits<double>::max();
        
        for (auto& p : cur_poly->adj_points)
        {
            double val = cur_poly->L.eval(p->v)[row];
            if (val < min)
            {                
                min = val;
                pmin_point = p;
            }
            if (val > max)
            {             
                max = val;
                pmax_point = p;
            }
        }
        if (signum(max) != signum(min) or signum(max) == 0 or signum(min) == 0)
        {
            #ifdef DEBUG
            std::cout << "found starting poly with: (min,max)=(" << min << "," << max << ")"<< std::endl;
            if(!evaluates_to_zero(cur_poly,row))
                throw std::runtime_error("starting poly does not evaluate to zero");
            #endif
            return cur_poly;
        }
        
        auto chosen_point = (min > 0) ? pmin_point : pmax_point;
        #ifdef DEBUG
        if(chosen_point == nullptr)
            throw std::runtime_error("chosen_point is invalid");
        #endif

        for (auto& it : chosen_point->member_polygones) {
            if (!visited.count(it)) {  // Check if the polygon is not visited
                visited.insert(cur_poly);  // Mark the polygon as visited
                cur_poly = it;  // Move to the next polygon
                goto WHILE_START;
            }
        }
        #ifdef DEBUG
        std::cout << "evaluates_to_zero: (" << min << "," << max << ")"<< std::endl;
        #endif
        return nullptr;
    }
}

void display_progress(int current, int total) {
    const int bar_width = 50;  // Width of the progress bar in characters
    double progress = static_cast<double>(current) / total;

    int pos = static_cast<int>(bar_width * progress);
    for (int i = 0; i < bar_width; ++i) {
        if (i < pos) std::cout << "\u2588";  // Full Block character
        else std::cout << " ";
    }
    std::cout << std::fixed << std::setprecision(2) << progress * 100.0 << "%\r";
    std::cout.flush();
}
