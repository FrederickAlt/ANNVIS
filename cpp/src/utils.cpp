
#include <iomanip>
#include <unordered_set>
#include "utils.h"
#include "geometry.h"
#include "basic_math.h"

extern DynamicStack<Line> lines;
extern DynamicStack<Point> points;
extern DynamicStack<Polygone> polygones;


void construct_initial_poly(float** buffers,int32_t** shapes,float x_min, float x_max, float y_min, float y_max){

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
            {0.0, RelativePtr(points,0)},
            {2.0, RelativePtr(points,1)}
        }
    });
    lines.push_back({
        {x_max, y_max}, {0, y_min},{
            {0.0, RelativePtr(points,1)},
            {2.0, RelativePtr(points,2)}
        }
    });
    lines.push_back({
        {x_max, y_min}, {x_min, 0},{
            {0.0, RelativePtr(points,2)},
            {2.0, RelativePtr(points,3)}
        }
    });
    lines.push_back({
        {x_min, y_min}, {0, y_max},{
            {0.0, RelativePtr(points,3)},
            {2.0, RelativePtr(points,0)}
        }
    });

    //construct the initial polygone
    Matrix W(shapes[0][0],shapes[0][1],buffers[0]);
    Vector b(shapes[1][0],buffers[1]);
    DynamicArray<RelativePtr<Line>> lines_pointers({RelativePtr(lines,0), RelativePtr(lines,1),RelativePtr(lines,2),RelativePtr(lines,3)});
    DynamicArray<RelativePtr<Point>> point_pointers({RelativePtr(points,0), RelativePtr(points,1),RelativePtr(points,2),RelativePtr(points,3)});
    Polygone p = Polygone(affine_linear(W,b),std::move(lines_pointers),std::move(point_pointers));

    for(auto& point : points)
        point.member_polygones.push_back(RelativePtr(polygones,0));

    for(int i=0; i < 4; i++)
        p.adj_points.push_back(RelativePtr(points,i));

    polygones.push_back(std::move(p));
}


RelativePtr<Polygone> find_starting_polygone(int i, RelativePtr<Polygone> start)
{
    static std::unordered_set<RelativePtr<Polygone>> visited;
    visited.clear();
    auto cur_poly = start;

    float min = std::numeric_limits<float>::max();
    float max = -std::numeric_limits<float>::max();
    auto pmin_point = RelativePtr<Point>();
    auto pmax_point = RelativePtr<Point>();
    
    while(1){
        
        for (auto& p : cur_poly->adj_points)
        {
            float val = cur_poly->L.eval(p->v)[i];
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
            return cur_poly;
        
        auto chosen_point = (min > 0) ? pmin_point : pmax_point;
        #ifdef DEBUG
        if(!chosen_point.isValid())
            throw std::runtime_error("chosen_point is invalid");
        #endif


        for (auto& it : chosen_point->member_polygones) {
            if (!visited.count(it)) {  // Check if the polygon is not visited
                visited.insert(cur_poly);  // Mark the polygon as visited
                cur_poly = it;  // Move to the next polygon
                break;
            }
        }
        return RelativePtr<Polygone>();
    }
}

void display_progress(int current, int total) {
    const int bar_width = 50;  // Width of the progress bar in characters
    float progress = static_cast<float>(current) / total;

    int pos = static_cast<int>(bar_width * progress);
    for (int i = 0; i < bar_width; ++i) {
        if (i < pos) std::cout << "\u2588";  // Full Block character
        else std::cout << " ";
    }
    std::cout << std::fixed << std::setprecision(2) << progress * 100.0 << "%\r";
    std::cout.flush();
}
