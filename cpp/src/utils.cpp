#include "utils.h"
#include "geometry.h"
#include "basic_math.h"
#include <limits>
#include <iomanip>


extern DynamicArray<Line> lines;
extern DynamicArray<Point> points;
extern DynamicArray<Polygone> polygones;
;

void construct_initial_poly(float** buffers,int32_t** shapes,float x_min, float x_max, float y_min, float y_max){

    //construct the corner points of the initial rectangle
    points.push_back({{x_min, y_max}});
    points.push_back({{x_max, y_max}});
    points.push_back({{x_max, y_min}});
    points.push_back({{x_min, y_min}});

    //construct the lines of the initial rectangle
    lines.push_back({
        {x_min, y_max}, {x_max, 0},{
            {0.0, &points[0]},
            {1.0, &points[1]}
        }
    });
    lines.push_back({
        {x_max, y_max}, {0, y_min},{
            {0.0, &points[1]},
            {1.0, &points[2]}
        }
    });
    lines.push_back({
        {x_max, y_min}, {x_min, 0},{
            {0.0, &points[2]},
            {1.0, &points[3]}
        }
    });
    lines.push_back({
        {x_min, y_min}, {0, y_max},{
            {0.0, &points[3]},
            {1.0, &points[0]}
        }
    });

    //construct the initial polygone
    polygones.push_back({{
            Matrix(shapes[0][0],shapes[0][1],buffers[0]),
            Vector(shapes[1][0],buffers[1])
        },
        {&lines[0], &lines[1], &lines[2], &lines[3]},
        {&points[0], &points[1], &points[2], &points[3]}        
        });
}

Polygone* find_starting_polygone(int i)
{
    Polygone* cur_poly = &polygones[0];
    Point* last_point = nullptr;

    float min = std::numeric_limits<float>::min(), 
          max = std::numeric_limits<float>::max();
    Point* pmin_point, *pmax_point;
    int member_counter = 0;
    
    while(1){

        for (auto& p : cur_poly->corners)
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
        if (signum(max) == signum(min) or signum(max) == 0 or signum(min) == 0)
            return cur_poly;
        
        if(min > 0){            
            //if we ended at the same point as before we take the next poly
            if (pmin_point == last_point)
                member_counter++;
            else
                member_counter = 0;

            if (member_counter >= pmax_point->member_polygones.get_size())
                return nullptr;
            cur_poly = pmin_point->member_polygones[member_counter];
            //note we don't need to reset min and max
        }        
        else{ //max < 0
            //if we ended at the same point as before we take the next poly
            if (pmax_point == last_point)
                member_counter++;
            else
                member_counter = 0;

            if (member_counter >= pmax_point->member_polygones.get_size())
                return nullptr;
            cur_poly = pmax_point->member_polygones[member_counter++];
            //note we don't need to reset min and max
        }
    }
}

void display_progress(int current, int total) {
    const int bar_width = 50;  // Width of the progress bar in characters
    float progress = static_cast<float>(current) / total;

    int pos = static_cast<int>(bar_width * progress);
    for (int i = 0; i < bar_width; ++i) {
        if (i < pos) std::cout << u8"\u2588";  // Full Block character
        else std::cout << " ";
    }
    std::cout << std::fixed << std::setprecision(2) << progress * 100.0 << "%\r";
    std::cout.flush();
}