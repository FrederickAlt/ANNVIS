#include "utils.h"
#include "geometry.h"
#include "basic_math.h"
#include <limits>
#include <iomanip>
#include <unordered_set>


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



template<typename Func>
bool evaluates_to_zero(Func f, Polygone* ppoly){
    float min = std::numeric_limits<float>::min();
    float max = std::numeric_limits<float>::max();
    for (auto& p : ppoly->adj_points)
        {
            float val = f(p->v);
            if (val < min)
            {
                min = val;
            }
            if (val > max)
            {
                max = val;
            }
        }
        if (signum(max) == signum(min) or signum(max) == 0 or signum(min) == 0)
            return true;
    return false;
}

Polygone* find_starting_polygone(int i,Polygone* start)
{
    static std::unordered_set<Polygone*> visited;
    visited.clear();
    Polygone* cur_poly = start;
    Point* last_point = nullptr;

    float min = std::numeric_limits<float>::min();
    float max = std::numeric_limits<float>::max();
    Point* pmin_point = nullptr;
    Point* pmax_point = nullptr;
    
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
        if (signum(max) == signum(min) or signum(max) == 0 or signum(min) == 0)
            return cur_poly;
        
        Point* chosen_point = (min > 0) ? pmin_point : pmax_point;

        bool found = false;
        for (auto& it : chosen_point->member_polygones) {
            if (!visited.count(it)) {  // Check if the polygon is not visited
                found = true;
                visited.insert(cur_poly);   // Mark the polygon as visited
                cur_poly = it;
                break;
            }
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


template <typename T>
std::unordered_set<T> set_intersection(const std::unordered_set<T>& set1, const std::unordered_set<T>& set2) {
    std::unordered_set<T> result;

    // Iterate over the smaller set for efficiency
    if (set1.size() <= set2.size()) {
        for (const T& element : set1) {
            if (set2.find(element) != set2.end()) {
                result.insert(element);
            }
        }
    } else {
        for (const T& element : set2) {
            if (set1.find(element) != set1.end()) {
                result.insert(element);
            }
        }
    }

    return result;
}

template <typename T>
std::unordered_set<T>& operator+=(std::unordered_set<T>& set1, const std::unordered_set<T>& set2) {
    set1.insert(set2.begin(), set2.end());  // Insert elements from set2 into set1
    return set1;
}

template <typename Container, typename Iter, typename Func>
void circularIterate(const Container& container, Iter it1, Iter it2, Func func) {
    auto it = it1;
    do {
        func(*it);
        if (++it == container.end()) {
            it = container.begin();
        }
    } while (it != std::next(it2));
}
