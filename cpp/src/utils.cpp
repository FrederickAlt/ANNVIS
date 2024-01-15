
#include <iomanip>
#include <unordered_set>
#include "utils.h"
#include <limits>
#include "geometry.h"
#include "basic_math.h"
#include <cmath>

extern deque<Line> lines;
extern deque<Point> points;
extern deque<Polygone> polygones;


void construct_initial_poly(double** buffers,int32_t** shapes,double x_min, double x_max, double y_min, double y_max){

    //construct the corner points of the initial rectangle
    points.push_back({{x_min, y_max}});
    points.push_back({{x_max, y_max}});
    points.push_back({{x_max, y_min}});
    points.push_back({{x_min, y_min}});

    //construct the initial polygone
    Matrix W(shapes[0][0],shapes[0][1],buffers[0]);
    Vector b(shapes[1][0],buffers[1]);
    list<std::pair<Point*,int>> point_pointers({{&points[0],0} , {&points[1],0} , {&points[2],0} , {&points[3],0}});
    Polygone p = Polygone(affine_linear(W,b),std::move(point_pointers));
        
    polygones.push_back(std::move(p));
}

bool evaluates_to_zero(Polygone* poly, int row){
    double min = std::numeric_limits<double>::max();
    double max = -std::numeric_limits<double>::max();
    for (auto& p : poly->adj_points)
    {
        double val = p.first->val[row];
        if (val < min)
        {
            min = val;
        }
        if (val > max)
        {
            max = val;
        }
    }
    // returns false if all corners are 0, then there is nothing to do
    if (signum(max) != signum(min) or (isZero(max) xor iszero(min)))
        return true;
    #if DEBUG==2
    if(max > 1e10 or min < -1e10)
        throw std::runtime_error("evaluates_to_zero: max or min is too big");
    #endif
    return false;
}

void print_header() {
    #ifndef DEBUG
    #ifdef PROGRESSBAR
    const int progress_bar_width = 50;
    const int layer_width = 8;
    const int polygones_width = 13;
    const int points_width = 10;

    // Top border
    std::wcout << L"┏" + std::wstring(layer_width, L'━') + L"┯"
               + std::wstring(progress_bar_width, L'━') + L"┯"
               + std::wstring(polygones_width, L'━') + L"┯"
               + std::wstring(points_width, L'━') + L"┓\n";

    // Header titles
    std::wcout << L"┃ " << std::left << std::setw(layer_width - 1) << L"layer" 
               << L"│ " << std::setw(progress_bar_width - 1) << L"progress"
               << L"│ " << std::setw(polygones_width - 1) << L"#polygones" 
               << L"│ " << std::setw(points_width - 1) << L"#points" 
               << L"┃\n";

    // Middle border
    std::wcout << L"┠" + std::wstring(layer_width, L'─') + L"┼"
               + std::wstring(progress_bar_width, L'─') + L"┼"
               + std::wstring(polygones_width, L'─') + L"┼"
               + std::wstring(points_width, L'─') + L"┨\n";
    #endif
    #endif
}

void display_progress(int current, int total, int layer) {
    #ifdef PROGRESSBAR
    const int layer_width = 9;      
    const int progress_bar_width = 50;
    const int polygones_width = 14;
    const int points_width = 11;
    double progress = static_cast<double>(current) / total;

    size_t num_polygons = polygones.size();
    size_t num_points = points.size();

    std::wostringstream stream;
    stream << L"┃ " << std::left << std::setw(layer_width - 2) << layer 
           << L"│";

    double pos = progress_bar_width * progress;
    for (int i = 0; i < progress_bar_width; ++i) {
        if (i < static_cast<int>(pos)) {
            stream << L'█'; 
        } else if (i < pos) {
            if (i < pos - 0.75) {
                stream << L'▓'; 
            } else if (i < pos - 0.50) {
                stream << L'▒'; 
            } else {
                stream << L'░'; 
            }
        } else {
            stream << L' ';
        }
    }

    stream << L"│ " << std::left << std::setw(polygones_width - 2) << num_polygons
           << L"│ " << std::setw(points_width - 2) << num_points << L"┃\r";

    std::wcout << stream.str();
    std::wcout.flush();
    #endif
}
