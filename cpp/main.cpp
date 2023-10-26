// my_c_library.cpp
#define DEBUG 1

#include <iostream>
#include "include/basic_math.h"
#include "include/geometry.h"
#include "include/utils.h"

DynamicArray<Line> lines;
DynamicArray<Point> points;
DynamicArray<Polygone> polygones;
float x_min, x_max, y_min, y_max;

extern "C" void generate_net(int32_t num_arrays, int32_t** shapes, float** buffers) {

    generate_net(num_arrays, shapes, buffers, -10, 10, -10, 10);
}

extern "C" void generate_net(int32_t num_arrays, int32_t** shapes, float** buffers, float x_min, float x_max, float y_min, float y_max) {
    
    if (num_arrays < 4) {
        std::cout << "num_arrays must be at least 4 to represent a valid neural Network" << std::endl;
        return;
    }
    ::x_min = x_min;
    ::x_max = x_max;
    ::y_min = y_min;
    ::y_max = y_max;
    
    construct_initial_poly(buffers,shapes,x_min,x_max,y_min,y_max);

    for(int h =0; h < num_arrays-1; h++) {
        for(int row=0; row < shapes[h][0]; row++) {
            display_progress(row, shapes[h][0]);
            static Polygone* curPoly = find_starting_polygone(h);
            static Line* curLine = nullptr;
            static Point* lastPoint = nullptr;
            static affine_linear* lastAffine = nullptr;
            if (curPoly == nullptr)
                continue;

            //only if we actually have a new affine linear function we have to generate a new line
            if(lastAffine != &curPoly->L) {
                lastAffine = &curPoly->L;
                curLine = &curPoly->L.find_level_set(row);
            }
            
            for(Line* edge : curPoly->edges) {
                if(edge == curLine)
                    continue;
                intersect_lines(*curLine, *edge);
            }
        }

        std::cout << "finished layer " << h << std::endl;
        std::cout << "number of polygones: " << polygones.get_size() << std::endl;
    }
}