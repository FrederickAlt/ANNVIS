// my_c_library.cpp
#define DEBUG 1

#include <iostream>
#include "include/basic_math.h"
#include "include/geometry.h"
#include "include/utils.h"

DynamicArray<Line> lines;
DynamicArray<Point> points;
DynamicArray<Polygone> polygones;

void marching_front(Polygone* start, int row){
    marching_front(nullptr, start,row);
}

void marching_front(Point* originPoint, Polygone* start, int row){

    static Polygone* curPoly = start;

    while(1){        
        static Line* curLine = nullptr;
        static affine_linear* lastAffine = nullptr;

        if (curPoly == nullptr)
            continue;

        //only if we actually have a new affine linear function we have to generate a new line
        if(lastAffine != &curPoly->L) {
            lastAffine = &curPoly->L;
            curLine = &curPoly->L.find_level_set(row);
        }
        
        auto [cut1,cut2] = cut_polygone(curPoly, curLine);

        if(cut1 == originPoint){
            //if just start out there are two ends that need to be progressed
            if(originPoint == nullptr)
                marching_front(cut1, start, row);
            originPoint = cut1;
        }
        else
            originPoint = cut2;

        if(originPoint->member_polygones.size() > 2){
            bool found = false;
            for(Polygone* p : originPoint->member_polygones)
                if(p != curPoly && evaluates_to_zero([row](Vector &v){return curPoly->L.eval(v,row);},curPoly)){
                    curPoly = p;
                    break;
                }
            if(!found){
                return;
            }
            
        }
    }
}

extern "C" void generate_net(int32_t num_arrays, int32_t** shapes, float** buffers) {

    generate_net(num_arrays, shapes, buffers, -10, 10, -10, 10);
}

extern "C" void generate_net(int32_t num_arrays, int32_t** shapes, float** buffers, float x_min, float x_max, float y_min, float y_max) {
    
    if (num_arrays < 4) {
        std::cout << "num_arrays must be at least 4 to represent a valid neural Network" << std::endl;
        return;
    }    
    construct_initial_poly(buffers,shapes,x_min,x_max,y_min,y_max);

    for(int h =0; h < num_arrays-1; h++) {
        for(int row=0; row < shapes[h][0]; row++) {
            display_progress(row, shapes[h][0]);

            //find the first polygone where the affine linear function passes through 0            
            Polygone* start = find_starting_polygone(h, polygones.begin());
            //start a marching fron algorithm at both ends to split polygones up
            marching_front(start,row);
        }

        std::cout << "finished layer " << h << std::endl;
        std::cout << "number of polygones: " << polygones.get_size() << std::endl;
    }
}