#include <iostream>
#include <deque>
#include "include/basic_math.h"
#include "include/geometry.h"
#include "include/utils.h"
#ifdef DEBUG
#include "plotter.h"
#endif

deque<Line> lines;
deque<Point> points;
deque<Polygone> polygones;

//This updates the affine linear functions after polygone creation is done
void update_affine_linears(int rows, Matrix nextWeights, Vector nextBias){
    for(Polygone& p : polygones){
        int ambiguous_rows = rows;
        
        for(auto corner : p.adj_points){
            Vector hidden_values = p.L * corner->v;
            for (int i = 0; i < rows; i++){
                if(hidden_values [i] < 0){
                    p.L.W.zero_out_row(i);
                    p.L.b[i] = 0;
                }
                else if(hidden_values [i] == 0)
                    continue;
                ambiguous_rows--;
            }
            if (ambiguous_rows == 0)
                break;
        }
        
        //this could be optimized
        p.L = nextWeights * p.L + nextBias;
    }
}

//find next polygone for the marching front algorithm
Polygone* find_next_poly(std::pair<Polygone*,Polygone*> visitedPolys, Point* originPoint, int row){
    for(auto p : originPoint->member_polygones)
        if(p != visitedPolys.first && p != visitedPolys.second && evaluates_to_zero([row,p](Vector &v){return p->L.eval(v,row);},p)){
            return p;                
        }
    
    return nullptr;
}

void marching_front(Point* originPoint, Polygone* start, int row){

    Polygone* curPoly = start;
    Line* curLine = nullptr;
    affine_linear* lastAffine = nullptr;

    while(curPoly!=nullptr){                

        //only if we actually have a new affine linear function we have to generate a new line
        if(lastAffine != &curPoly->L) {
            lastAffine = &curPoly->L;
            curLine = curPoly->L.find_level_set(row);
        }
        
        auto [cuts,created_polys] = cut_polygone(curPoly, curLine);

        if(cuts.first != originPoint){
            //if we just start out, then we need to also progress on the other side
            if(cuts.second != originPoint){
                Polygone* nextPoly = find_next_poly(created_polys, cuts.second, row);                
                marching_front(cuts.second, nextPoly,row);                             
            }
            curPoly = find_next_poly(created_polys, cuts.first, row);
            if(nullptr == curPoly)
                return;
            originPoint = cuts.first;
        }
    }
}

void marching_front(auto start, int row){
    marching_front(nullptr, start, row);
}

extern "C" int generate_lines(int32_t num_arrays, int32_t** shapes, float** buffers, float x_min, float x_max, float y_min, float y_max) {
    #if DEBUG
    try{
    #endif
    std::cout << "starting to generate lines" << std::endl;
    //clear all the data from the previous run
    lines.clear();
    points.clear();
    polygones.clear();

    if (num_arrays < 4) {
        std::cout << "num_arrays must be at least 4 to represent a valid neural Network" << std::endl;
        return -1;
    }
    construct_initial_poly(buffers,shapes,x_min,x_max,y_min,y_max);

    int hidden_layers = num_arrays/2 - 1;

    for(int h=0; h < hidden_layers-1; h++) {
        std::cout << "starting with layer " << h+1 << std::endl;

        for(int row=0; row < shapes[h*2][0]; row++) {
            #ifndef DEBUG
            display_progress(row, shapes[h*2][0]);
            #endif

            //find the first polygone where the affine linear function passes through 0  
            std::cout << "searching for starting polygone" << std::endl;          
            auto start = find_starting_polygone(h, &polygones[0]);
            if (start == nullptr) {
                std::cout << "no starting polygone found for row "<< row << std::endl;
                continue;
            }
            std::cout << "found starting polygone" << std::endl;
            //start a marching fron algorithm at both ends to split polygones up
            marching_front(start,row);
        }
        if(h < num_arrays-2)
            update_affine_linears(shapes[h*2][0], Matrix(shapes[(h+1)*2][0],shapes[(h+1)*2][1],buffers[(h+1)*2]), Vector(shapes[(h+1)*2 + 1][0],buffers[(h+1)*2+1]));

        std::cout << "finished layer " << h+1 << std::endl;
        std::cout << "number of polygones: " << polygones.size() << std::endl;
        std::cout << "number of lines: " << lines.size() << std::endl;
        std::cout << "number of points: " << points.size() << std::endl;
    }

    return lines.size();
    #if DEBUG
    }
    catch(std::exception& e){
        std::cout << e.what() << std::endl;
        return -1;
    } catch(...) {
        std::cerr << "An unknown error occurred!" << std::endl;
        return -2; // Return a non-zero exit code to indicate an error
    }
    #endif
}

extern "C" void populateLineArray(float* buffer){
    #ifdef DEBUG
    LinePlotter lp(1000,1000);
    for(auto line : lines){
        lp.plotLine(line,"black");
    }
    for(auto point : points){
        lp.plotPoint(point,"black");
    }
    lp.display();
    #endif
    for (std::size_t i = 0; i < lines.size(); ++i) {
        float x0,y0,x1,y1;
        Line line = lines[i];

        //get the lowest and highest point to span the line
        auto lowest = line.points.begin();
        auto highest = line.points.rbegin();

        x0 = lowest->second->v[0];
        y0 = highest->second->v[0];
        x1 = lowest->second->v[1];
        y1 = highest->second->v[1];

        buffer[i*4 + 0] = x0;
        buffer[i*4 + 1] = x1;
        buffer[i*4 + 2] = y0;
        buffer[i*4 + 3] = y1;
    }
}