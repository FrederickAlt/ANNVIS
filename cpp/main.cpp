#include <iostream>
#include <deque>
#include "include/basic_math.h"
#include "include/geometry.h"
#include "include/utils.h"
#include <cmath>
#ifndef DEBUG
#define DEBUG 0
#elif DEBUG>=1
#include "plotter.h"
extern PolyPlotter lp;
#include "neural_network.h"
Neural_Network nn;
#endif
#if DEBUG <3
bool plot=false;
#else
bool plot=true;
#endif

deque<Line> lines;
deque<Point> points;
deque<Polygone> polygones;

//This updates the affine linear functions after polygone creation is done
void update_affine_linears(int rows, Matrix nextWeights, Vector nextBias, int layer){
    for(Polygone& p : polygones){
        int ambiguous_rows = rows;
        
        for(auto corner : p.adj_points){
            Vector hidden_values = p.L * corner->v;
            for (int i = 0; i < rows; i++){
                if(hidden_values [i] < PRECISION){
                    p.L.W.zero_out_row(i);
                    p.L.b[i] = 0;
                }
                else if(hidden_values [i] > -PRECISION and hidden_values [i] < PRECISION)
                    continue;
                ambiguous_rows--;
            }
            if (ambiguous_rows == 0)
                break;
        }

        if(ambiguous_rows > 0)
            throw std::runtime_error("Affline Linear could not be reconstructed from corner points.");
        
        p.L = nextWeights * p.L + nextBias;

        if(p.L.W == 0){
            throw std::invalid_argument("Matrix is zero");
        }

        #if DEBUG>1
        //check that the corners evaluate correctly        
        for(auto& point : p.adj_points){
            double target = nn.evaluate(point->v, layer)[0];
            if(fabs(p.L.eval(point->v,0) - target) > PRECISION){
                throw std::invalid_argument("approximation is wrong, target: " + std::to_string(target) + " actual: " + std::to_string(p.L.eval(point->v,0)));
            }
        }
        std::cout << "approximation is correct" << std::endl;
        #endif

    }
}

//find next polygone for the marching front algorithm
Polygone* find_next_poly(deque<Polygone*>& visited_polys, Point* originPoint, int row){
    for(auto p : originPoint->member_polygones){
        if(visited_polys.contains(p))
            continue;
        if(evaluates_to_zero(p,row)){
            return p;                
        }
    }
    return nullptr;
}

#if DEBUG==2
bool evaluates_to_zero(const affine_linear& L, const Line& l, int row){
    for(int t = -10; t <= 10; t++){
        Vector v = l.eval(t);
        double res = L.eval(v,row);
        if(fabs(res) > PRECISION)
        {
            std::cout << "affine linear function evaluated to " << res << std::endl;
            return false;
        }
    }
    return true;
}
#endif

Point* marching_front(Point* originPoint, Polygone* start, int row, deque<Polygone*>* visited_polys_param = nullptr){

    //we need those for the edgecase where we intersect a polygone in one point only to remember the polygones 
    //from previous iterations that also lie next to the current originPoint
    deque<Polygone*> visited_polys;
    Polygone* curPoly = start;
    Line* curLine = nullptr;
    affine_linear* lastAffine = nullptr;
    Point* curPoint = originPoint;

    if(visited_polys_param){
        visited_polys = *visited_polys_param;
    }

    while(curPoly!=nullptr){                

        //only if we actually have a new affine linear function we have to generate a new line
        if(lastAffine != &curPoly->L) {
            lastAffine = &curPoly->L;
            curLine = curPoly->L.find_level_set(row);
            #if DEBUG==2
            std::cout << "found new line" << std::endl;
            if(!evaluates_to_zero(curPoly->L,*curLine, row)){
                throw std::invalid_argument("line does not evaluate to zero");
            }
            #endif
        }
        #if DEBUG==2
        else{
            std::cout << "using old line" << std::endl;
        }
        if(curPoint){
            for(auto edge: curPoly->edges){
                if(pointOnLine(curPoint->v,*edge)){                        
                    goto ONLINE;
                }
            }            
            throw std::invalid_argument("point is not on any of the edges of the polygone");
        
            ONLINE:

            if(!pointOnLine(curPoint->v,*curLine)){                
                throw std::invalid_argument("curpoint is not on the line");
            }   
        }
        #endif

        #if DEBUG==2
        std::cout << "----------------------------cut_polygone start------------------------" << std::endl;
        if(!evaluates_to_zero(curPoly,row)){
            throw std::invalid_argument("polygone does not evaluate to zero");
        }
        #endif
        auto [cuts,created_polys] = cut_polygone(curPoly, curLine);
        #if DEBUG==2
        std::cout << "----------------------------cut_polygone end------------------------" << std::endl;
        if(!cuts.second)
            std::cout << "cuts.second is nullptr: "<< std::endl;

        if(curPoint and curPoint != cuts.first and curPoint != cuts.second){
            for(auto poly : curPoint->member_polygones){
                if(poly == curPoly)
                    lp.plotPolygone(*poly, green);
                else
                    lp.plotPolygone(*poly, black);
            }
            lp.plotPoint(*cuts.first,blue);
            lp.plotPoint(*cuts.second,blue);
            lp.plotLine(*curLine,blue);
            lp.plotPoint(*curPoint,red);
            lp.display();
            throw std::invalid_argument("curPoint is not equal to any of the cuts");
        }

        if((cuts.first and !pointOnLine(cuts.first->v, *curLine)) or (cuts.second and !pointOnLine(cuts.second->v, *curLine))){
            throw std::invalid_argument("cuts are not on the line");
        }
        #endif
        
        if(created_polys.second != nullptr){
            //we are going to move to a new point. We don't need to remeber past polygones
            //since the next point will only have the current polygone as a member
            #if DEBUG==2
            std::cout << "going to new point" << std::endl;
            #endif
            visited_polys.clear();
            visited_polys.push_back(curPoly);
            visited_polys.push_back(created_polys.second);
        }
        else{
            //We are staying at the same point and have chosen the wrong poly as it is only intersected in one point
            #if DEBUG==2
            std::cout << "staying at same point" << std::endl;
            #endif
            visited_polys.push_back(created_polys.first);   
            if(cuts.second == nullptr){
                //We intersected the polygone only in one point, search for the next neighbor of this point or stop if non is left
                #if DEBUG==2
                if(curPoint != nullptr and curPoint != cuts.first)
                    throw("Polygone only cut in a single point but the point is not the curPoint.");
                #endif
                curPoly = find_next_poly(visited_polys, cuts.first, row);
                if(nullptr == curPoly){
                    #if DEBUG==2
                    std::cout << "no next poly found" << std::endl;
                    #endif
                    return curPoint;
                }
            }         
        }
        if(originPoint == nullptr){
            //we are starting out and both ends need to be progressed
            Polygone* nextPoly = find_next_poly(visited_polys, cuts.second, row);
            #if DEBUG==2
                std::cout << "starting marching front at second cut" <<  std::endl;
            #endif
            originPoint = marching_front(cuts.second, nextPoly, row, &visited_polys);
            #if DEBUG==2
                std::cout << "continouing marching front at first cut" << std::endl;
            #endif
            curPoint = cuts.second;
        }
        else if(cuts.first == originPoint || cuts.second == originPoint){
            //we have come back to the origin point and are done
            #if DEBUG==2
            std::cout << "origin point reached again" << std::endl;
            #endif
            return curPoint;
        }
        if(cuts.first != curPoint){
            curPoly = find_next_poly(visited_polys, cuts.first, row);
            if(nullptr == curPoly){
                #if DEBUG==2
                std::cout << "no next poly found" << std::endl;
                #endif
                return curPoint;
            }
            #if DEBUG==2
            std::cout << "setting curPoint to " << cuts.first << std::endl;
            #endif
            curPoint = cuts.first;
        }
        else if(cuts.second != curPoint){
            curPoly = find_next_poly(visited_polys, cuts.second, row);
            if(nullptr == curPoly){
                #if DEBUG==2
                std::cout << "no next poly found" << std::endl;
                #endif
                return curPoint;
            }
            #if DEBUG==2
            std::cout << "setting curPoint to " << cuts.second << std::endl;
            #endif
            curPoint = cuts.second;            
        }
        #if DEBUG==2
        else{
            throw("None of the cuts agrees with curPoint. This should not happen.");
        }
        #endif
    }
    return curPoint;
}

void marching_front(auto start, int row){
    marching_front(nullptr, start, row);
}

extern "C" int generate_lines(int32_t num_arrays, int32_t** shapes, double** buffers, double x_min, double x_max, double y_min, double y_max) {
    #if DEBUG
    try{
        nn = Neural_Network(num_arrays, shapes, buffers);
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
        std::cout << "---------------------starting with layer " << h+1 << "----------------------" << std::endl;

        for(int row=0; row < shapes[h*2][0]; row++) {
            #if DEBUG==0
            display_progress(row, shapes[h*2][0]);
            #endif

            //find the first polygone where the affine linear function passes through 0  
            #if DEBUG>=1
            std::cout << "searching for starting polygone" << std::endl;          
            #endif
            auto start = find_starting_polygone(row, &polygones[0]);
            if (start == nullptr) {
                #if DEBUG>=1
                std::cout << "no starting polygone found for row "<< row << std::endl;
                #endif
                continue;
            }
            #if DEBUG>=1
            std::cout << "found starting polygone" << std::endl;
            #endif
            //start a marching fron algorithm at both ends to split polygones up
            #if DEBUG==2           
            if(!evaluates_to_zero(start,row)){
                throw std::runtime_error("starting poly does not evaluate to zero");
            }
            std::cout << "----------------------marching front start------------------------" << std::endl;
            #endif
            marching_front(start,row);
            #if DEBUG==2
            std::cout << "----------------------marching front end------------------------" << std::endl;
            #endif
        }
        if(h < num_arrays-2)
            update_affine_linears(shapes[h*2][0], Matrix(shapes[(h+1)*2][0],shapes[(h+1)*2][1],buffers[(h+1)*2]), Vector(shapes[(h+1)*2 + 1][0],buffers[(h+1)*2+1]),h);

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

extern "C" void populateLineArray(double* buffer){
    #if DEBUG==3
    PolyPlotter lp(1000,1000);
    for(auto line : lines){
        lp.plotLine(line,black);
    }
    for(auto point : points){
        lp.plotPoint(point,black);
    }
    lp.display();
    #endif
    for (std::size_t i = 0; i < lines.size(); ++i) {
        double x0,y0,x1,y1;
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