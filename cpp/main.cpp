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

#if DEBUG==2
void compare_to_neural_net(Polygone& p,int layer, int row=-1, bool preact=false){
    for(auto& point : p.adj_points){            
            if(row>=0){
                double target = nn.evaluate(point->v, layer,preact)[row];
                if(fabs(p.L.eval(point->v,row) - target) > PRECISION){
                    throw std::invalid_argument("approximation is wrong, target: " + std::to_string(target) + " actual: " + std::to_string(p.L.eval(point->v,0)));
                }
            }
            else
            {
                Vector target = nn.evaluate(point->v, layer,preact);
                Vector approx = p.L.eval(point->v);
                if(!(approx - target).bounded_by(PRECISION)){
                    throw std::invalid_argument("approximation is wrong");
                }
            }
        }
}
#endif

//This updates the affine linear functions after polygone creation is done
void update_affine_linears(int** shapes, double** buf, int layer){
    int rows = shapes[layer*2][0];
    int next_rows = shapes[(layer+1)*2][0];
    int next_cols = shapes[(layer+1)*2][1];
    Matrix nextWeights(next_rows, next_cols, buf[(layer+1)*2]);
    Vector nextBias(next_cols, buf[(layer+1)*2+1]);

    for(Polygone& p : polygones){

        for(int row = 0; row < rows; row++){
            for(auto& corner : p.adj_points){
                double val = p.L.eval(corner->v,row);
                //not sufficient to determine weither poly is positive or negative
                if(-PRECISION < val and val < PRECISION){
                    continue;
                }                
                else if(val < -PRECISION){
                    p.L.W.zero_out_row(row);
                    p.L.b[row] = 0;
                }
                goto UNAMBIGUOUS;
            }
            std::cout << "corners evaluated to: " << std::endl;
            for(auto corner : p.adj_points){
                std::cout << p.L.eval(corner->v,row) << std::endl;
            }
            //this is close to impossible and will only happen if there are polys with the size of PRECISION
            throw std::runtime_error("Affline Linear could not be constructed from corner point values.");
            UNAMBIGUOUS:;
            #if DEBUG>=1
            for(auto& corner : p.adj_points){
                if(p.L.eval(corner->v,row) < -PRECISION){
                    std::cout << "Corners evaluated to: " << std::endl;
                    lp.plotPolygone(p,black);                    
                    for(auto& corner2 : p.adj_points){
                        std::cout << p.L.eval(corner2->v,row);
                        if(corner2 == corner){
                            std::cout << " <-";
                            lp.plotPoint(*corner2,red);
                        }
                        std::cout << std::endl;
                    }
                    lp.display();
                    throw std::runtime_error("Affline Linear evaluated to negative.");      
                }
            }
            #endif
        }
        #if DEBUG>= 2
        //check that the corners evaluate correctly        
        try{
            compare_to_neural_net(p,layer+1);
        }
        catch(std::invalid_argument& e){
            for(auto& corner : p.adj_points){
                Vector target = nn.evaluate(corner->v, layer+1,false);
                Vector approx = p.L.eval(corner->v);
                for(int row = 0; row < rows; row++){
                    if(fabs(target[row] - approx[row]) > PRECISION)
                        std::cout << "row " << row << " - target: " << target[row] << " actual: " << approx[row] << std::endl;
                }
            }
            lp.plotPolygone(p,black);
            lp.display();            
            throw e;
        }
        std::cout << "post approximation is correct" << std::endl;
        #endif
        
        p.L = nextWeights * p.L + nextBias;

        //also extremely unlikely but would also need special handling in the algorithm so just throw
        if(p.L.W == 0){
            throw std::invalid_argument("Matrix is zero");
        }        
        #if DEBUG>= 2
        //check that the corners evaluate correctly        
        try{
            compare_to_neural_net(p,layer+2, -1,true);
        }
        catch(std::invalid_argument& e){
            for(auto& corner : p.adj_points){
                Vector target = nn.evaluate(corner->v, layer+2,true);
                Vector approx = p.L.eval(corner->v);
                for(int row = 0; row < rows; row++){
                    if(fabs(target[row] - approx[row]) > PRECISION)
                        std::cout << "row " << row << " - target: " << target[row] << " actual: " << approx[row] << std::endl;
                }
            }
            lp.plotPolygone(p,black);
            lp.display();            
            throw e;
        }
        std::cout << "pre approximation is correct" << std::endl;
        #endif        
    }
}

//find next polygone for the marching front algorithm that contains the origin point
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

bool evaluates_to_zero(const Line& l, int row, int layer){
    for(int t = -10; t <= 10; t++){
        Vector v = l.eval(t);
        double res = nn.evaluate(v,layer,true)[row];
        if(fabs(res) > PRECISION)
        {
            std::cout << "neural net evaluated to " << res << std::endl;
            return false;
        }
    }
    return true;
}
#endif

bool marching_front(Point* originPoint, Polygone* start, int row, int layer, deque<Polygone*>* visited_polys_param = nullptr, Line* curLine = nullptr, affine_linear* lastAffine = nullptr){

    //we need those for the edgecase where we intersect a polygone in one point only to remember the polygones 
    //from previous iterations that also lie next to the current originPoint
    deque<Polygone*> visited_polys;
    Polygone* curPoly = start;
    Point* curPoint = originPoint;

    if(visited_polys_param){
        visited_polys = *visited_polys_param;
    }

    while(1){
        //only if we actually have a new affine linear function we have to generate a new line
        if(!lastAffine or !lastAffine->matches(curPoly->L,row)){ 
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

        std::cout << "----------------------------cut_polygone start------------------------" << std::endl;
        if(!evaluates_to_zero(curPoly,row)){
            throw std::invalid_argument("polygone does not evaluate to zero");
        }
        #endif
        auto [cuts,created_polys] = cut_polygone(curPoly, curLine, row);
        #if DEBUG==2
        std::cout << "----------------------------cut_polygone end------------------------" << std::endl;
        if(!cuts.second)
            std::cout << "cuts.second is nullptr: "<< std::endl;
        
        //check that the polys are either positive or negative but not both
        bool positive=false,negative=false;
        for(auto& corner : created_polys.first->adj_points){
            double val = created_polys.first->L.eval(corner->v)[row];
            if(val < -PRECISION)
                negative = true;
            else if(val > PRECISION)
                positive = true;
        }
        if(positive && negative){
            throw std::runtime_error("polygone is both positive and negative");
        }
        if(created_polys.second){
            positive=false,negative=false;
            for(auto& corner : created_polys.second->adj_points){
                double val = created_polys.second->L.eval(corner->v)[row];
                if(val < -PRECISION)
                    negative = true;
                else if(val > PRECISION)
                    positive = true;
            }
            if(positive && negative){
                throw std::runtime_error("polygone is both positive and negative");
            }
        }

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
        }

        if(!curPoint){
            Polygone* nextPoly = find_next_poly(visited_polys, cuts.first, row);
            if(nextPoly){            
                std::cout << "starting marching front at first cut" << std::endl;
                bool finished = marching_front(cuts.first, nextPoly, row, layer, &visited_polys, curLine, lastAffine);
                std::cout << "finished marching front at first cut" << std::endl;
                if(finished)
                    return true;
            }
            originPoint = cuts.first;
            curPoint = cuts.first;
        }
        else if(cuts.first != curPoint){
            #if DEBUG>1
            if(cuts.second != curPoint)
                throw std::invalid_argument ("None of the cuts agrees with curPoint. This should not happen.");
            #endif
            std::swap(cuts.first,cuts.second);
        }
        //this happens only if we had a level set that was closed, then we are done
        if(originPoint == cuts.second)
            return true;       
        
        if(cuts.second == nullptr){
            //We intersected the polygone only in one point, search for the next neighbor of this point or stop if non is left
            cuts.second = cuts.first;
        }
    
        curPoly = find_next_poly(visited_polys, cuts.second, row);
        if(nullptr == curPoly){
            #if DEBUG==2
            std::cout << "no next poly found" << std::endl;
            if(fabs(fabs(cuts.second->v[0]) - 10) > PRECISION and fabs(fabs(cuts.second->v[1]) - 10) > PRECISION)
                throw std::invalid_argument("did not terminate at border.");
            #endif
            return false;
        }
        curPoint = cuts.second;
    }
}

void marching_front(auto start, int row, int layer){
    bool closed_level_set = marching_front(nullptr, start, row, layer);
    #if DEBUG==2
    validityCheck(row+1);
    std::cout <<"validity check passed for row " << row << std::endl;
    #endif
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
            std::cout << "searching for starting polygone for row " << row << std::endl;          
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
            marching_front(start,row,h+1);
            #if DEBUG==2
            std::cout << "----------------------marching front end------------------------" << std::endl;
            #endif
        }
        if(h < num_arrays-2){
            #if DEBUG>=1
            std::cout << "updating affine linear functions" << std::endl;
            #endif
            update_affine_linears(shapes, buffers,h);
        }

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