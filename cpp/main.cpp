#include <iostream>
#include <deque>
#include "include/basic_math.h"
#include "include/geometry.h"
#include "include/utils.h"
#include <cmath>
#include "neural_network.h"
Neural_Network nn;
#ifdef DEBUG
    #define DEBUG_COUT std::cout
#else
    #define DEBUG_COUT 0 && std::cout
#endif

deque<Point> points;
deque<Polygone> polygones;
int total_steps = 0, cur_step = 0;

#if DEBUG==2
void compare_to_neural_net(Polygone& p,int layer, int row=-1, bool preact=false){
    for(auto& point : p.adj_points){            
            if(row>=0){
                double target = nn.evaluate(point->pos, layer,preact)[row];
                if(fabs(p.L.eval(point->pos,row) - target) > PRECISION){
                    throw std::invalid_argument("approximation is wrong, target: " + std::to_string(target) + " actual: " + std::to_string(p.L.eval(point->pos,0)));
                }
            }
            else
            {
                Vector target = nn.evaluate(point->pos, layer,preact);
                Vector approx = p.L.eval(point->pos);
                if(!(approx - target).bounded_by(PRECISION)){
                    throw std::invalid_argument("approximation is wrong");
                }
            }
        }
}
#endif

//This updates the affine linear functions after polygone creation is done
void update_affine_linears(int** shapes, double** buf, int layer){
    int rows = shapes[(layer-1)*2][0];
    int next_rows = shapes[layer*2][0];
    int next_cols = shapes[layer*2][1];
    Matrix nextWeights(next_rows, next_cols, buf[layer*2]);
    Vector nextBias(next_cols, buf[layer*2+1]);

    double factor = (double)rows / polygones.size(), counter = 1;

    for(Polygone& p : polygones){
        #ifndef DEBUG
        if(counter >= 1){
            counter -= 1;
            display_progress(++cur_step, total_steps, layer);
        }
        counter += factor;
        #endif

        for(int row = 0; row < rows; row++){
            double val;
            for(auto& corner : p.adj_points){
                val = corner->val[row];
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
            //this is close to impossible and will only happen if there are polys with the size of PRECISION
            throw std::runtime_error("Affline Linear could not be constructed from corner point values.");
            UNAMBIGUOUS:;
            #if DEBUG>=1
            for(auto& corner : p.adj_points){
                if(p.L.eval(corner->pos,row) < -PRECISION){                    
                    throw std::runtime_error("Affline Linear evaluated to negative.");      
                }
            }
            #endif
        }
        #if DEBUG>= 2
        //check that the corners evaluate correctly        
        compare_to_neural_net(p,layer);
        std::cout << "post approximation is correct" << std::endl;
        #endif
        
        p.L = nextWeights * p.L + nextBias;

        //also extremely unlikely but would also need special handling in the algorithm so just throw
        if(p.L.W == 0){
            throw std::invalid_argument("Matrix is zero");
        }        
        #if DEBUG>= 2
        //check that the corners evaluate correctly        
        compare_to_neural_net(p,layer+1, -1,true);        
        std::cout << "pre approximation is correct" << std::endl;
        #endif        
    }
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

extern "C" int generate_lines(int32_t num_arrays, int32_t** shapes, double** buffers, double x_min, double x_max, double y_min, double y_max) {
    #if DEBUG
    try{        
    #endif
    nn = Neural_Network(num_arrays, shapes, buffers);
    //clear all the data from the previous run
    points.clear();
    polygones.clear();
    if (num_arrays < 4) {
        std::cout << "num_arrays must be at least 4 to represent a valid neural Network" << std::endl;
        return -1;
    }
    if(num_arrays % 2 != 0){
        std::cout << "num_arrays must be even" << std::endl;
        return -1;
    }
    construct_initial_poly(buffers,shapes,x_min,x_max,y_min,y_max);

    int hidden_layers = num_arrays/2 - 1;

    total_steps = 0, cur_step = 0;
    for(int h=1; h<= hidden_layers; h++){
        total_steps += 2* shapes[(h-1)*2][0];
    }
    total_steps -= shapes[(hidden_layers-1)*2][0];
    print_header();

    for(int h=1; h <= hidden_layers; h++) {
        DEBUG_COUT << "---------------------starting with layer " << h << "----------------------" << std::endl;
        //evaluate all points for the hidden layer 
        DEBUG_COUT<< "evaluating points" << std::endl;
        for(auto& point : points){
            //evaluate the point with the neural network
            point.val = nn.evaluate(point.pos, h, true);
        }

        DEBUG_COUT << "constructing lines" << std::endl;

        for(int row=0; row < shapes[(h-1)*2][0]; row++) {
            #ifndef DEBUG
            display_progress(++cur_step, total_steps, h);
            #endif

            size_t initial_size = polygones.size();

            for(size_t i = 0; i < initial_size; i++){
                if(evaluates_to_zero(&polygones[i],row)){
                    //cut these polygones, update new intersection points value
                    cut_polygone(&polygones[i], row);
                }
            }
        }
        if(h < hidden_layers){            
            DEBUG_COUT << "updating affine linear functions" << std::endl;            
            update_affine_linears(shapes, buffers,h);
        }
        #if DEBUG>= 2
        else{
        //check that the corners evaluate correctly           
            for(auto& poly : polygones){
                for(int row = 0; row < (*poly.adj_points.begin())->val.rows(); row++){
                    bool negative = false;
                    bool positive = false;
                    for(auto point : poly.adj_points){

                        if(point->val[0] < -PRECISION){
                            negative = true;
                        }
                        else if(point->val[0] > PRECISION){
                            positive = true;
                        }
                    }
                    

                    if(negative and positive){
                        throw std::runtime_error("polygone is both positive and negative");
                    }
                }
            }
        }
        #endif 
    }
    std::wcout << std::endl;

    int lines_generated = 0;
    for(auto& poly : polygones){
        lines_generated += poly.adj_points.size();
    }

    return lines_generated;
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

    int line_index = 0;
    for(auto& poly : polygones){
        auto point_it = poly.adj_points.begin();
        buffer[line_index * 4 + 0] = (*point_it)->pos[0];
        buffer[line_index * 4 + 1] = (*point_it)->pos[1];
        for(point_it++; point_it != poly.adj_points.end(); point_it++){
            buffer[line_index * 4 + 2] = (*point_it)->pos[0];
            buffer[line_index * 4 + 3] = (*point_it)->pos[1];
            line_index++;
            buffer[line_index * 4 + 0] = (*point_it)->pos[0];
            buffer[line_index * 4 + 1] = (*point_it)->pos[1];
        }
        buffer[line_index * 4 + 2] = (*poly.adj_points.begin())->pos[0];
        buffer[line_index * 4 + 3] = (*poly.adj_points.begin())->pos[1];
    }
}