#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#if DEBUG
#include <cassert>
#define D(x) x
#define CUDA_PRINTF(format, ...) printf("t_id=%d: " format, threadIdx.x + blockIdx.x * blockDim.x, ##__VA_ARGS__)
#else
#define D(x)
#endif
//#define CUDA_PRINTF(format, ...) if(threadIdx.x + blockIdx.x * blockDim.x==277)printf(format, ##__VA_ARGS__)
// #define CUDA_PRINTF(format, ...)

struct point;
struct h_point;
__device__ inline point point_from(h_point h);
__device__ inline h_point h_point_from(point p);

// used for computing. Registers are 32bit anyway
struct point{    
    float x;
    float y;

    __device__ inline point operator-(const point& other){
        point p;
        p.x = x - other.x;
        p.y = y - other.y;
        return p;
    }

    __device__ inline point operator/(const float& other){
        point p;
        p.x = x / other;
        p.y = y / other;
        return p;
    }

    __device__ inline point operator*(const float& other){
        point p;
        p.x = x * other;
        p.y = y * other;
        return p;
    }

    __device__ inline point operator+(const point& other){
        point p;
        p.x = x + other.x;
        p.y = y + other.y;
        return p;
    }

    __device__ inline bool operator==(const point& other){
        return x == other.x && y == other.y;
    }

    __device__ inline float dot(const point& other){
        return x * other.x + y * other.y;
    }

    __device__ inline point orth(){
        point p;
        p.x = -y;
        p.y = x;
        return p;
    }

    __device__ inline float norm(){
        return sqrt(x * x + y * y);
    }

    __device__ inline point normed(){
        float l = norm();
        point p;
        p.x = x / l;
        p.y = y / l;
        return p;
    }
};

// for saving
struct h_point{
    private:
    half x;
    half y;    

    public:
    __device__ bool is_valid(){
        return !isnan(__half2float(x)) || !isnan(__half2float(y));
    }

    __device__ inline void invalidate(){
        x = NAN;
        y = NAN;
    }

    __device__ inline float get_x(){
        return __half2float(x);
    }

    __device__ inline float get_y(){
        return __half2float(y);
    }

    __device__ inline void set_x(float x){
        this->x = __float2half(x);
    }

    __device__ inline void set_y(float y){
        this->y = __float2half(y);
    }
};

struct edge{
    private:
    h_point b;
    h_point v;

    public:
    __device__ inline point operator()(const float& other){
        point p;
        p.x = b.get_x() + v.get_x() * other;
        p.y = b.get_y() + v.get_y() * other;
        return p;
    };

    __device__ inline void set_b(point b){
        this->b = h_point_from(b);
    }

    __device__ inline void set_v(point v){
        this->v.set_x(v.x);
        this->v.set_y(v.y);
    }

    __device__ inline point get_b(){
        point p;
        p.x = b.get_x();
        p.y = b.get_y();
        return p;
    }

    __device__ inline point get_v(){
        point p;
        p.x = v.get_x();
        p.y = v.get_y();
        return p;
    }
};

// line as <x,v> = mu
struct line{
    private:
    h_point n; //normed
    half mu;

    public:
    // evaluates <n,p> - mu
    __device__ inline float operator()(point p){
        return n.get_x() * p.x + n.get_y() * p.y - get_mu();
    }

    __device__ inline float operator()(h_point p){
        return n.get_x() * p.get_x() + n.get_y() * p.get_y() - get_mu();
    }

    __device__ inline void set_n(point n){
        D(assert(fabs(n.x * n.x + n.y * n.y - 1) < 0.0001);)
        this->n.set_x(n.x);
        this->n.set_y(n.y);
    }

    __device__ inline void set_n(float x, float y){
        D(assert(fabs(x * x + y * y - 1) < 0.0001);)
        this->n.set_x(x);
        this->n.set_y(y);
    }

    __device__ inline point get_v(){
        point p;
        p.x = n.get_y();
        p.y = -n.get_x();
        return p;
    }

    __device__ inline void set_mu(half mu){
        this->mu = mu;
    }

    __device__ inline point get_b(){
        return point_from(n) * __half2float(mu);
    }

    __device__ inline float get_mu(){
        return __half2float(mu);
    }
    
    __device__ inline point get_n(){
        return point_from(n);
    }
};

// supports 134 million polygones with at most 34 corners. Otherwise expand to 64 bit in future
struct poly_idx{
    private:
    uint len :5;
    uint start : 27;        
    public:
    
    //we can assume 3 corners minimum
    D(__host__) __device__ inline u_int8_t get_len(){
        return len + 3;
    }

    D(__host__) __device__ inline u_int32_t get_start(){
        return start;
    }

    __device__ inline void set_len(u_int8_t l){
        len = l - 3;
    }

    __device__ inline void set_start(u_int32_t s){
        start = s;
    }

    __device__ inline void invalidate(){
        start = 0xFFFFFFFF;
        len = 0xFF;
    }

    __device__ bool is_valid(){
        return *(u_int32_t *) this != 0xFFFFFFFF;
    }

    __device__ inline u_int32_t get_idx(u_int8_t i){
        D(assert(i < get_len());)
        return start + i;
    }
};

__device__ inline point point_from(h_point h){
    point p;
    p.x = h.get_x();
    p.y = h.get_y();
    return p;
}

__device__ inline h_point h_point_from(point p){
    h_point h;
    h.set_x(p.x);
    h.set_y(p.y);
    return h;
}