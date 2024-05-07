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

    __device__ inline point& operator+=(const point& other){
        x += other.x;
        y += other.y;
        return *this;
    }

    __device__ inline point& operator-=(const point& other){
        x -= other.x;
        y -= other.y;
        return *this;
    }

    __device__ inline point& operator*=(const float& other){
        x *= other;
        y *= other;
        return *this;
    }

    __device__ inline point& operator/=(const float& other){
        x /= other;
        y /= other;
        return *this;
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

    __device__ bool is_valid(){
        return !isnan(x) || !isnan(y);
    }

    __device__ inline void invalidate(){
        x = NAN;
        y = NAN;
    }
};


struct edge{
    private:
    point b;
    point v;

    public:
    __device__ inline point operator()(const float& other){
        point p;
        p.x = b.x + v.x * other;
        p.y = b.y + v.y * other;
        return p;
    };

    __device__ inline void set_b(point b){
        this->b = b;
    }

    __device__ inline void set_v(point v){
        this->v.x = v.x;
        this->v.y = v.y;
    }

    __device__ inline point get_b(){
        point p;
        p.x = b.x;
        p.y = b.y;
        return p;
    }

    __device__ inline point get_v(){
        point p;
        p.x = v.x;
        p.y = v.y;
        return p;
    }
};

// line as <x,v> = mu
struct line{
    private:
    point n; //normed
    float mu;

    public:
    // evaluates <n,p> - mu
    __device__ inline float operator()(point p){
        return n.x * p.x + n.y * p.y - get_mu();
    }

    __device__ inline void set_n(point n){
        D(assert(fabs(n.x * n.x + n.y * n.y - 1) < 0.0001);)
        this->n.x = n.x;
        this->n.y = n.y;
    }

    __device__ inline void set_n(float x, float y){
        D(assert(fabs(x * x + y * y - 1) < 0.0001);)
        this->n.x = x;
        this->n.y = y;
    }

    __device__ inline void invalidate(){
        n.invalidate();
    }

    __device__ inline bool is_valid(){
        return n.is_valid();
    }

    __device__ inline point get_v(){
        point p;
        p.x = n.y;
        p.y = -n.x;
        return p;
    }

    __device__ inline void set_mu(float mu){
        this->mu = mu;
    }

    __device__ inline point get_b(){
        return n * mu;
    }

    __device__ inline float get_mu(){
        return mu;
    }
    
    __device__ inline point get_n(){
        return n;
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