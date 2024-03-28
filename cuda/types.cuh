#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

    __device__ inline float dot(const point& other){
        return x * other.x + y * other.y;
    }
};

// for saving
union h_point{    
    half x;
    half y;    

    __device__ bool is_valid(){
        return ((u_int16_t) y << 16 | (u_int16_t) x) != 0xFFFFFFFF;
    }

    __device__ inline void invalidate(){
        x = NAN;
        y = NAN;
    }
};

struct line{
    h_point b;
    h_point v;

    __device__ inline point operator()(const float& other){
        point p;
        p.x = __half2float(b.x) + __half2float(v.x) * other;
        p.y = __half2float(b.y) + __half2float(v.y) * other;
        return p;
    };
};

// supports 134 million polygones with at most 34 corners. Otherwise expand to 64 bit in future
struct poly_idx{
    private:
    uint len :5;
    uint start : 27;        
    public:
    
    //we can assume 3 corners minimum
    __device__ inline u_int8_t get_len(){
        return len + 3;
    }

    __device__ inline u_int32_t get_start(){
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
};

__device__ inline point point_from(h_point h){
    point p;
    p.x = __half2float(h.x);
    p.y = __half2float(h.y);
    return p;
}

__device__ inline h_point h_point_from(point p){
    h_point h;
    h.x = __float2half(p.x);
    h.y = __float2half(p.y);
    return h;
}