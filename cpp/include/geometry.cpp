#include "geometry.h"
#include "basic_math.h"


// def compute_intersection(self, l):
//         b = self.b - l.b if self.atInfinity == False else self.b
//         d = (-self.v[0]*l.v[1] + self.v[1]*l.v[0])
//         if d == 0:
//             return None
//         t = (l.v[1]*b[0] - l.v[0] * b[1])/d
//         if not self.valid_t(t):                
//             return None        
//         return point(self(t), atInfinity = self.atInfinity)

Vector Line::eval(float t)
{
    return v*t + b;
}

void intersect_lines(Line l1, Line l2)
{
    float v11 = l1.v[0];
    float v12 = l1.v[1];
    float v21 = l2.v[0];
    float v22 = l2.v[1];
    float b1 = l2.b[0] - l1.b[0];
    float b2 = l2.b[1] - l1.b[1];

    float d = v11*v22 - v12*v21;
    if(d == 0){
        return;
    }
    float t1 = (v22*b1 - v12*b2)/d;
    float t2 = (v11*b2 - v21*b1)/d;

    

    Vector intersect_point = l1.eval(t1);
    points.emplace_back();
    points.back().v = intersect_point;

    l1.points[t1] = &points.back();
    l2.points[t2] = &points.back();
}