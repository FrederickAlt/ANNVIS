#if DEBUG>=2
#ifndef LINE_PLOTTER_H
#define LINE_PLOTTER_H

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Xos.h>
#include <iostream>
#include <string>
#include <deque>

struct Line;
struct Point;
struct Polygone;

struct finiteLine{
    double x1;
    double y1;
    double x2;
    double y2;
    unsigned long col;
};

struct coloredPoint{
    std::pair<double,double> p;
    unsigned long col;
};

struct infiniteLine{
    std::pair<double,double> b;
    std::pair<double,double> v;
    unsigned long col;

    infiniteLine(std::pair<double,double> b, std::pair<double,double> v, unsigned long col) : b(std::move(b)), v(std::move(v)),col(col) {};
};

struct transform{
    std::pair<double,double> scale;
    std::pair<double,double> translate;
    unsigned long col;

    void transformLine(finiteLine& line);
    void transformLine(infiniteLine& line);
    void transformPoint(coloredPoint& point);

};

enum Color{
    red,
    green,
    blue,
    black
};

class PolyPlotter {
private:
    std::deque<finiteLine> finLines;
    std::deque<infiniteLine> lines;
    std::deque<coloredPoint> points;

    Display *disp;
    Window window;
    int screen;
    GC gc;
    transform trans;
    unsigned int width, height;

    void updateTransform();    

public:
    ~PolyPlotter();
    PolyPlotter(unsigned int width, unsigned int height);
    void plotPolygone(const Polygone& poly, const Color color);
    void drawText(int x, int y, const std::string &text);
    void plotLine(const Line& line, const Color color);
    void plotLine(std::pair<double,double> X, std::pair<double,double> Y, const Color color);
    void plotPoint(const Point& point, const Color color);
    void transformMembers();
    void display();
    void redraw();
};

#endif // LINE_PLOTTER_H
#endif