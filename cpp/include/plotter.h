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

struct finiteLine{
    float x1;
    float y1;
    float x2;
    float y2;
    unsigned long col;
};

struct coloredPoint{
    std::pair<float,float> p;
    unsigned long col;
};

struct infiniteLine{
    std::pair<float,float> b;
    std::pair<float,float> v;
    unsigned long col;

    infiniteLine(std::pair<float,float> b, std::pair<float,float> v, unsigned long col) : b(std::move(b)), v(std::move(v)),col(col) {};
};

struct transform{
    std::pair<float,float> scale;
    std::pair<float,float> translate;
    unsigned long col;

    void transformLine(finiteLine& line);
    void transformLine(infiniteLine& line);
    void transformPoint(coloredPoint& point);

};

class LinePlotter {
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
    ~LinePlotter();
    LinePlotter(unsigned int width, unsigned int height);
    void drawText(int x, int y, const std::string &text);
    void plotLine(const Line& line, const std::string& color);
    void plotLine(std::pair<float,float> X, std::pair<float,float> Y, const std::string& color);
    void plotPoint(const Point& point, const std::string& color);
    void transformMembers();
    void display();
    void redraw();
};

#endif // LINE_PLOTTER_H
