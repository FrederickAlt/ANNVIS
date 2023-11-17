#if DEBUG>=1
#include "plotter.h"
#include <cmath>
#include <unordered_map>
#include "geometry.h"

void PolyPlotter::updateTransform()
{
    double x_min = std::numeric_limits<double>::max();
    double x_max = std::numeric_limits<double>::min();
    double y_min = std::numeric_limits<double>::max();
    double y_max = std::numeric_limits<double>::min();

    if(finLines.empty() && points.empty()){
        trans = {{1,1},{0,0}};
        return;
    }

    for(auto finLine : finLines) {
        x_min = std::min(x_min, std::min(finLine.x1, finLine.x2));
        x_max = std::max(x_max, std::max(finLine.x1, finLine.x2));
        y_min = std::min(y_min, std::min(finLine.y1, finLine.y2));
        y_max = std::max(y_max, std::max(finLine.y1, finLine.y2));
    }

    for(auto point : points){
        x_min = std::min(x_min, point.p.first);
        x_max = std::max(x_max, point.p.first);
        y_min = std::min(y_min, point.p.second);
        y_max = std::max(y_max, point.p.second);
    }

    if (x_max == x_min) {
        x_max += .5;
        x_min -= .5;
    }

    if (y_max == y_min) {
        y_max += .5;
        y_min -= .5;
    }

    double newWidth = width * .9;
    double newHeight = height * .9;

    trans.scale.first = newWidth / (x_max - x_min);
    trans.scale.second = newHeight / (y_max - y_min);

    trans.translate.first = -x_min * trans.scale.first + width * .05;
    trans.translate.second = -y_min * trans.scale.second + height * .05;
}

PolyPlotter::PolyPlotter(unsigned int width, unsigned int height)
{

    disp = XOpenDisplay(nullptr);
    if (disp == nullptr) {
        std::cerr << "Cannot open display" << std::endl;
        return;
    }

    screen = DefaultScreen(disp);

    this-> width = width;
    this-> height = height;

    window = XCreateSimpleWindow(disp, RootWindow(disp, screen),
                                 10, 10, width + 20, height+ 20, 1, 0x000000, 0xfffffff);

    gc = XCreateGC(disp, window, 0, NULL);
}

void PolyPlotter::plotPolygone(const Polygone& poly, const Color color)
{
    for(auto& line : poly.edges){
        plotLine(*line, color);
    }
    for(auto& point : poly.adj_points){
        plotPoint(*point, color);
    }
}

PolyPlotter::~PolyPlotter() {
    XFreeGC(disp, gc);
    XDestroyWindow(disp, window);
    XCloseDisplay(disp);
}

unsigned long get_color(const Color color) {
    switch(color) {
        case Color::red:
            return 0xff0000;
        case Color::green:
            return 0x00ff00;
        case Color::blue:
            return 0x0000ff;
        case Color::black:
            return 0x000000;
        default:
            return 0x000000;
    }
}

void PolyPlotter::plotLine(const Line& line, const Color color) {
    unsigned long col = get_color(color);

    lines.push_back({{line.b[0],line.b[1]}, {line.v[0],line.v[1]},col});
}

void PolyPlotter::plotLine(std::pair<double,double> X, std::pair<double,double> Y, const Color color)
{
    unsigned long col = get_color(color);
    finLines.push_back({X.first, X.second, Y.first, Y.second, col});
}

void PolyPlotter::plotPoint(const Point &point, const Color color)
{
    unsigned long col = get_color(color);
    points.push_back({{point.v[0],point.v[1]},col});
}

//uses the transform to update the coordinates of all lines
void PolyPlotter::transformMembers(){

    for(auto& line : finLines){
        trans.transformLine(line);
        if(line.x1 > width || line.x1 < 0 || line.x2 > width || line.x2 < 0 || line.y1 > height || line.y1 < 0 || line.y2 > height || line.y2 < 0){
            throw std::runtime_error("Line is outside of window");
        }
    }

    for(auto& point : points){
        trans.transformPoint(point);
        if(point.p.first > width || point.p.first < 0 || point.p.second > height || point.p.second < 0){
            throw std::runtime_error("Point is outside of window");
        }
    }

    //convert infinite lines to finite lines. This is done by transforming the line and finding intersections
    //with the window
    for(auto& line : lines){
        trans.transformLine(line);
        
        double t_x_min = 0;
        double t_x_max = 0;
        double t_y_min = 0;
        double t_y_max = 0;

        if(line.v.first != 0){
            t_x_min = -line.b.first / line.v.first;
            t_x_max = (width - line.b.first) / line.v.first;
        }
        else{
            t_x_min = -std::numeric_limits<double>::max();
            t_x_max = std::numeric_limits<double>::max();
        }

        if(line.v.second != 0){
            t_y_min = -line.b.second / line.v.second;
            t_y_max = (height - line.b.second) / line.v.second;
        }
        else{
            t_y_min = -std::numeric_limits<double>::max();
            t_y_max = std::numeric_limits<double>::max();
        }

        double t_min = std::max(t_x_min, t_y_min);
        double t_max = std::min(t_x_max, t_y_max);

        finiteLine finLine;
        finLine.x1 = line.b.first + t_min * line.v.first;
        finLine.y1 = line.b.second + t_min * line.v.second;
        finLine.x2 = line.b.first + t_max * line.v.first;
        finLine.y2 = line.b.second + t_max * line.v.second;
        finLine.col = line.col;

        finLines.push_back(finLine);
    }
}

void PolyPlotter::display() {
    Atom wmDeleteWindow = XInternAtom(disp, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(disp, window, &wmDeleteWindow, 1);
    XSelectInput(disp, window, ExposureMask | KeyPressMask | StructureNotifyMask);
    XMapWindow(disp, window);
    XFlush(disp);

    bool done = false;
    while (!done) {
        XEvent event;
        XNextEvent(disp, &event);

        switch (event.type) {
            case Expose:
                if (event.xexpose.count == 0) {
                    redraw();  // Call to a function that handles the redrawing
                }
                break;
            case ClientMessage:
                if ((unsigned long)event.xclient.data.l[0] == wmDeleteWindow) {
                    done = true;
                }
                break;
        }
    }
    points.clear();
    finLines.clear();
    lines.clear();

    XUnmapWindow(disp, window);
}

void PolyPlotter::drawText(int x, int y, const std::string &text) {
    
    XDrawString(disp, window, gc, x, y, text.c_str(), text.length());
}

void PolyPlotter::redraw() {
    XSetForeground(disp, gc, 0xffffff);
    XFillRectangle(disp, window, gc, 0, 0, width, height);
    updateTransform();
    transformMembers();

    int i = 0;

    for (auto& line : finLines) {
        XSetForeground(disp, gc, line.col);
        XDrawLine(disp, window, gc, line.x1, line.y1, line.x2, line.y2);
        int text_x = (line.x1 + line.x2) / 2 + 10; // midpoint of the line
        int text_y = (line.y1 + line.y2) / 2;

        std::string numberStr = std::to_string(++i);

        drawText(text_x, text_y, numberStr);
    }
    i=0;

    for (coloredPoint& point : points) {
        XSetForeground(disp, gc, point.col);
        // Calculate the top-left corner of the bounding box for the circle
        int topLeftX = point.p.first - (20 / 2);
        int topLeftY = point.p.second - (20 / 2);

        std::string numberStr = std::to_string(++i);

        // Draw a filled circle (arc)
        XFillArc(disp, window, gc, topLeftX, topLeftY, 20, 20, 0, 360 * 64);
        drawText(topLeftX - 10, topLeftY, numberStr);
    }
    

    XFlush(disp);
}


void transform::transformLine(finiteLine &line)
{
    line.x1 = line.x1 * scale.first + translate.first;
    line.y1 = line.y1 * scale.second + translate.second;
}

void transform::transformLine(infiniteLine &line)
{
    line.b.first = line.b.first * scale.first + translate.first;
    line.b.second = line.b.second * scale.second + translate.second;
    line.v.first *= scale.first;
    line.v.second *= scale.second;
}

void transform::transformPoint(coloredPoint &point)
{  
    point.p.first = point.p.first * scale.first + translate.first;
    point.p.second = point.p.second * scale.second + translate.second;
}
#endif