#ifndef LINE_PLOTTER_H
#define LINE_PLOTTER_H

#include <SFML/Graphics.hpp>
#include <string>


struct Line;
struct Point;

class LinePlotter {
private:
    sf::RenderWindow window;
    std::vector<sf::RectangleShape> lines; // Store lines to be drawn
    std::vector<sf::CircleShape> points;
    sf::Color getColorFromString(const std::string& color); // Utility to convert string to sf::Color

public:
    LinePlotter(unsigned int width, unsigned int height, const std::string& title);
    void plotLine(const Line& line, float t, const std::string& color);
    void plotPoint(const Point& point);
    void display();
};

#endif // LINE_PLOTTER_H
