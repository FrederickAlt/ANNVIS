#ifndef LINE_PLOTTER_H
#define LINE_PLOTTER_H

#include <SFML/Graphics.hpp>
#include <string>


struct Line;

class LinePlotter {
private:
    sf::RenderWindow window;
    std::vector<sf::RectangleShape> lines; // Store lines to be drawn
    sf::Color getColorFromString(const std::string& color); // Utility to convert string to sf::Color

public:
    LinePlotter(unsigned int width, unsigned int height, const std::string& title);
    void plotLine(const Line& line, float t, const std::string& color);
    void display();
};

#endif // LINE_PLOTTER_H
