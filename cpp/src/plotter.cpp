#include "plotter.h"
#include <cmath>
#include <unordered_map>
#include "geometry.h"

LinePlotter::LinePlotter(unsigned int width, unsigned int height, const std::string& title)
    : window(sf::VideoMode(width, height), title) {
}

sf::Color LinePlotter::getColorFromString(const std::string& color) {
    static const std::unordered_map<std::string, sf::Color> colorMap = {
        {"black", sf::Color::Black},
        {"green", sf::Color::Green},
        {"red", sf::Color::Red},
        {"blue", sf::Color::Blue}
        // Add more colors as needed
    };

    auto it = colorMap.find(color);
    if (it != colorMap.end()) {
        return it->second;
    } else {
        return sf::Color::White; // Default color if not found
    }
}

void LinePlotter::plotLine(const Line& line, float t, const std::string& color) {
    const auto& v = line.v;
    const auto& b = line.b;

    sf::RectangleShape shape(sf::Vector2f(std::sqrt(v[0] * v[0] + v[1] * v[1]) * t, 1));
    shape.setPosition(b[0], b[1]);
    shape.setRotation(std::atan2(v[1], v[0]) * 180 / M_PI); // Rotation based on the vector v
    shape.setFillColor(getColorFromString(color)); // Set the line color

    lines.push_back(shape);
}

void LinePlotter::display() {
    window.clear(); // Clear the screen

    for (auto& shape : lines) {
        window.draw(shape);
    }

    window.display();

    while (window.isOpen()) {
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed)
                window.close();
        }
    }
}
