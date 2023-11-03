#include "plotter.h"
#include <cmath>
#include <unordered_map>
#include "geometry.h"

LinePlotter::LinePlotter(unsigned int width, unsigned int height, const std::string& title)
    : window(sf::VideoMode(width, height), title) {   

    sf::View view(sf::Vector2f(0.f, 0.f), sf::Vector2f(12.f, 12.f));
    view.setCenter(0.f, 0.f); // Center at (0, 0)    
    window.setView(view);
     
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
    
    sf::RectangleShape shape(sf::Vector2f(std::sqrt(v[0] * v[0] + v[1] * v[1]) * t, .3));    
    shape.setPosition(b[0], b[1]);
    shape.setRotation(std::atan2(v[1], v[0]) * 180 / M_PI); // Rotation based on the vector v
    shape.setFillColor(getColorFromString(color)); // Set the line color

    lines.push_back(shape);
}

void LinePlotter::plotPoint(const Point& point) {
    const auto& v = point.v;

    sf::CircleShape shape(1);
    shape.setPosition(v[0] - 1, v[1] - 1); // Center the point
    shape.setFillColor(getColorFromString("black"));

    points.push_back(shape);
}


void LinePlotter::display() {
    // First, find the bounds of all lines
    float minX = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float minY = minX;
    float maxY = maxX;

    for (const auto& shape : lines) {
        auto bounds = shape.getGlobalBounds();
        minX = std::min(minX, bounds.left);
        maxX = std::max(maxX, bounds.left + bounds.width);
        minY = std::min(minY, bounds.top);
        maxY = std::max(maxY, bounds.top + bounds.height);
    }

    // Now, set the view to encompass all our lines
    sf::View view;
    view.setCenter((minX + maxX) / 2, (minY + maxY) / 2);
    view.setSize(maxX - minX, maxY - minY);

    // Apply a margin if desired
    float margin = 50.f; // This is an arbitrary margin value
    view.setSize(view.getSize().x + margin, view.getSize().y + margin);
    view.setSize(view.getSize().x, -view.getSize().y);

    // Set the view to the window before drawing
    window.setView(view);

    // Clear the window with white color
    window.clear(sf::Color::White);

    // Draw all lines
    for (auto& shape : lines) {
        window.draw(shape);
    }

    // Draw all points
    for (const auto& point : points) {
        window.draw(point);
    }

    // Display everything we have drawn
    window.display();

    // Handle window events
    while (window.isOpen()) {
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed)
                window.close();
        }
    }
}
