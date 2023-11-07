#pragma once

#include <iostream>
#include <algorithm>
#include <deque>
#include <algorithm>
#include <list>
#include <limits>

template<typename T>
class list : public std::list<T> {
public:
    using std::list<T>::list;

    #ifdef DEBUG
    void push_back(const T& value) {
        // If T is a pointer type, check if it's not null before insertion
        if constexpr (std::is_pointer_v<T>) {
            if (value) std::list<T>::push_back(value);
            else throw std::invalid_argument("Cannot push null pointer to list.");
        } else {
            std::list<T>::push_back(value);
        }
    }
    typename std::list<T>::iterator insert(typename std::list<T>::iterator pos, const T& value) {
        if constexpr (std::is_pointer_v<T>) {
            if (value) return std::list<T>::insert(pos, value);
            else throw std::invalid_argument("Cannot push null pointer to list.");
        } else {
            return std::list<T>::insert(pos, value);
        }
        return pos; // This is already an iterator, so no conversion is necessary.
    }
    #endif

    bool contains(const T& value) const {
        return std::find(this->begin(), this->end(), value) != this->end();
    }

    typename std::list<T>::iterator find(const T& value) {
        return std::find(this->begin(), this->end(), value);
    }

    typename std::list<T>::const_iterator find(const T& value) const {
        return std::find(this->cbegin(), this->cend(), value);
    }

    list& operator+=(const list& other) {
        this->insert(this->end(), other.begin(), other.end());
        return *this;
    }

    list& operator+=(const T& value) {
        this->push_back(value);
        return *this;
    }
};


template<typename T>
class deque : public std::deque<T> {
public:
    using std::deque<T>::deque; 

    #ifdef DEBUG
    void push_back(const T& value) {
        // If T is a pointer type, check if it's not null before insertion
        if constexpr (std::is_pointer_v<T>) {
            if (value) std::deque<T>::push_back(value);
            else throw std::invalid_argument("Cannot push null pointer to list.");
        } else {
            std::deque<T>::push_back(value);
        }
    }
    
    #endif

    bool contains(const T& value) const {
        return std::find(this->begin(), this->end(), value) != this->end();
    }

    bool contains_or(const deque<T>& other) const {
        return std::find_first_of(this->begin(), this->end(), other.begin(), other.end()) != this->end();
    }

    bool contains_and(const deque<T>& other) const {
        for (const T& item : other) {
            if (std::find(this->begin(), this->end(), item) == this->end()) {
                // If an item from 'other' is not found, return false
                return false;
            }
        }
        // If all items are found, return true
        return true;
    }


    deque& operator+=(const deque& other) {
        this->insert(this->end(), other.begin(), other.end());
        return *this;
    }

    deque& operator+=(const T& value) {
        this->push_back(value);
        return *this;
    }

    typename std::deque<T>::iterator find(const T& value) {
        return std::find(this->begin(), this->end(), value);
    }

    void push_back_unique(const T& value) {
        if (std::find(this->begin(), this->end(), value) == this->end()) {
            this->push_back(value);
        }
    }

    void remove(const T& value) {
        this->erase(std::remove(this->begin(), this->end(), value), this->end());
    }

};

template<typename Container, typename Function>
void iterate_circular(typename Container::iterator it_start, 
                      typename Container::iterator it_end,                        
                      Container& container,
                      Function func) {
    if (container.empty()) return;

    auto it = it_start;
    while (true) {
        func(*it);
        if (it == it_end) {
            break; // Stop if we have reached the end iterator.
        }        
        if (++it == container.end()) {
            it = container.begin(); // Wrap around to the beginning.
        }
    }
}


template <typename T>
int signum(T val) {return (T(0) < val) - (val < T(0));}

#include "geometry.h"

template<typename Func>
bool evaluates_to_zero(Func f, Polygone* poly){
    float min = std::numeric_limits<float>::min();
    float max = std::numeric_limits<float>::max();
    for (auto& p : poly->adj_points)
        {
            float val = f(p->v);
            if (val < min)
            {
                min = val;
            }
            if (val > max)
            {
                max = val;
            }
        }
        if (signum(max) == signum(min) or signum(max) == 0 or signum(min) == 0)
            return true;
    return false;
}

void construct_initial_poly(float** buffers,int32_t** shapes,float x_min, float x_max, float y_min, float y_max);

Polygone* find_starting_polygone(int i, Polygone* start);

void display_progress(int current, int total);

#include <unordered_set>

template<typename T>
deque<T> set_intersection(const deque<T>& deque1, const deque<T>& deque2) {
    deque<T> result;

    for (const auto& elem : deque1) {
        if (std::find(deque2.begin(), deque2.end(), elem) != deque2.end()) {
            result.push_back(elem);
        }
    }

    return result;
}

template <typename T>
std::unordered_set<T>& operator+=(std::unordered_set<T>& set1, const std::unordered_set<T>& set2) {
    set1.insert(set2.begin(), set2.end());  // Insert elements from set2 into set1
    return set1;
}