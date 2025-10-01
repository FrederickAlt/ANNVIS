#pragma once

#include <iostream>
#include <algorithm>
#include <deque>
#include <algorithm>
#include <list>
#include <limits>
#include <map>
#include <optional>
#include <initializer_list>

#ifndef PRECISION
#define PRECISION 0.0000000000000001
#endif

template<typename T>
class list : public std::list<T> {
public:
    using std::list<T>::list;

    #if DEBUG==2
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

    #if DEBUG==2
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

template<typename K, typename V>
class FuzzyMap : public std::map<K, V> {
        static_assert(std::is_pointer<V>::value, "V must be a pointer type.");
public:
    using std::map<K, V>::map; // Inheriting constructors
    using iterator=typename std::map<K, V>::iterator;

    V fuzzy_get(const K& target, const K& epsilon = PRECISION) {
        auto lower = this->lower_bound(target - epsilon);
        auto upper = this->lower_bound(target + epsilon);

        // If the lower bound is not equal to the upper bound, a match is found
        if (lower != upper) {
            return lower->second;
        }

        // If no match is found, return nullptr
        return nullptr;
    }

    //works as lower_bound but also returns elements that are slightly smaller than the key
    iterator fuzzy_lower_bound(K key){        
        auto lower = this->lower_bound(key - PRECISION);
        auto it = lower;
        if(*++it - key < key - *lower){
            return it;
        }
        return lower;
    }
};

template<typename Container, typename Function>
void iterate_circular(const typename Container::iterator it_start, 
                      const typename Container::iterator it_end,                        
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

bool evaluates_to_zero(Polygone* poly, int row);

void construct_initial_poly(double** buffers,int32_t** shapes,double x_min, double x_max, double y_min, double y_max);

void display_progress(int current, int total, int layer);

void print_header();

template<typename T>
bool isZero(T val){return val < PRECISION && val > -PRECISION;}