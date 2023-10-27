#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include "geometry.h"

template<typename T>
class DynamicArray {
private:
    std::unique_ptr<T[]> data;
    size_t capacity;
    size_t size;

    void reallocate(size_t new_capacity) {
        std::unique_ptr<T[]> new_data(new T[new_capacity]);
        for (size_t i = 0; i < size; ++i) {
            new_data[i] = std::move(data[i]);
        }
        data = std::move(new_data);
        capacity = new_capacity;
    }


public:
    DynamicArray() : capacity(1), size(0), data(new T[capacity]) {}

    DynamicArray(size_t capacity) : capacity(size), size(0), data(new T[capacity]) {}

    DynamicArray(std::initializer_list<T> il) : data(new T[il.size()]), size(il.size()), capacity(il.size()) {
        std::copy(il.begin(), il.end(), data.get());
    }

    T* begin() {
        return data.get();
    }

    T* end() {
        return data.get() + size;
    }

    bool push_back_unique(const T& value) {
        // Check if the value already exists in the DynamicArray
        auto it = std::find(data.get(), data.get() + size, value);
        
        // If value is not found, push it to the back
        if (it == data.get() + size) {
            push_back(value);
            return true;
        }
        return false;
    }


    const T* begin() const {
        return data.get();
    }

    const T* end() const {
        return data.get() + size;
    }

    const T* cbegin() const {
        return data.get();
    }

    const T* cend() const {
        return data.get() + size;
    }


    size_t get_size() const {
        return size;
    }

    size_t get_capacity() const {
        return capacity;
    }

    void insert_between_adjacent_elem(const T& val, const std::pair<T, T>& adjacent_values) {
        // Find the iterator of the first value in the DynamicArray
        auto it1 = std::find(data.get(), data.get() + size, adjacent_values.first);

        if (it1 != data.get() && *(it1 - 1) == adjacent_values.second) { // Check if previous element matches the second value
            // Insert 'val' between the elements
            size_t index = it1 - data.get();
            insert(index, val);
        }
        else if (it1 + 1 != data.get() + size && *(it1 + 1) == adjacent_values.second) { // Check if next element matches the second value
            // Insert 'val' between the elements
            size_t index = (it1 - data.get()) + 1;
            insert(index, val);
        }
        else {
            #ifdef DEBUG
            throw std::runtime_error("Provided elements are not adjacent in DynamicArray.");
            #endif
            return;
        }
    }

    T* find(const T& value) {
        // Use std::find to locate the value in the DynamicArray
        auto it = std::find(data.get(), data.get() + size, value);
        
        // If value is found, return the iterator, otherwise return the "end" iterator
        return (it != data.get() + size) ? it : data.get() + size;
    }


    void reserve(size_t new_capacity) {
        if (new_capacity > capacity) {
            reallocate(new_capacity);
        }
    }

    void push_back(const T& value) {
        if (size == capacity) {
            reallocate(capacity * 2);
        }
        data[size++] = value;
    }

    void push_back(T&& value) {
        if (size == capacity) {
            reallocate(capacity * 2);
        }
        data[size++] = std::move(value);
    }

    template<typename... Args>
    void emplace_back(Args&&... args) {
        if (size == capacity) {
            reallocate(capacity * 2);
        }
        new (&data[size++]) T(std::forward<Args>(args)...);
    }
    
    T& back() {
        return data[size - 1];
    }

    void insert(size_t index, const T& value) {
        #ifdef DEBUG
        if (index > size) {
            throw std::out_of_range("Index out of range");
        }
        #endif
        if (size == capacity) {
            reallocate(capacity * 2);
        }
        for (size_t i = size; i > index; --i) {
            data[i] = std::move(data[i - 1]);
        }
        data[index] = value;
        ++size;
    }

    void insert(size_t index, T&& value) {
        #ifdef DEBUG
        if (index > size) {
            throw std::out_of_range("Index out of range");
        }
        #endif
        if (size == capacity) {
            reallocate(capacity * 2);
        }
        for (size_t i = size; i > index; --i) {
            data[i] = std::move(data[i - 1]);
        }
        data[index] = std::move(value);
        ++size;
    }

    template<typename... Args>
    void emplace(size_t index, Args&&... args) {
        #ifdef DEBUG
        if (index > size) {
            throw std::out_of_range("Index out of range");
        }
        #endif
        if (size == capacity) {
            reallocate(capacity * 2);
        }
        for (size_t i = size; i > index; --i) {
            data[i] = std::move(data[i - 1]);
        }
        new (&data[index]) T(std::forward<Args>(args)...);
        ++size;
    }


    T& operator[](size_t index) {
        #ifdef DEBUG
        if (index >= size) {
            throw std::out_of_range("Index out of range");
        }
        #endif
        return data[index];
    }

    const T& operator[](size_t index) const {
        #ifdef DEBUG
        if (index >= size) {
            throw std::out_of_range("Index out of range");
        }
        #endif
        return data[index];
    }

    bool contains(const T& value) const {
        return std::find(begin(), end(), value) != end();
    }

    void clear() {
        size = 0;
    }
};

template<typename Func>
bool evaluates_to_zero(Func f, Polygone* ppoly);

template <typename T>
int signum(T val) {return (T(0) < val) - (val < T(0));}

void construct_initial_poly(float** buffers,int32_t** shapes,float x_min, float x_max, float y_min, float y_max);

Polygone* find_starting_polygone(int i, Polygone* start);

void display_progress(int current, int total);

#include <unordered_set>

template <typename T>
std::unordered_set<T> set_intersection(const std::unordered_set<T>& set1, const std::unordered_set<T>& set2);

template <typename T>
std::unordered_set<T>& operator+=(std::unordered_set<T>& set1, const std::unordered_set<T>& set2);

template <typename Container, typename Iter, typename Func>
void circularIterate(const Container& container, Iter it1, Iter it2, Func func);