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

    void resize(size_t new_capacity) {
        std::unique_ptr<T[]> new_data(new T[new_capacity]);
        for (size_t i = 0; i < size; ++i) {
            new_data[i] = std::move(data[i]);
        }
        capacity = new_capacity;
        data = std::move(new_data);
    }

public:
    DynamicArray() : capacity(1), size(0), data(new T[capacity]) {}

    template <typename... Args>
    DynamicArray(Args... args) : data(nullptr), size(0), capacity(sizeof...(Args)) {
        static_assert(std::conjunction_v<std::is_same<T, Args>...>, "All argument types must match DynamicArray type.");

        data = new T[capacity];
        size = capacity;

        size_t index = 0;
        ((data[index++] = args), ...);
    }

    T* begin() {
        return data.get();
    }

    T* end() {
        return data.get() + size;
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

    void reserve(size_t new_capacity) {
        if (new_capacity > capacity) {
            resize(new_capacity);
        }
    }

    void push_back(const T& value) {
        if (size == capacity) {
            resize(capacity * 2);
        }
        data[size++] = value;
    }

    void push_back(T&& value) {
        if (size == capacity) {
            resize(capacity * 2);
        }
        data[size++] = std::move(value);
    }

    template<typename... Args>
    void emplace_back(Args&&... args) {
        if (size == capacity) {
            resize(capacity * 2);
        }
        new (&data[size++]) T(std::forward<Args>(args)...);
    }
    
    T& back() {
        return data[size - 1];
    }

    T& operator[](size_t index) {
        if (index >= size) {
            throw std::out_of_range("Index out of range");
        }
        return data[index];
    }

    const T& operator[](size_t index) const {
        if (index >= size) {
            throw std::out_of_range("Index out of range");
        }
        return data[index];
    }

    bool contains(const T& value) const {
        return std::find(begin(), end(), value) != end();
    }

};

template <typename T>
int signum(T val) {
    return (T(0) < val) - (val < T(0));
}

void construct_initial_poly(float** buffers,int32_t** shapes,float x_min, float x_max, float y_min, float y_max);

Polygone* find_starting_polygone(int i);

void display_progress(int current, int total);