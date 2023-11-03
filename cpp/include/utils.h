#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <limits>
#include <algorithm>

template<typename T>
class DynamicStack {
protected:    
    size_t capacity;
    size_t size;
    std::unique_ptr<T[]> data;

    void reallocate(size_t new_capacity) {
        std::unique_ptr<T[]> new_data(new T[new_capacity]);
        for (size_t i = 0; i < size; ++i) {
            new_data[i] = std::move(data[i]);
        }
        data = std::move(new_data);
        capacity = new_capacity;
    }


public:

    using reference = T&;
    using value_type = T;    
    using pointer = T*;

    DynamicStack() : capacity(1), size(0), data(new T[capacity]) {}

    DynamicStack(size_t capacity) : capacity(capacity), size(0), data(new T[capacity]) {}

    DynamicStack(std::initializer_list<T> il) : capacity(il.size()),size(il.size()),data(new T[il.size()]) {
        std::copy(il.begin(), il.end(), data.get());
    }

    DynamicStack(const DynamicStack&) = delete;
    DynamicStack& operator=(const DynamicStack&) = delete;
    DynamicStack(DynamicStack&&) = default;
    DynamicStack& operator=(DynamicStack&&) = default;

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
        new (data.get()+size++) T(std::forward<Args>(args)...);
    }
    
    T& back() {
        return data[size - 1];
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
        return std::find(cbegin(), cend(), value) != cend();
    }

    void clear() {
        size = 0;
    }
};

template<typename T>
class DynamicArray : public DynamicStack<T> {    
    protected:
    using DynamicStack<T>::size;
    using DynamicStack<T>::capacity;
    using DynamicStack<T>::data;
    using DynamicStack<T>::reallocate;
    
    public:
    using DynamicStack<T>::DynamicStack;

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
};

template<typename T>
class RelativePtr {
private:
    DynamicStack<T>* container;  // Pointer to the container
    std::size_t index;     // Index within the container

public:
    RelativePtr() : index(0), container(nullptr) {}
    // Constructor: stores a reference to the container and the index
    RelativePtr(DynamicStack<T>& cont, std::size_t idx)
        : container(&cont), index(idx) {}

    // Convert to actual reference
    T& get() const {
        return (*container)[index];
    }

    // Overload operator-> to provide pointer-like access
    T* operator->() const {
        return &this->get();
    }

    // Overload operator* to provide dereference operator
    T& operator*() const {
        return this->get();
    }

    // Provide a way to check if the pointer is valid
    bool isValid() const {
        return container != nullptr && index < container->get_size();
    }

    bool operator==(const RelativePtr& other) const {
        return this->index == other.getOffset();
    }

    bool operator!=(const RelativePtr& other) const {
        return !(*this == other);
    }

    std::uintptr_t getOffset() const {return index;}
};

//make the relative pointer hashable so that we can use unordered sets without explicitly providing hash functions
//at initialization
namespace std {
    template<typename Container>
    struct hash<RelativePtr<Container>> {
        size_t operator()(const RelativePtr<Container>& ptr) const noexcept {
            // Hash the private offset using the public getter.
            return std::hash<size_t>()(ptr.getOffset());
        }
    };
}

#include "geometry.h"

template <typename T>
int signum(T val) {return (T(0) < val) - (val < T(0));}

template<typename Func>
bool evaluates_to_zero(Func f, RelativePtr<Polygone> poly){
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

template <typename Container, typename Iter, typename Func>
void circularIterate(Container& container, Iter it1, Iter it2, Func func) {
    auto it = it1;
    do {
        func(*it);
        if (++it == container.end()) {
            it = container.begin();
        }
    } while (it != std::next(it2));
}

void construct_initial_poly(float** buffers,int32_t** shapes,float x_min, float x_max, float y_min, float y_max);

RelativePtr<Polygone> find_starting_polygone(int i, RelativePtr<Polygone> start);

void display_progress(int current, int total);

#include <unordered_set>

template<typename T>
std::unordered_set<RelativePtr<T>> set_intersection(
    const std::unordered_set<RelativePtr<T>>& set1,
    const std::unordered_set<RelativePtr<T>>& set2) {
    
    std::unordered_set<RelativePtr<T>> result;

    // Iterate over the smaller set to minimize the number of lookups
    if (set1.size() < set2.size()) {
        for (const auto& elem : set1) {
            if (set2.find(elem) != set2.end()) {
                result.insert(elem);
            }
        }
    } else {
        for (const auto& elem : set2) {
            if (set1.find(elem) != set1.end()) {
                result.insert(elem);
            }
        }
    }

    return result;
}

template <typename T>
std::unordered_set<T>& operator+=(std::unordered_set<T>& set1, const std::unordered_set<T>& set2) {
    set1.insert(set2.begin(), set2.end());  // Insert elements from set2 into set1
    return set1;
}