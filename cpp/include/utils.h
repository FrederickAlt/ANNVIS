#pragma once

template <typename T>
class DynamicArray {
public:
    DynamicArray();
    ~DynamicArray();

    void push_back(const T& value);
    void emplace_back(const T& args);
    void reserve(size_t new_capacity);
    size_t size() const;
    size_t capacity() const;
    T& operator[](size_t index);
    const T& operator[](size_t index) const;

private:
    void resizeAndReallocate();

private:
    T* data;
    size_t size;
    size_t capacity;
};
