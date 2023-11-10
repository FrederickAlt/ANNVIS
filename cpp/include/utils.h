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

// template <typename K, typename V>
// struct Node {
//     K key;
//     V value;
//     Node* left;
//     Node* right;

//     Node(K key, V value) : key(key), value(value), left(nullptr), right(nullptr) {}
// };

// template <typename K, typename V>
// class FuzzyMap2{
//     private:
//     Node root;
//     std::deque<Node> nodes;

//     bool fuzzy_equals(K key1, K key2, K epsilon = PRECISION){
//         return key1 - epsilon < key2 && key1 + epsilon > key2;
//     }

//     bool fuzzy_less(K key1, K key2, K epsilon = PRECISION){
//         return key1 + epsilon < key2;
//     }

//     bool fuzzy_greater(K key1, K key2, K epsilon = PRECISION){
//         return key1 - epsilon > key2;
//     }

//     void fuzzy_accum_childs(K key, Node& cur, std::Vector<V>& result, epsilon = PRECISION){
//         if(cur.left != nullptr){            
//             if(fuzzy_less(cur.left->key, key, epsilon)){
//                 Node& left_node = *cur.left;
//                 //if the left is smaller go right to increase the key
//                 //until it is again equal or we end at null
//                 do{
//                     if(left_node.right != nullptr)
//                         left_node = left_node.right;
//                     else
//                         break;
//                 }while(fuzzy_less(left_node->key, key, epsilon));
                
//                 //if we found a node to the right that was again equal we proceed with that node
//                 if(left_node != nullptr){
//                     result.push_back(left_node->value);
//                     fuzzy_accum_childs(key, left_node, result, epsilon);
//                 }                
//             }
//             else if(fuzzy_equals(cur.left->key, key, epsilon)){
//                 result.push_back(cur.left->value);
//                 fuzzy_accum_childs(key, cur.left, result, epsilon);
//             }
//         }
//         if(cur.right != nullptr){
//             if(fuzzy_greater(cur.right->key, key, epsilon)){
//                 Node& right_node = *cur.right;
//                 //if the right is bigger go left to decrease the key
//                 //until it is again equal or we end at null
//                 do{
//                     if(right_node.left != nullptr)
//                         right_node = right_node.left;
//                     else
//                         break;
//                 }while(fuzzy_greater(right_node->key, key, epsilon));
                
//                 //if we found a node to the left that was again equal we proceed with that node
//                 if(right_node != nullptr){
//                     result.push_back(right_node->value);
//                     fuzzy_accum_childs(key, right_node, result, epsilon);
//                 }                
//             }
//             else if(fuzzy_equals(cur.right->key, key, epsilon)){
//                 result.push_back(cur.right->value);
//                 fuzzy_accum_childs(key, cur.right, result, epsilon);
//             }
//         }        
//     }

//     public:

//     void insert(Key key, V value){
//         Node& cur = root;

//         while(true){
//             if(cur.key < key){
//                 if(cur.right == nullptr){                    
//                     deque.emplace_back(key,value);
//                     cur.right = &deque.back();
//                     return;
//                 }
//                 cur = cur.right;
//             }
//             else if(cur.key > key){
//                 if(cur.left == nullptr){
//                     deque.emplace_back(key,value);
//                     cur.left = &deque.back();
//                     return;
//                 }
//                 cur = cur.left;
//             }
//             else{
//                 cur.value = value;
//                 return;
//             }
//         }
//     }

//     void fuzzy_instert(Key key, V value, Key epsilon = PRECISION){
//         Node& cur = root;

//         while(true){
//             if(fuzzy_less(cur.key, key, epsilon)){
//                 if(cur.right == nullptr){                    
//                     deque.emplace_back(key,value);
//                     cur.right = &deque.back();
//                     return;
//                 }
//                 cur = cur.right;
//             }
//             else if(fuzzy_greater(cur.key, key, epsilon)){
//                 if(cur.left == nullptr){
//                     deque.emplace_back(key,value);
//                     cur.left = &deque.back();
//                     return;
//                 }
//                 cur = cur.left;
//             }
//             else{
//                 cur.value = value;
//                 return;
//             }
//         }
//     }

//     std::vector<V> fuzzy_get(K key, epsilon = PRECISION){
//         std::vector<V> result;
//         Node& cur = root;

//         while(true){
//             if(fuzzy_less(cur.key, key, epsilon)){
//                 if(cur.right == nullptr){
//                     return result;
//                 }
//                 cur = cur.right;
//             }
//             else if(fuzzy_greater(cur.key, key, epsilon)){
//                 if(cur.left == nullptr){
//                     return result;
//                 }
//                 cur = cur.left;
//             }
//             else{
//                 result.push_back(cur.value);
//                 fuzzy_accum_childs(key, cur, result, epsilon);
//                 return result;
//             }
//         }
//     }
    
//     V& operator[](K key){
//         Node& cur = root;

//         while(true){
//             if(cur.key < key){
//                 if(cur.right == nullptr){                    
//                     deque.emplace_back(key,value);
//                     cur.right = &deque.back();
//                     return cur.right->value;
//                 }
//                 cur = cur.right;
//             }
//             else if(cur.key > key){
//                 if(cur.left == nullptr){
//                     deque.emplace_back(key,value);
//                     cur.left = &deque.back();
//                     return cur.left->value;
//                 }
//                 cur = cur.left;
//             }
//             else{
//                 return cur.value;
//             }
//         }
//     }
// };