#pragma once

#include <vector>
#include <string>
#include <iostream>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <stdexcept>

class Vector {
private:
    std::vector<float> data_;
    std::string id_;

public:
    Vector() = default;
    Vector(size_t dimension);
    Vector(const std::vector<float>& data, const std::string& id);
    Vector(std::vector<float>&& data, std::string&& id);

    // Operations
    float dot(const Vector& other) const;
    float cosine_similarity(const Vector& other) const;
    float euclidean_distance(const Vector& other) const;
    void normalize();

    // Accessors
    size_t dimension() const { return data_.size(); }
    const std::string& id() const { return id_; }
    const float* data() const { return data_.data(); }
    const std::vector<float>& raw_data() const { return data_; }

    // Serialization
    void serialize(std::ostream& out) const;
    static Vector deserialize(std::istream& in);
};
