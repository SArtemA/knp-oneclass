#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Detector
{
    std::string kind, model_hash;
    size_t features{}, cols{}, steps{}, batch_limit{};
    double offset{}, threshold{};
    bool median{};
    std::vector<double> center, scale, width;
    std::vector<int16_t> weights;
    std::vector<uint16_t> levels;
};
Detector read_detector(const std::string &path);
size_t checked_batch(const Detector &, const std::string &, const std::string &);
