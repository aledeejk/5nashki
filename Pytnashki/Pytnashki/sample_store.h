#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using BoardKey = uint64_t;

struct SampleRecord {
    BoardKey board = 0;
    int optimal_len = -1;
    int best_dir = -1;
};

struct DatasetSplit {
    std::vector<SampleRecord> train;
    std::vector<SampleRecord> val;
    std::vector<SampleRecord> test;
};

std::vector<SampleRecord> buildRandomSamples(int target_count, int depth_limit, int max_tries);
std::vector<SampleRecord> buildBfsSamples(int depth_limit, size_t cap = static_cast<size_t>(-1));
std::vector<SampleRecord> buildWalkSamples(int target_count, int min_len, int max_len, int max_tries);

std::vector<SampleRecord> deduplicateSamples(const std::vector<SampleRecord>& records);
DatasetSplit splitSamples(const std::vector<SampleRecord>& records,
    double train_ratio = 0.7,
    double val_ratio = 0.15,
    unsigned seed = 42);

void writeSamplesCsv(const std::string& file_path, const std::vector<SampleRecord>& records);
std::vector<SampleRecord> readSamplesCsv(const std::string& file_path);