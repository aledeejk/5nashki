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

// Генерация случайных позиций с отсевом по разрешимости, эвристике и точным A*.
std::vector<SampleRecord> buildRandomSamples(int target_count, int depth_limit, int max_tries);

// Обратный обход в ширину от целевой позиции с точными глубинами и действиями.
std::vector<SampleRecord> buildBfsSamples(int depth_limit,
    size_t cap = static_cast<size_t>(-1));

// Случайные блуждания от цели без мгновенного отката с разметкой через A*.
std::vector<SampleRecord> buildWalkSamples(int target_count,
    int min_len,
    int max_len,
    int max_tries);

void                      writeSamplesCsv(const std::string& file_path,
    const std::vector<SampleRecord>& records);
std::vector<SampleRecord> readSamplesCsv(const std::string& file_path);