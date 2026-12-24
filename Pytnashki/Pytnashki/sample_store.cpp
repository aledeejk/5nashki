#include "sample_store.h"
#include "board_engine.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {

    BoardKey makeShuffledLayout(std::mt19937_64& engine) {
        std::array<int, 16> cells{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        std::shuffle(cells.begin(), cells.end(), engine);

        BoardKey packed = 0;
        for (int tile : cells) {
            packed = (packed << 4) | static_cast<BoardKey>(tile);
        }
        return packed;
    }

    std::vector<std::pair<BoardKey, int>> dropReverseEdge(
        const std::vector<std::pair<BoardKey, int>>& edges, int last_dir) {
        if (last_dir < 0) return edges;

        const int forbidden = invertDir(last_dir);
        std::vector<std::pair<BoardKey, int>> kept;
        kept.reserve(edges.size());
        for (const auto& edge : edges) {
            if (edge.second != forbidden) kept.push_back(edge);
        }
        return kept.empty() ? edges : kept;
    }

    std::string trimCopy(const std::string& s) {
        const auto first = s.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return "";
        const auto last = s.find_last_not_of(" \t\r\n");
        return s.substr(first, last - first + 1);
    }

} // namespace

std::vector<SampleRecord> buildRandomSamples(int target_count, int depth_limit, int max_tries) {
    std::vector<SampleRecord> dataset;
    dataset.reserve(static_cast<size_t>(std::max(0, target_count)));
    std::unordered_set<BoardKey> seen;

    std::mt19937_64 engine(std::random_device{}());
    int tries = 0;
    int bad_parity = 0;
    int over_limit = 0;
    int collected = 0;

    while (static_cast<int>(dataset.size()) < target_count && tries < max_tries) {
        ++tries;
        const BoardKey layout = makeShuffledLayout(engine);

        if (!checkBoardSolvable(layout)) {
            ++bad_parity;
            continue;
        }
        if (seen.count(layout)) continue;
        if (estimateCost(layout) > depth_limit) {
            ++over_limit;
            continue;
        }

        const PathQueryResult query = solveAstarFirstStep(layout);
        if (query.cost < 0 || query.cost > depth_limit) {
            ++over_limit;
            continue;
        }

        seen.insert(layout);
        dataset.push_back(SampleRecord{ layout, query.cost, query.initial_dir });
        ++collected;

        if (dataset.size() % 500 == 0) {
            std::cerr << "  rand: " << dataset.size() << "/" << target_count
                << " (tries=" << tries
                << ", unsolvable=" << bad_parity
                << ", filtered=" << over_limit << ")\n";
        }
    }

    std::cerr << "rand finished: " << collected << " from " << tries << " tries\n";
    return dataset;
}

std::vector<SampleRecord> buildBfsSamples(int depth_limit, size_t cap) {
    std::unordered_map<BoardKey, int> levels;
    levels.reserve(3'000'000);

    std::queue<BoardKey> pending;
    std::vector<SampleRecord> dataset;

    levels.emplace(GOAL_BOARD, 0);
    pending.push(GOAL_BOARD);

    while (!pending.empty() && dataset.size() < cap) {
        const BoardKey current = pending.front();
        pending.pop();

        const int cur_level = levels.at(current);
        if (cur_level >= depth_limit) continue;

        for (const auto& [neighbor, dir] : expandBoardsWithDir(current)) {
            if (levels.find(neighbor) != levels.end()) continue;

            const int next_level = cur_level + 1;
            levels.emplace(neighbor, next_level);
            pending.push(neighbor);

            dataset.push_back(SampleRecord{ neighbor, next_level, invertDir(dir) });
        }

        if (levels.size() % 500'000 == 0) {
            std::cerr << "  bfs: seen=" << levels.size()
                << ", saved=" << dataset.size() << "\n";
        }
    }

    return dataset;
}

std::vector<SampleRecord> buildWalkSamples(int target_count, int min_len, int max_len, int max_tries) {
    std::vector<SampleRecord> dataset;
    dataset.reserve(static_cast<size_t>(std::max(0, target_count)));
    std::unordered_set<BoardKey> seen;

    std::mt19937_64 engine(std::random_device{}());
    std::uniform_int_distribution<int> path_len_dist(min_len, max_len + 5);

    int tries = 0;
    while (static_cast<int>(dataset.size()) < target_count && tries < max_tries) {
        ++tries;

        BoardKey board = GOAL_BOARD;
        int prev_dir = -1;
        const int walk_steps = path_len_dist(engine);

        for (int step = 0; step < walk_steps; ++step) {
            const auto edges = expandBoardsWithDir(board);
            const auto choices = dropReverseEdge(edges, prev_dir);
            const auto& selected = choices[engine() % choices.size()];
            board = selected.first;
            prev_dir = selected.second;
        }

        if (seen.count(board)) continue;

        const PathQueryResult query = solveAstarFirstStep(board);
        if (query.cost < min_len || query.cost > max_len) continue;

        seen.insert(board);
        dataset.push_back(SampleRecord{ board, query.cost, query.initial_dir });
        if (dataset.size() % 20 == 0) {
            std::cerr << "  walk: " << dataset.size() << "/" << target_count
                << " (depth=" << query.cost << ")\n";
        }
    }

    return dataset;
}

std::vector<SampleRecord> deduplicateSamples(const std::vector<SampleRecord>& records) {
    std::vector<SampleRecord> out;
    out.reserve(records.size());
    std::unordered_set<BoardKey> seen;
    seen.reserve(records.size() * 2 + 1);

    for (const auto& rec : records) {
        if (!checkBoardSolvable(rec.board)) continue;
        if (seen.insert(rec.board).second) {
            out.push_back(rec);
        }
    }
    return out;
}

DatasetSplit splitSamples(const std::vector<SampleRecord>& records,
    double train_ratio,
    double val_ratio,
    unsigned seed) {
    auto unique = deduplicateSamples(records);
    std::mt19937_64 rng(seed);
    std::shuffle(unique.begin(), unique.end(), rng);

    const size_t n = unique.size();
    const size_t train_n = static_cast<size_t>(static_cast<double>(n) * train_ratio);
    const size_t val_n = static_cast<size_t>(static_cast<double>(n) * val_ratio);

    DatasetSplit split;
    split.train.assign(unique.begin(), unique.begin() + train_n);
    split.val.assign(unique.begin() + train_n, unique.begin() + std::min(n, train_n + val_n));
    split.test.assign(unique.begin() + std::min(n, train_n + val_n), unique.end());
    return split;
}

void writeSamplesCsv(const std::string& file_path, const std::vector<SampleRecord>& records) {
    std::ofstream stream(file_path);
    if (!stream) {
        throw std::runtime_error("Cannot open file for writing: " + file_path);
    }

    stream << "board,steps,action\n";
    for (const auto& item : records) {
        stream << encodeHexBoard(item.board) << ','
            << item.optimal_len << ','
            << item.best_dir << '\n';
    }
}

std::vector<SampleRecord> readSamplesCsv(const std::string& file_path) {
    std::vector<SampleRecord> records;
    std::ifstream stream(file_path);
    if (!stream) {
        throw std::runtime_error("Cannot open file for reading: " + file_path);
    }

    std::string line;
    std::getline(stream, line); // заголовок

    while (std::getline(stream, line)) {
        line = trimCopy(line);
        if (line.empty()) continue;

        std::stringstream row(line);
        std::string board_hex, len_str, dir_str;
        std::getline(row, board_hex, ',');
        std::getline(row, len_str, ',');
        std::getline(row, dir_str, ',');

        const BoardKey board = decodeHexBoard(trimCopy(board_hex));
        if (!checkBoardSolvable(board)) continue; // по условию задания подаём только решаемые позиции

        records.push_back(SampleRecord{
            board,
            std::stoi(trimCopy(len_str)),
            std::stoi(trimCopy(dir_str))
            });
    }

    return records;
}