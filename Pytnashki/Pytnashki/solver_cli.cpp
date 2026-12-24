#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "board_engine.h"
#include "move_network.h"
#include "sample_store.h"

namespace {

    constexpr int kSolverTimeoutMs = 120'000;

    struct RunMetrics {
        int moves = -1;
        double duration_ms = 0.0;
        bool ok = false;
        bool expired = false;
    };

    const char* dirName(int d) {
        switch (d) {
        case 0: return "U";
        case 1: return "D";
        case 2: return "L";
        case 3: return "R";
        default: return "?";
        }
    }

    template <typename Fn>
    RunMetrics executeTimed(const std::string& hex_state, Fn solver_fn) {
        RunMetrics out;
        const BoardKey start = decodeHexBoard(hex_state);
        if (!checkBoardSolvable(start)) return out;

        auto job = [start, solver_fn]() -> std::pair<int, double> {
            const auto t_start = std::chrono::steady_clock::now();
            const int moves = solver_fn(start);
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            return { moves, ms };
            };

        auto task = std::make_shared<std::packaged_task<std::pair<int, double>()>>(job);
        auto future = task->get_future();
        std::thread worker([task]() { (*task)(); });

        if (future.wait_for(std::chrono::milliseconds(kSolverTimeoutMs)) == std::future_status::ready) {
            const auto [moves, ms] = future.get();
            out.moves = moves;
            out.duration_ms = ms;
            out.ok = (moves >= 0);
            worker.join();
        }
        else {
            worker.detach();
            out.expired = true;
        }
        return out;
    }

    void printBorderLine() {
        std::cout << '+' << std::string(4, '-')
            << '+' << std::string(18, '-')
            << '+' << std::string(10, '-')
            << '+' << std::string(13, '-')
            << '+' << std::string(13, '-')
            << '+' << std::string(13, '-')
            << '+' << std::string(13, '-')
            << '+' << '\n';
    }

    void printTableHead() {
        printBorderLine();
        std::cout << '|' << std::setw(4) << " # "
            << '|' << std::setw(18) << " State "
            << '|' << std::setw(10) << " Optimal "
            << '|' << std::setw(13) << " IDS "
            << '|' << std::setw(13) << " A* "
            << '|' << std::setw(13) << " IDA* "
            << '|' << std::setw(13) << " Best "
            << '|' << '\n';
        printBorderLine();
    }

    void printTableEntry(int row_idx,
        const std::string& hex_state,
        int optimal_len,
        const RunMetrics& ids_m,
        const RunMetrics& astar_m,
        const RunMetrics& ida_m) {
        auto formatMetric = [](const RunMetrics& m) -> std::string {
            if (m.expired) return " > 2m";
            if (!m.ok) return " - ";
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d / %.0fms", m.moves, m.duration_ms);
            return buf;
            };

        const char* winner = "-";
        double best_time = 1e18;
        if (ids_m.ok && !ids_m.expired && ids_m.duration_ms < best_time) {
            best_time = ids_m.duration_ms;
            winner = "IDS";
        }
        if (astar_m.ok && !astar_m.expired && astar_m.duration_ms < best_time) {
            best_time = astar_m.duration_ms;
            winner = "A*";
        }
        if (ida_m.ok && !ida_m.expired && ida_m.duration_ms < best_time) {
            best_time = ida_m.duration_ms;
            winner = "IDA*";
        }

        std::cout << '|' << std::setw(4) << row_idx
            << '|' << std::setw(18) << hex_state
            << '|' << std::setw(10) << optimal_len
            << '|' << std::setw(13) << formatMetric(ids_m)
            << '|' << std::setw(13) << formatMetric(astar_m)
            << '|' << std::setw(13) << formatMetric(ida_m)
            << '|' << std::setw(13) << winner
            << '|' << '\n';
    }

    int runWalkGenerator(int target_rows, int depth_min, int depth_max, const std::string& csv_out) {
        const auto samples = buildWalkSamples(target_rows, depth_min, depth_max, target_rows * 150);
        writeSamplesCsv(csv_out, samples);
        std::cerr << "Saved " << samples.size() << " unique rows to " << csv_out << "\n";
        return (static_cast<int>(samples.size()) == target_rows) ? 0 : 2;
    }

    int runCsvAudit(const std::string& csv_path) {
        const auto rows = readSamplesCsv(csv_path);
        int total = static_cast<int>(rows.size()), wrong_cost = 0, wrong_dir = 0;

        for (const auto& rec : rows) {
            BoardKey next_board = rec.board;
            for (const auto& [nb, d] : expandBoardsWithDir(rec.board)) {
                if (d == rec.best_dir) {
                    next_board = nb;
                    break;
                }
            }
            if (next_board == rec.board) {
                ++wrong_dir;
                continue;
            }
            const auto next_sol = solveAstarFirstStep(next_board);
            if (next_sol.cost != rec.optimal_len - 1) {
                const auto cur_sol = solveAstarFirstStep(rec.board);
                if (cur_sol.cost != rec.optimal_len) ++wrong_cost;
                else ++wrong_dir;
            }
        }

        std::cerr << "Audited " << total << " solvable rows:\n"
            << "  wrong cost : " << wrong_cost << "\n"
            << "  wrong dir  : " << wrong_dir << "\n";
        return (wrong_cost + wrong_dir == 0) ? 0 : 1;
    }

    std::vector<int> parseHiddenSizes(const std::string& spec) {
        std::vector<int> sizes;
        std::stringstream stream(spec);
        std::string token;
        while (std::getline(stream, token, ',')) {
            if (!token.empty()) sizes.push_back(std::stoi(token));
        }
        return sizes;
    }

    void runDepthReport(const ActionClassifier& model,
        const std::vector<SampleRecord>& rows,
        int step_limit) {
        struct Bucket {
            const char* label;
            int lo, hi;
            size_t total = 0, hits = 0, solved = 0;
            uint64_t sum_steps = 0, sum_opt = 0;
        };

        std::array<Bucket, 5> buckets{ {
            {"1-5",   1, 5},
            {"6-10",  6, 10},
            {"11-15", 11, 15},
            {"16-20", 16, 20},
            {"21+",   21, 9999},
        } };

        for (const auto& row : rows) {
            Bucket* b = &buckets.back();
            for (auto& cand : buckets) {
                if (row.optimal_len >= cand.lo && row.optimal_len <= cand.hi) {
                    b = &cand;
                    break;
                }
            }
            ++b->total;

            std::array<bool, 4> legal{ false, false, false, false };
            for (const auto& [_, dir] : expandBoardsWithDir(row.board)) {
                if (dir >= 0 && dir < 4) legal[static_cast<size_t>(dir)] = true;
            }
            if (model.pickAction(row.board, legal) == row.best_dir) ++b->hits;

            BoardKey cur = row.board;
            BoardKey prev = ~0ULL;
            int steps = 0;
            while (cur != GOAL_BOARD && steps < step_limit) {
                std::array<bool, 4> mask{ false, false, false, false };
                std::array<BoardKey, 4> next_boards{};
                for (const auto& [nb, dir] : expandBoardsWithDir(cur)) {
                    mask[static_cast<size_t>(dir)] = true;
                    next_boards[static_cast<size_t>(dir)] = nb;
                }
                const int action = model.pickAction(cur, mask);
                if (action < 0 || next_boards[static_cast<size_t>(action)] == prev) break;
                prev = cur;
                cur = next_boards[static_cast<size_t>(action)];
                ++steps;
            }
            if (cur == GOAL_BOARD) {
                ++b->solved;
                b->sum_steps += static_cast<uint64_t>(steps);
                b->sum_opt += static_cast<uint64_t>(std::max(1, row.optimal_len));
            }
        }

        std::cout << "arch=" << model.architectureSummary() << "\n";
        std::cout << "depth_bucket  n     move_acc  solved_rate  step_ratio\n";
        for (const auto& b : buckets) {
            if (b.total == 0) continue;
            const double n = static_cast<double>(b.total);
            const double ratio = (b.solved > 0 && b.sum_opt > 0)
                ? static_cast<double>(b.sum_steps) / static_cast<double>(b.sum_opt)
                : 0.0;
            std::cout << std::setw(12) << b.label << "  "
                << std::setw(4) << b.total << "  "
                << std::setw(8) << std::fixed << std::setprecision(3) << (static_cast<double>(b.hits) / n) << "  "
                << std::setw(11) << (static_cast<double>(b.solved) / n) << "  "
                << std::setw(10) << ratio << "\n";
        }
    }

    void runTrace(const ActionClassifier& model, const std::string& hex_board, int max_steps) {
        BoardKey cur = decodeHexBoard(hex_board);
        if (!checkBoardSolvable(cur)) {
            std::cout << "Board is unsolvable: " << hex_board << "\n";
            return;
        }

        const auto astar0 = solveAstarFirstStep(cur);
        std::cout << "start=" << encodeHexBoard(cur)
            << " astar_cost=" << astar0.cost
            << " astar_first=" << dirName(astar0.initial_dir) << "\n";

        BoardKey prev = ~0ULL;
        for (int step = 0; step < max_steps && cur != GOAL_BOARD; ++step) {
            std::array<bool, 4> mask{ false, false, false, false };
            std::array<BoardKey, 4> next_boards{};
            for (const auto& [nb, dir] : expandBoardsWithDir(cur)) {
                mask[static_cast<size_t>(dir)] = true;
                next_boards[static_cast<size_t>(dir)] = nb;
            }
            const int action = model.pickAction(cur, mask);
            const auto ref = solveAstarFirstStep(cur);
            std::cout << "step " << std::setw(2) << step
                << " state=" << encodeHexBoard(cur)
                << " net=" << dirName(action)
                << " astar=" << dirName(ref.initial_dir)
                << " h=" << estimateCost(cur) << "\n";

            if (action < 0 || next_boards[static_cast<size_t>(action)] == prev) {
                std::cout << "STOP: invalid or immediate backtrack\n";
                return;
            }
            prev = cur;
            cur = next_boards[static_cast<size_t>(action)];
        }
        std::cout << (cur == GOAL_BOARD ? "SOLVED\n" : "LIMIT_REACHED\n");
    }

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc >= 2) {
            const std::string mode = argv[1];

            if (mode == "simple") {
                if (argc < 6) {
                    std::cerr << "Usage: " << argv[0] << " simple <count> <min_depth> <max_depth> <out.csv>\n";
                    return 1;
                }
                return runWalkGenerator(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), argv[5]);
            }

            if (mode == "split") {
                if (argc < 6) {
                    std::cerr << "Usage: " << argv[0] << " split <in.csv> <train.csv> <val.csv> <test.csv> [seed]\n";
                    return 1;
                }
                const unsigned seed = (argc >= 7) ? static_cast<unsigned>(std::stoul(argv[6])) : 42u;
                const auto rows = readSamplesCsv(argv[2]);
                const auto sp = splitSamples(rows, 0.7, 0.15, seed);
                writeSamplesCsv(argv[3], sp.train);
                writeSamplesCsv(argv[4], sp.val);
                writeSamplesCsv(argv[5], sp.test);
                std::cerr << "Split unique: train=" << sp.train.size()
                    << " val=" << sp.val.size()
                    << " test=" << sp.test.size() << "\n";
                return 0;
            }

            if (mode == "verify") {
                if (argc < 3) {
                    std::cerr << "Usage: " << argv[0] << " verify <data.csv>\n";
                    return 1;
                }
                return runCsvAudit(argv[2]);
            }

            if (mode == "train") {
                if (argc < 7) {
                    std::cerr << "Usage: " << argv[0]
                        << " train <train.csv> <val.csv> <epochs> <h1[,h2...]> <weights.bin> [lr] [batch] [wd]\n";
                    return 1;
                }
                const auto train_rows = deduplicateSamples(readSamplesCsv(argv[2]));
                const auto val_rows = deduplicateSamples(readSamplesCsv(argv[3]));

                TrainerParams cfg;
                cfg.max_epochs = std::stoi(argv[4]);
                cfg.widths = parseHiddenSizes(argv[5]);
                if (argc >= 8) cfg.step_size = std::stod(argv[7]);
                if (argc >= 9) cfg.mini_batch = std::stoi(argv[8]);
                if (argc >= 10) cfg.weight_decay = std::stod(argv[9]);

                ActionClassifier model(64, cfg.widths, 4, cfg.rng_seed);
                model.trainModel(train_rows, val_rows, cfg);
                model.writeWeights(argv[6]);
                return 0;
            }

            if (mode == "eval") {
                if (argc < 5) {
                    std::cerr << "Usage: " << argv[0] << " eval <weights.bin> <test.csv> <step_limit>\n";
                    return 1;
                }
                const auto model = ActionClassifier::readWeights(argv[2]);
                const auto test_rows = readSamplesCsv(argv[3]);
                const int step_limit = std::stoi(argv[4]);

                size_t move_matches = 0, rollouts_solved = 0;
                double total_net_ms = 0.0, total_astar_ms = 0.0;
                uint64_t sum_rollout_steps = 0, sum_optimal_steps = 0;

                for (const auto& row : test_rows) {
                    std::array<bool, 4> legal{ false, false, false, false };
                    for (const auto& [_, dir] : expandBoardsWithDir(row.board)) {
                        if (dir >= 0 && dir < 4) legal[static_cast<size_t>(dir)] = true;
                    }
                    if (model.pickAction(row.board, legal) == row.best_dir) ++move_matches;

                    const auto t0 = std::chrono::steady_clock::now();
                    BoardKey cur = row.board;
                    BoardKey prev = ~0ULL;
                    int steps = 0;
                    while (cur != GOAL_BOARD && steps < step_limit) {
                        std::array<bool, 4> mask{ false, false, false, false };
                        std::array<BoardKey, 4> next_boards{};
                        for (const auto& [nb, dir] : expandBoardsWithDir(cur)) {
                            mask[static_cast<size_t>(dir)] = true;
                            next_boards[static_cast<size_t>(dir)] = nb;
                        }
                        const int action = model.pickAction(cur, mask);
                        if (action < 0 || next_boards[static_cast<size_t>(action)] == prev) break;
                        prev = cur;
                        cur = next_boards[static_cast<size_t>(action)];
                        ++steps;
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    total_net_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

                    if (cur == GOAL_BOARD) {
                        ++rollouts_solved;
                        sum_rollout_steps += static_cast<uint64_t>(steps);
                        sum_optimal_steps += static_cast<uint64_t>(std::max(0, row.optimal_len));
                    }

                    const auto a0 = std::chrono::steady_clock::now();
                    (void)solveAstarFirstStep(row.board);
                    const auto a1 = std::chrono::steady_clock::now();
                    total_astar_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
                }

                const double n = static_cast<double>(test_rows.size());
                std::cout << "arch=" << model.architectureSummary()
                    << " rows=" << test_rows.size()
                    << " move_acc=" << (static_cast<double>(move_matches) / n)
                    << " solved_rate=" << (static_cast<double>(rollouts_solved) / n)
                    << " avg_net_ms=" << (total_net_ms / n)
                    << " avg_astar_ms=" << (total_astar_ms / n);
                if (rollouts_solved > 0 && sum_optimal_steps > 0) {
                    std::cout << " step_ratio="
                        << (static_cast<double>(sum_rollout_steps) / static_cast<double>(sum_optimal_steps));
                }
                std::cout << "\n";
                return 0;
            }

            if (mode == "report") {
                if (argc < 5) {
                    std::cerr << "Usage: " << argv[0] << " report <weights.bin> <test.csv> <step_limit>\n";
                    return 1;
                }
                const auto model = ActionClassifier::readWeights(argv[2]);
                const auto test_rows = readSamplesCsv(argv[3]);
                runDepthReport(model, test_rows, std::stoi(argv[4]));
                return 0;
            }

            if (mode == "trace") {
                if (argc < 5) {
                    std::cerr << "Usage: " << argv[0] << " trace <weights.bin> <hex_board> <max_steps>\n";
                    return 1;
                }
                const auto model = ActionClassifier::readWeights(argv[2]);
                runTrace(model, argv[3], std::stoi(argv[4]));
                return 0;
            }

            std::cerr << "Unknown command: " << mode << "\n";
            return 1;
        }

        const std::vector<std::string> demo_states = {
            "123456789ABCDEF0", "16245A3709C8DEBF", "7023168459ACDEBF", "FE169B4C0A73D852",
            "120356749AB8DEFC", "123456789ACFDE0B", "12349567DAB8E0FC", "123456789AFBDE0C",
            "2034167859FBDAEC", "32645D9C8E07A1BF", "1234E97C0F8D6B5A", "52A43B871906DEFC",
            "75123804A6BE9FCD", "75AB2C416D389F0E", "04582E1DF79BCA36", "D79F2E8A45106C3B",
            "DBE87A2C91F65034", "BAC0F478E19623D5"
        };

        printTableHead();
        for (size_t i = 0; i < demo_states.size(); ++i) {
            const std::string& hex = demo_states[i];
            const BoardKey board = decodeHexBoard(hex);

            if (!checkBoardSolvable(board)) {
                std::cout << '|' << std::setw(4) << (i + 1)
                    << '|' << std::setw(18) << hex
                    << '|' << std::setw(10) << "-"
                    << '|' << std::setw(13) << " unsolvable "
                    << '|' << std::setw(13) << " - "
                    << '|' << std::setw(13) << " - "
                    << '|' << std::setw(13) << " - "
                    << '|' << '\n';
                printBorderLine();
                continue;
            }

            const int optimal = (estimateCost(board) <= 20) ? solveBfs(board) : -1;
            const RunMetrics ids_m = executeTimed(hex, solveIds);
            const RunMetrics astar_m = executeTimed(hex, solveAstar);
            const RunMetrics ida_m = executeTimed(hex, solveIdaStar);

            printTableEntry(static_cast<int>(i + 1), hex, optimal, ids_m, astar_m, ida_m);
            printBorderLine();
        }
        return 0;
    }
    catch (const std::exception& err) {
        std::cerr << "ERROR: " << err.what() << "\n";
        return 1;
    }
}