#include "move_network.h"
#include "board_engine.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

    constexpr double kAdamBeta1 = 0.9;
    constexpr double kAdamBeta2 = 0.999;
    constexpr double kAdamEps = 1e-8;
    constexpr int    kActionCnt = 4;

    inline double relu(double v) {
        return v > 0.0 ? v : 0.0;
    }

    std::array<double, kActionCnt> softmax4(const double* raw) {
        double max_v = raw[0];
        for (int i = 1; i < kActionCnt; ++i) {
            if (raw[i] > max_v) max_v = raw[i];
        }
        std::array<double, kActionCnt> probs{};
        double sum = 0.0;
        for (int i = 0; i < kActionCnt; ++i) {
            probs[i] = std::exp(raw[i] - max_v);
            sum += probs[i];
        }
        for (int i = 0; i < kActionCnt; ++i) {
            probs[i] /= sum;
        }
        return probs;
    }

    void adamUpdate(std::vector<double>& param,
        std::vector<double>& m,
        std::vector<double>& v,
        const std::vector<double>& grad,
        double inv_batch,
        double decay,
        double lr,
        double corr1,
        double corr2,
        bool apply_decay) {
        for (size_t i = 0; i < param.size(); ++i) {
            double g = grad[i] * inv_batch;
            if (apply_decay) g += decay * param[i];

            m[i] = kAdamBeta1 * m[i] + (1.0 - kAdamBeta1) * g;
            v[i] = kAdamBeta2 * v[i] + (1.0 - kAdamBeta2) * g * g;

            const double m_hat = m[i] / corr1;
            const double v_hat = v[i] / corr2;
            param[i] -= lr * m_hat / (std::sqrt(v_hat) + kAdamEps);
        }
    }

} // namespace

void ActionClassifier::packBoardFeatures(BoardKey board, std::vector<double>& features) {
    features.resize(64);
    for (int idx = 0; idx < TILE_COUNT; ++idx) {
        const int tile = readTile(board, idx);
        const int base = idx * 4;
        features[base + 0] = (tile & 1) ? 1.0 : -1.0;
        features[base + 1] = (tile & 2) ? 1.0 : -1.0;
        features[base + 2] = (tile & 4) ? 1.0 : -1.0;
        features[base + 3] = (tile & 8) ? 1.0 : -1.0;
    }
}

ActionClassifier::ActionClassifier(int input_size,
    const std::vector<int>& widths,
    int output_size,
    unsigned rng_seed)
    : input_size_(input_size), output_size_(output_size) {
    std::vector<int> sizes;
    sizes.reserve(widths.size() + 2);
    sizes.push_back(input_size);
    sizes.insert(sizes.end(), widths.begin(), widths.end());
    sizes.push_back(output_size);

    std::mt19937_64 generator(rng_seed);
    blocks_.reserve(sizes.size() - 1);

    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        DenseBlock block;
        block.in_dim = sizes[i];
        block.out_dim = sizes[i + 1];

        const double sigma = std::sqrt(2.0 / static_cast<double>(std::max(1, block.in_dim)));
        std::normal_distribution<double> init_dist(0.0, sigma);

        const size_t w_cnt = static_cast<size_t>(block.out_dim) * static_cast<size_t>(block.in_dim);
        block.weights.resize(w_cnt);
        for (double& weight : block.weights) weight = init_dist(generator);

        block.bias.assign(static_cast<size_t>(block.out_dim), 0.0);
        block.adam_m_w.assign(w_cnt, 0.0);
        block.adam_v_w.assign(w_cnt, 0.0);
        block.adam_m_b.assign(static_cast<size_t>(block.out_dim), 0.0);
        block.adam_v_b.assign(static_cast<size_t>(block.out_dim), 0.0);

        blocks_.push_back(std::move(block));
    }
}

std::array<double, 4> ActionClassifier::scoreActions(BoardKey board) const {
    std::vector<double> current;
    packBoardFeatures(board, current);

    const size_t last_idx = blocks_.size() - 1;
    for (size_t b = 0; b < blocks_.size(); ++b) {
        const DenseBlock& blk = blocks_[b];
        std::vector<double> next(static_cast<size_t>(blk.out_dim), 0.0);

        for (int row = 0; row < blk.out_dim; ++row) {
            double acc = blk.bias[static_cast<size_t>(row)];
            const double* w_ptr = &blk.weights[static_cast<size_t>(row) * static_cast<size_t>(blk.in_dim)];
            for (int col = 0; col < blk.in_dim; ++col) {
                acc += w_ptr[col] * current[static_cast<size_t>(col)];
            }
            next[static_cast<size_t>(row)] = (b < last_idx) ? relu(acc) : acc;
        }
        current = std::move(next);
    }

    return { current[0], current[1], current[2], current[3] };
}

int ActionClassifier::pickAction(BoardKey board, const std::array<bool, 4>& allowed) const {
    const auto scores = scoreActions(board);
    int chosen = -1;
    double best = -1e300;
    for (int dir = 0; dir < kActionCnt; ++dir) {
        if (allowed[static_cast<size_t>(dir)] && scores[static_cast<size_t>(dir)] > best) {
            best = scores[static_cast<size_t>(dir)];
            chosen = dir;
        }
    }
    return chosen;
}

void ActionClassifier::trainModel(const std::vector<SampleRecord>& train_set,
    const std::vector<SampleRecord>& dev_set,
    const TrainerParams& params) {
    if (train_set.empty()) {
        throw std::runtime_error("Cannot train on an empty dataset");
    }

    std::mt19937_64 rng(params.rng_seed);
    std::vector<size_t> order(train_set.size());
    std::iota(order.begin(), order.end(), 0);

    const size_t num_blocks = blocks_.size();
    uint64_t adam_step = 0;

    std::vector<std::vector<double>> layer_in(num_blocks);
    std::vector<std::vector<double>> layer_pre(num_blocks);

    for (int epoch = 1; epoch <= params.max_epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);

        double epoch_loss = 0.0;
        size_t epoch_hits = 0;

        for (size_t start = 0; start < order.size(); start += static_cast<size_t>(params.mini_batch)) {
            const size_t end = std::min(order.size(), start + static_cast<size_t>(params.mini_batch));
            const size_t batch_len = end - start;

            std::vector<std::vector<double>> grad_w(num_blocks);
            std::vector<std::vector<double>> grad_b(num_blocks);
            for (size_t b = 0; b < num_blocks; ++b) {
                grad_w[b].assign(blocks_[b].weights.size(), 0.0);
                grad_b[b].assign(blocks_[b].bias.size(), 0.0);
            }

            for (size_t k = start; k < end; ++k) {
                const SampleRecord& sample = train_set[order[k]];
                if (sample.best_dir < 0 || sample.best_dir >= kActionCnt) continue;

                std::vector<double> signal;
                packBoardFeatures(sample.board, signal);

                for (size_t b = 0; b < num_blocks; ++b) {
                    const DenseBlock& blk = blocks_[b];
                    layer_in[b] = signal;
                    layer_pre[b].resize(static_cast<size_t>(blk.out_dim));

                    std::vector<double> out_vec(static_cast<size_t>(blk.out_dim), 0.0);
                    for (int row = 0; row < blk.out_dim; ++row) {
                        double acc = blk.bias[static_cast<size_t>(row)];
                        const double* w_ptr = &blk.weights[static_cast<size_t>(row) * static_cast<size_t>(blk.in_dim)];
                        for (int col = 0; col < blk.in_dim; ++col) {
                            acc += w_ptr[col] * signal[static_cast<size_t>(col)];
                        }
                        layer_pre[b][static_cast<size_t>(row)] = acc;
                        out_vec[static_cast<size_t>(row)] = (b + 1 < num_blocks) ? relu(acc) : acc;
                    }
                    signal = std::move(out_vec);
                }

                const auto probs = softmax4(signal.data());
                const int label = sample.best_dir;

                epoch_loss += -std::log(std::max(probs[static_cast<size_t>(label)], 1e-12));
                const int pred = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());
                if (pred == label) ++epoch_hits;

                std::vector<double> delta(static_cast<size_t>(output_size_), 0.0);
                for (int c = 0; c < kActionCnt; ++c) {
                    delta[static_cast<size_t>(c)] = probs[static_cast<size_t>(c)] - (c == label ? 1.0 : 0.0);
                }

                for (int b = static_cast<int>(num_blocks) - 1; b >= 0; --b) {
                    const size_t sb = static_cast<size_t>(b);
                    const DenseBlock& blk = blocks_[sb];

                    for (int row = 0; row < blk.out_dim; ++row) {
                        const double d_out = delta[static_cast<size_t>(row)];
                        grad_b[sb][static_cast<size_t>(row)] += d_out;
                        double* gw_ptr = &grad_w[sb][static_cast<size_t>(row) * static_cast<size_t>(blk.in_dim)];
                        for (int col = 0; col < blk.in_dim; ++col) {
                            gw_ptr[col] += d_out * layer_in[sb][static_cast<size_t>(col)];
                        }
                    }

                    if (b > 0) {
                        std::vector<double> next_delta(static_cast<size_t>(blk.in_dim), 0.0);
                        const auto& prev_pre = layer_pre[sb - 1];
                        for (int col = 0; col < blk.in_dim; ++col) {
                            if (prev_pre[static_cast<size_t>(col)] <= 0.0) continue;
                            double sum = 0.0;
                            for (int row = 0; row < blk.out_dim; ++row) {
                                sum += blk.weights[static_cast<size_t>(row) * static_cast<size_t>(blk.in_dim) + static_cast<size_t>(col)] *
                                    delta[static_cast<size_t>(row)];
                            }
                            next_delta[static_cast<size_t>(col)] = sum;
                        }
                        delta = std::move(next_delta);
                    }
                }
            }

            ++adam_step;
            const double corr1 = 1.0 - std::pow(kAdamBeta1, static_cast<double>(adam_step));
            const double corr2 = 1.0 - std::pow(kAdamBeta2, static_cast<double>(adam_step));
            const double inv_batch = 1.0 / static_cast<double>(batch_len);

            for (size_t b = 0; b < num_blocks; ++b) {
                DenseBlock& blk = blocks_[b];
                adamUpdate(blk.weights, blk.adam_m_w, blk.adam_v_w, grad_w[b],
                    inv_batch, params.weight_decay, params.step_size, corr1, corr2, true);
                adamUpdate(blk.bias, blk.adam_m_b, blk.adam_v_b, grad_b[b],
                    inv_batch, params.weight_decay, params.step_size, corr1, corr2, false);
            }
        }

        double dev_acc = 0.0;
        if (!dev_set.empty()) {
            size_t dev_hits = 0;
            for (const SampleRecord& rec : dev_set) {
                std::array<bool, 4> legal{ false, false, false, false };
                for (const auto& [nxt, dir] : expandBoardsWithDir(rec.board)) {
                    (void)nxt;
                    if (dir >= 0 && dir < kActionCnt) legal[static_cast<size_t>(dir)] = true;
                }
                if (pickAction(rec.board, legal) == rec.best_dir) ++dev_hits;
            }
            dev_acc = static_cast<double>(dev_hits) / static_cast<double>(dev_set.size());
        }

        const double denom = static_cast<double>(train_set.size());
        std::cout << "epoch " << epoch << "/" << params.max_epochs
            << " loss=" << (epoch_loss / denom)
            << " acc=" << (static_cast<double>(epoch_hits) / denom)
            << " dev_acc=" << dev_acc << "\n";
    }
}

void ActionClassifier::writeWeights(const std::string& file_path) const {
    std::ofstream out(file_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open file for writing: " + file_path);

    out.write(reinterpret_cast<const char*>(&input_size_), sizeof(input_size_));
    out.write(reinterpret_cast<const char*>(&output_size_), sizeof(output_size_));

    const size_t count = blocks_.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    for (const DenseBlock& blk : blocks_) {
        out.write(reinterpret_cast<const char*>(&blk.in_dim), sizeof(blk.in_dim));
        out.write(reinterpret_cast<const char*>(&blk.out_dim), sizeof(blk.out_dim));
        out.write(reinterpret_cast<const char*>(blk.weights.data()),
            static_cast<std::streamsize>(blk.weights.size() * sizeof(double)));
        out.write(reinterpret_cast<const char*>(blk.bias.data()),
            static_cast<std::streamsize>(blk.bias.size() * sizeof(double)));
    }
}

ActionClassifier ActionClassifier::readWeights(const std::string& file_path) {
    std::ifstream in(file_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open file for reading: " + file_path);

    int in_dim = 0;
    int out_dim = 0;
    size_t count = 0;
    in.read(reinterpret_cast<char*>(&in_dim), sizeof(in_dim));
    in.read(reinterpret_cast<char*>(&out_dim), sizeof(out_dim));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));

    ActionClassifier loaded(in_dim, {}, out_dim);
    loaded.blocks_.clear();
    loaded.blocks_.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        DenseBlock blk;
        in.read(reinterpret_cast<char*>(&blk.in_dim), sizeof(blk.in_dim));
        in.read(reinterpret_cast<char*>(&blk.out_dim), sizeof(blk.out_dim));

        const size_t w_cnt = static_cast<size_t>(blk.out_dim) * static_cast<size_t>(blk.in_dim);
        blk.weights.resize(w_cnt);
        blk.bias.resize(static_cast<size_t>(blk.out_dim));

        in.read(reinterpret_cast<char*>(blk.weights.data()),
            static_cast<std::streamsize>(w_cnt * sizeof(double)));
        in.read(reinterpret_cast<char*>(blk.bias.data()),
            static_cast<std::streamsize>(blk.bias.size() * sizeof(double)));

        loaded.blocks_.push_back(std::move(blk));
    }

    return loaded;
}

std::string ActionClassifier::architectureSummary() const {
    if (blocks_.empty()) return "empty";
    std::string out = std::to_string(input_size_);
    for (const auto& blk : blocks_) {
        out += "->" + std::to_string(blk.out_dim);
    }
    return out;
}