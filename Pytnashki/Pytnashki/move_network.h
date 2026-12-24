#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "board_engine.h"
#include "sample_store.h"

struct TrainerParams {
    std::vector<int> widths = { 256, 128 };
    double step_size = 1e-3;
    int max_epochs = 20;
    int mini_batch = 128;
    double weight_decay = 1e-4;
    unsigned rng_seed = 42;
};

class ActionClassifier {
public:
    ActionClassifier(int input_size,
        const std::vector<int>& widths,
        int output_size = 4,
        unsigned rng_seed = 42);

    // Обучение классификатора по кросс-энтропии на размеченных позициях
    void trainModel(const std::vector<SampleRecord>& train_set,
        const std::vector<SampleRecord>& dev_set,
        const TrainerParams& params);

    // Оценки (логиты) для четырёх направлений
    std::array<double, 4> scoreActions(BoardKey board) const;

    // Выбор лучшего допустимого направления по маске allowed[0..3]
    int pickAction(BoardKey board, const std::array<bool, 4>& allowed) const;

    void writeWeights(const std::string& file_path) const;
    static ActionClassifier readWeights(const std::string& file_path);

private:
    struct DenseBlock {
        int in_dim = 0;
        int out_dim = 0;
        std::vector<double> weights;  // [out_dim * in_dim]
        std::vector<double> bias;     // [out_dim]
        std::vector<double> adam_m_w;
        std::vector<double> adam_v_w;
        std::vector<double> adam_m_b;
        std::vector<double> adam_v_b;
    };

    int input_size_ = 0;
    int output_size_ = 0;
    std::vector<DenseBlock> blocks_;

    static void packBoardFeatures(BoardKey board, std::vector<double>& features);
};