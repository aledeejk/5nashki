#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

using BoardKey = uint64_t;

class OpenHashIndex {
public:
    explicit OpenHashIndex(size_t shift_bits = 22)
        : bucket_mask_((BoardKey{ 1 } << shift_bits) - 1),
        key_slots_(bucket_mask_ + 1, 0), // ключи, значения, флаги состояния
        val_slots_(bucket_mask_ + 1, 0),
        cell_state_(bucket_mask_ + 1, 0) {
    }

    // Возвращает указатель на значение или nullptr, если ключ не найден
    const int* lookup(BoardKey key) const {
        size_t pos = scramble(key) & bucket_mask_;
        while (cell_state_[pos] != 0) {
            if (key_slots_[pos] == key) return &val_slots_[pos];
            pos = (pos + 1) & bucket_mask_;
        }
        return nullptr;
    }

    void upsert(BoardKey key, int value) {
        size_t pos = scramble(key) & bucket_mask_;
        while (cell_state_[pos] != 0) {
            if (key_slots_[pos] == key) {
                val_slots_[pos] = value;
                return;
            }
            pos = (pos + 1) & bucket_mask_;
        }
        key_slots_[pos] = key;
        val_slots_[pos] = value;
        cell_state_[pos] = 1;
    }

    void reset() {
        std::fill(cell_state_.begin(), cell_state_.end(), uint8_t{ 0 });
    }

private:
    static inline BoardKey scramble(BoardKey x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    BoardKey bucket_mask_;
    std::vector<BoardKey> key_slots_;
    std::vector<int> val_slots_;
    std::vector<uint8_t> cell_state_;
};