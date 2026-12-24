#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using BoardKey = uint64_t;

class BoardSeenSet {
public:
    explicit BoardSeenSet(size_t shift_bits = 22)
        : slot_mask_((size_t{ 1 } << shift_bits) - 1),
        keys_(slot_mask_ + 1, 0),
        state_(slot_mask_ + 1, 0),
        live_count_(0),
        deleted_count_(0) {
    }

    // 0 = пусто, 1 = занято, 2 = удалено (tombstone)
    bool has(BoardKey key) const {
        size_t idx = mixKey(key) & slot_mask_;
        while (state_[idx] != 0) {
            if (state_[idx] == 1 && keys_[idx] == key) return true;
            idx = (idx + 1) & slot_mask_;
        }
        return false;
    }

    // true — добавили новый ключ, false — ключ уже присутствовал
    bool add(BoardKey key) {
        size_t idx = mixKey(key) & slot_mask_;
        size_t reuse_slot = static_cast<size_t>(-1);

        while (state_[idx] != 0) {
            if (state_[idx] == 1) {
                if (keys_[idx] == key) return false;
            }
            else if (reuse_slot == static_cast<size_t>(-1)) {
                reuse_slot = idx;
            }
            idx = (idx + 1) & slot_mask_;
        }

        const size_t target = (reuse_slot != static_cast<size_t>(-1)) ? reuse_slot : idx;
        if (reuse_slot != static_cast<size_t>(-1)) --deleted_count_;

        keys_[target] = key;
        state_[target] = 1;
        ++live_count_;
        return true;
    }

    void remove(BoardKey key) {
        size_t idx = mixKey(key) & slot_mask_;
        while (state_[idx] != 0) {
            if (state_[idx] == 1 && keys_[idx] == key) {
                state_[idx] = 2;
                --live_count_;
                ++deleted_count_;
                return;
            }
            idx = (idx + 1) & slot_mask_;
        }
    }

    void reset() {
        std::fill(state_.begin(), state_.end(), uint8_t{ 0 });
        live_count_ = 0;
        deleted_count_ = 0;
    }

    size_t count() const { return live_count_; }
    size_t tombstones() const { return deleted_count_; }

private:
    size_t slot_mask_;
    std::vector<BoardKey> keys_;
    std::vector<uint8_t> state_;
    size_t live_count_;
    size_t deleted_count_;

    static inline BoardKey mixKey(BoardKey x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }
};