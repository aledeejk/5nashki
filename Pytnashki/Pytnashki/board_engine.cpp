#include "board_engine.h"

#include <cmath>
#include <functional>

int  g_shift_table[TILE_COUNT][4];
bool g_shift_ready = false;

namespace {

    struct HeuristicTables {
        int goal_r[16]{};
        int goal_c[16]{};
        int dist_cell[16][16]{};
        bool ready = false;
    };

    HeuristicTables g_tables;

    inline int cellAt(BoardKey board, int idx) {
        return static_cast<int>((board >> ((15 - idx) << 2)) & 0xFULL);
    }

    inline BoardKey putCell(BoardKey board, int idx, int val) {
        const int shift = (15 - idx) << 2;
        const BoardKey mask = 0xFULL << shift;
        return (board & ~mask) | (static_cast<BoardKey>(val & 0xF) << shift);
    }

    int countRowColumnConflicts(BoardKey board) {
        int grid[16];
        for (int i = 0; i < 16; ++i) grid[i] = cellAt(board, i);

        int total = 0;

        for (int r = 0; r < GRID_SIDE; ++r) {
            const int base = r * GRID_SIDE;
            for (int c1 = 0; c1 < GRID_SIDE; ++c1) {
                const int a = grid[base + c1];
                if (a == 0 || g_tables.goal_r[a] != r) continue;
                for (int c2 = c1 + 1; c2 < GRID_SIDE; ++c2) {
                    const int b = grid[base + c2];
                    if (b == 0 || g_tables.goal_r[b] != r) continue;
                    if (g_tables.goal_c[a] > g_tables.goal_c[b]) total += 2;
                }
            }
        }

        for (int c = 0; c < GRID_SIDE; ++c) {
            for (int r1 = 0; r1 < GRID_SIDE; ++r1) {
                const int a = grid[r1 * GRID_SIDE + c];
                if (a == 0 || g_tables.goal_c[a] != c) continue;
                for (int r2 = r1 + 1; r2 < GRID_SIDE; ++r2) {
                    const int b = grid[r2 * GRID_SIDE + c];
                    if (b == 0 || g_tables.goal_c[b] != c) continue;
                    if (g_tables.goal_r[a] > g_tables.goal_r[b]) total += 2;
                }
            }
        }

        return total;
    }

    int computeInversions(BoardKey board) {
        int seq[15];
        int n = 0;
        for (int idx = 0; idx < TILE_COUNT; ++idx) {
            const int v = cellAt(board, idx);
            if (v != 0) seq[n++] = v;
        }

        int inv = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (seq[i] > seq[j]) ++inv;
            }
        }
        return inv;
    }

    int hexDigit(char ch) {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        throw std::runtime_error(std::string("Invalid hex digit: ") + ch);
    }

} // namespace

void buildShiftTable() {
    for (int r = 0; r < GRID_SIDE; ++r) {
        for (int c = 0; c < GRID_SIDE; ++c) {
            const int idx = r * GRID_SIDE + c;
            g_shift_table[idx][0] = (r > 0) ? idx - GRID_SIDE : -1;
            g_shift_table[idx][1] = (r < GRID_SIDE - 1) ? idx + GRID_SIDE : -1;
            g_shift_table[idx][2] = (c > 0) ? idx - 1 : -1;
            g_shift_table[idx][3] = (c < GRID_SIDE - 1) ? idx + 1 : -1;
        }
    }
    g_shift_ready = true;
}

int readTile(BoardKey board, int cell) {
    return cellAt(board, cell);
}

BoardKey writeTile(BoardKey board, int cell, int tile) {
    return putCell(board, cell, tile);
}

int locateZeroCell(BoardKey board) {
    for (int i = 0; i < TILE_COUNT; ++i) {
        if (cellAt(board, i) == 0) return i;
    }
    return -1;
}

BoardKey swapWithZero(BoardKey board, int zero_cell, int target_cell) {
    const int tile = cellAt(board, target_cell);
    board = putCell(board, zero_cell, tile);
    return putCell(board, target_cell, 0);
}

BoardKey decodeHexBoard(const std::string& text) {
    if (static_cast<int>(text.size()) != TILE_COUNT) {
        throw std::runtime_error("Board length must be 16");
    }
    BoardKey board = 0;
    for (char ch : text) {
        board = (board << 4) | static_cast<BoardKey>(hexDigit(ch));
    }
    return board;
}

std::string encodeHexBoard(BoardKey board) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out(TILE_COUNT, '0');
    for (int i = 0; i < TILE_COUNT; ++i) {
        out[i] = kHex[cellAt(board, i)];
    }
    return out;
}

bool checkBoardSolvable(BoardKey board) {
    const int inv = computeInversions(board);
    const int zero_idx = locateZeroCell(board);
    const int bottom_row = GRID_SIDE - (zero_idx / GRID_SIDE);
    return ((inv + bottom_row) & 1) == 1;
}

std::vector<BoardKey> expandBoards(BoardKey board) {
    if (!g_shift_ready) buildShiftTable();
    std::vector<BoardKey> adj;
    adj.reserve(4);
    const int zero_idx = locateZeroCell(board);
    for (int dir = 0; dir < 4; ++dir) {
        const int dst = g_shift_table[zero_idx][dir];
        if (dst >= 0) adj.push_back(swapWithZero(board, zero_idx, dst));
    }
    return adj;
}

std::vector<std::pair<BoardKey, int>> expandBoardsWithDir(BoardKey board) {
    if (!g_shift_ready) buildShiftTable();
    std::vector<std::pair<BoardKey, int>> edges;
    edges.reserve(4);
    const int zero_idx = locateZeroCell(board);
    for (int dir = 0; dir < 4; ++dir) {
        const int dst = g_shift_table[zero_idx][dir];
        if (dst >= 0) edges.push_back({ swapWithZero(board, zero_idx, dst), dir });
    }
    return edges;
}

void prepareDistanceTables() {
    for (int tile = 1; tile <= 15; ++tile) {
        const int goal_idx = tile - 1;
        const int gr = goal_idx / GRID_SIDE;
        const int gc = goal_idx % GRID_SIDE;
        g_tables.goal_r[tile] = gr;
        g_tables.goal_c[tile] = gc;
        for (int pos = 0; pos < TILE_COUNT; ++pos) {
            const int r = pos / GRID_SIDE;
            const int c = pos % GRID_SIDE;
            g_tables.dist_cell[tile][pos] = std::abs(r - gr) + std::abs(c - gc);
        }
    }
    g_tables.ready = true;
}

int estimateCost(BoardKey board) {
    if (!g_tables.ready) prepareDistanceTables();
    int md = 0;
    for (int pos = 0; pos < TILE_COUNT; ++pos) {
        const int tile = cellAt(board, pos);
        if (tile != 0) md += g_tables.dist_cell[tile][pos];
    }
    return md + countRowColumnConflicts(board);
}

int solveBfs(BoardKey start) {
    if (!checkBoardSolvable(start)) {
        throw std::runtime_error("Unsolvable board: " + encodeHexBoard(start));
    }
    if (start == GOAL_BOARD) return 0;

    OpenHashIndex depths(23);
    std::queue<BoardKey> q;
    depths.upsert(start, 0);
    q.push(start);

    while (!q.empty()) {
        const BoardKey cur = q.front();
        q.pop();
        const int* cur_d = depths.lookup(cur);
        if (!cur_d) continue;
        const int d = *cur_d;

        for (BoardKey nxt : expandBoards(cur)) {
            if (depths.lookup(nxt)) continue;
            if (nxt == GOAL_BOARD) return d + 1;
            depths.upsert(nxt, d + 1);
            q.push(nxt);
        }
    }
    return -1;
}

int solveDfs(BoardKey start, int depth_cap) {
    if (!checkBoardSolvable(start)) {
        throw std::runtime_error("Unsolvable board: " + encodeHexBoard(start));
    }
    BoardSeenSet seen(22);
    return searchDfs(start, 0, depth_cap, seen);
}

int searchDfs(BoardKey node, int depth, int cap, BoardSeenSet& seen) {
    if (node == GOAL_BOARD) return depth;
    if (depth >= cap || !seen.add(node)) return -1;

    for (BoardKey nxt : expandBoards(node)) {
        const int r = searchDfs(nxt, depth + 1, cap, seen);
        if (r != -1) return r;
    }
    return -1;
}

int solveIds(BoardKey start) {
    if (!checkBoardSolvable(start)) {
        throw std::runtime_error("Unsolvable board: " + encodeHexBoard(start));
    }
    if (!g_tables.ready) prepareDistanceTables();
    if (start == GOAL_BOARD) return 0;

    BoardSeenSet seen(20);
    for (int cap = estimateCost(start);; ++cap) {
        seen.reset();
        if (searchIds(start, 0, cap, seen)) return cap;
    }
}

bool searchIds(BoardKey node, int depth, int cap, BoardSeenSet& seen) {
    if (node == GOAL_BOARD) return true;
    if (depth == cap || depth + estimateCost(node) > cap) return false;

    seen.add(node);
    for (BoardKey nxt : expandBoards(node)) {
        if (seen.has(nxt)) continue;
        if (searchIds(nxt, depth + 1, cap, seen)) return true;
    }
    seen.remove(node);
    return false;
}

int solveAstar(BoardKey start) {
    if (!checkBoardSolvable(start)) {
        throw std::runtime_error("Unsolvable board: " + encodeHexBoard(start));
    }
    if (start == GOAL_BOARD) return 0;
    if (!g_tables.ready) prepareDistanceTables();

    using Node = std::pair<int, BoardKey>;
    std::priority_queue<Node, std::vector<Node>, std::greater<>> open;
    OpenHashIndex g_cost(23);
    BoardSeenSet closed(23);

    g_cost.upsert(start, 0);
    open.push({ estimateCost(start), start });

    while (!open.empty()) {
        const auto [f, cur] = open.top();
        (void)f;
        open.pop();

        if (closed.has(cur)) continue;
        closed.add(cur);

        const int* g_ptr = g_cost.lookup(cur);
        if (!g_ptr) continue;
        const int g = *g_ptr;
        if (cur == GOAL_BOARD) return g;

        for (BoardKey nxt : expandBoards(cur)) {
            if (closed.has(nxt)) continue;
            const int cand = g + 1;
            const int* old = g_cost.lookup(nxt);
            if (old && *old <= cand) continue;
            g_cost.upsert(nxt, cand);
            open.push({ cand + estimateCost(nxt), nxt });
        }
    }
    return -1;
}

int solveIdaStar(BoardKey start) {
    constexpr int kInf = 1'000'000'000;
    if (!checkBoardSolvable(start)) {
        throw std::runtime_error("Unsolvable board: " + encodeHexBoard(start));
    }
    if (start == GOAL_BOARD) return 0;
    if (!g_tables.ready) prepareDistanceTables();

    int bound = estimateCost(start);
    BoardSeenSet seen(22);

    while (true) {
        seen.reset();
        int next_bound = kInf;
        const int ans = searchIdaStar(start, 0, bound, seen, next_bound);
        if (ans >= 0) return ans;
        if (next_bound >= kInf) return -1;
        bound = next_bound;
    }
}

int searchIdaStar(BoardKey node, int g_cost, int bound, BoardSeenSet& seen, int& next_bound) {
    const int f = g_cost + estimateCost(node);
    if (f > bound) {
        if (f < next_bound) next_bound = f;
        return -1;
    }
    if (node == GOAL_BOARD) return g_cost;

    seen.add(node);
    for (BoardKey nxt : expandBoards(node)) {
        if (seen.has(nxt)) continue;
        const int ans = searchIdaStar(nxt, g_cost + 1, bound, seen, next_bound);
        if (ans >= 0) return ans;
    }
    seen.remove(node);
    return -1;
}

PathQueryResult solveAstarFirstStep(BoardKey start) {
    if (!checkBoardSolvable(start)) return { -1, -1 };
    if (start == GOAL_BOARD) return { 0, -1 };
    if (!g_tables.ready) prepareDistanceTables();

    using Node = std::pair<int, BoardKey>;
    std::priority_queue<Node, std::vector<Node>, std::greater<>> open;
    OpenHashIndex g_cost(20);
    OpenHashIndex first_dir(20);
    BoardSeenSet closed(20);

    g_cost.upsert(start, 0);
    first_dir.upsert(start, -1);
    open.push({ estimateCost(start), start });

    while (!open.empty()) {
        const auto [f, cur] = open.top();
        (void)f;
        open.pop();

        if (closed.has(cur)) continue;
        closed.add(cur);

        const int* g_ptr = g_cost.lookup(cur);
        const int* d_ptr = first_dir.lookup(cur);
        if (!g_ptr || !d_ptr) continue;

        const int g = *g_ptr;
        const int dir0 = *d_ptr;
        if (cur == GOAL_BOARD) return { g, dir0 };

        for (const auto& [nxt, dir] : expandBoardsWithDir(cur)) {
            if (closed.has(nxt)) continue;
            const int cand = g + 1;
            const int* old = g_cost.lookup(nxt);
            if (old && *old <= cand) continue;
            g_cost.upsert(nxt, cand);
            first_dir.upsert(nxt, (cur == start) ? dir : dir0);
            open.push({ cand + estimateCost(nxt), nxt });
        }
    }
    return { -1, -1 };
}