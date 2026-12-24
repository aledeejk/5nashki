#pragma once

#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hash_index.h"
#include "visited_filter.h"

using BoardKey = uint64_t;

constexpr int TILE_COUNT = 16;
constexpr int GRID_SIDE = 4;
constexpr BoardKey GOAL_BOARD = 0x123456789ABCDEF0ULL;

struct PathQueryResult {
    int cost = -1;
    int initial_dir = -1; // 0=Up, 1=Down, 2=Left, 3=Right
};

extern int  g_shift_table[TILE_COUNT][4];
extern bool g_shift_ready;

void        buildShiftTable();
BoardKey    decodeHexBoard(const std::string& text);
std::string encodeHexBoard(BoardKey board);

int      readTile(BoardKey board, int cell);
BoardKey writeTile(BoardKey board, int cell, int tile);
int      locateZeroCell(BoardKey board);
BoardKey swapWithZero(BoardKey board, int zero_cell, int target_cell);

bool                                  checkBoardSolvable(BoardKey board);
std::vector<BoardKey>                 expandBoards(BoardKey board);
std::vector<std::pair<BoardKey, int>> expandBoardsWithDir(BoardKey board);

void prepareDistanceTables();
int  estimateCost(BoardKey board);

int  solveBfs(BoardKey start);
int  solveDfs(BoardKey start, int depth_cap);
int  searchDfs(BoardKey node, int depth, int cap, BoardSeenSet& seen);
int  solveIds(BoardKey start);
bool searchIds(BoardKey node, int depth, int cap, BoardSeenSet& seen);
int  solveAstar(BoardKey start);
int  solveIdaStar(BoardKey start);
int  searchIdaStar(BoardKey node, int g_cost, int bound, BoardSeenSet& seen, int& next_bound);

PathQueryResult solveAstarFirstStep(BoardKey start);

inline int invertDir(int dir) { return dir ^ 1; }