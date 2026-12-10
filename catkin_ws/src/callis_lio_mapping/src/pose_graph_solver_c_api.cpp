// pose_graph_solver_c_api.cpp
//
// 纯 C++17 + Eigen3 稀疏位姿图求解器（零 ROS 依赖）。
//
// 求解对象为 4n x 4n 的对称稀疏线性系统 H * x = rhs，其中 H 由
// n 个 4x4 对角块、n-1 个上/下对角耦合块以及 n_loops 个回环耦合块
// 组装而成。所有 4x4 块均按行优先（row-major）存放 16 个 double。
//
// 数值策略：
//   1) 优先 SimplicialLDLT（SPD 位姿图，通常亚毫秒级）；
//   2) 若 LDLT 失败或解含非有限值，回退 SparseLU；
//   3) 仍失败或解含非有限值则返回 -2。
//
// 错误码：
//    0  成功
//   -1  入参非法（空指针 / 维度越界 / 回环索引非法）
//   -2  数值求解失败（分解失败或解非有限）
//   -3  未预期异常（严禁异常跨越 C ABI）
//
// 本文件不依赖任何 ROS 头文件或运行时。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

namespace {

constexpr int kBlock = 4;                                   // 每个位姿 4 维
constexpr int kBlockArea = kBlock * kBlock;                 // 4x4 = 16

// 把一块 row-major 的 4x4 数据累加到 (row_blk, col_blk) 位置。
// 元素 (row_blk*4 + r, col_blk*4 + c) <- block[r*4 + c]
inline void append_block(std::vector<Eigen::Triplet<double>>& triplets,
                         int row_blk,
                         int col_blk,
                         const double* block) {
  const int row_base = row_blk * kBlock;
  const int col_base = col_blk * kBlock;
  for (int r = 0; r < kBlock; ++r) {
    for (int c = 0; c < kBlock; ++c) {
      triplets.emplace_back(row_base + r, col_base + c,
                            block[r * kBlock + c]);
    }
  }
}

// 把一块 row-major 的 4x4 数据转置后累加到 (row_blk, col_blk) 位置。
// 即：(row_blk*4 + c, col_blk*4 + r) <- block[r*4 + c]
// 用于 upper 块对应的下三角块，保证下三角恰为 upper^T（仅转置一次）。
inline void append_block_transposed(
    std::vector<Eigen::Triplet<double>>& triplets,
    int row_blk,
    int col_blk,
    const double* block) {
  const int row_base = row_blk * kBlock;
  const int col_base = col_blk * kBlock;
  for (int r = 0; r < kBlock; ++r) {
    for (int c = 0; c < kBlock; ++c) {
      triplets.emplace_back(row_base + c, col_base + r,
                            block[r * kBlock + c]);
    }
  }
}

// 解向量是否全部为有限值（剔除 NaN / Inf）。
inline bool all_finite(const Eigen::VectorXd& x) {
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    if (!std::isfinite(x[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace

extern "C" int callis_solve_pose_graph_4x4(
    int n,
    const double* diag,
    const double* upper,
    int n_loops,
    const int64_t* loop_i,
    const int64_t* loop_j,
    const double* loop_hij,
    const double* loop_hji,
    const double* rhs,
    double* out_x) {
  // 空图（或非法维度）视为空操作，直接成功。
  if (n <= 0) {
    return 0;
  }

  // ---- 入参合法性检查 ------------------------------------------------
  if (diag == nullptr || rhs == nullptr || out_x == nullptr) {
    return -1;
  }
  if (n > 1 && upper == nullptr) {
    return -1;
  }
  if (n_loops > 0 &&
      (loop_i == nullptr || loop_j == nullptr || loop_hij == nullptr ||
       loop_hji == nullptr)) {
    return -1;
  }
  if (n_loops < 0) {
    return -1;
  }
  // 防止 4*n 及 block 索引在 int 上溢出（Eigen 默认 StorageIndex 为 int）。
  if (static_cast<long long>(n) >
      static_cast<long long>(std::numeric_limits<int>::max() / kBlock)) {
    return -1;
  }

  // 任何异常都不得穿越 C ABI。
  try {
    const Eigen::Index dim = static_cast<Eigen::Index>(kBlock) * n;

    // 预留容量：对角 16*n，上下对角 32*(n-1)，回环 32*n_loops。
    const std::size_t reserve_size =
        static_cast<std::size_t>(kBlockArea) * static_cast<std::size_t>(n) +
        static_cast<std::size_t>(2 * kBlockArea) *
            static_cast<std::size_t>(n - 1) +
        static_cast<std::size_t>(2 * kBlockArea) *
            static_cast<std::size_t>(n_loops);

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(reserve_size);

    // ---- 对角块 -------------------------------------------------------
    for (int i = 0; i < n; ++i) {
      append_block(triplets, i, i, diag + static_cast<std::size_t>(i) * kBlockArea);
    }

    // ---- 上/下对角耦合块 ---------------------------------------------
    // (i, i+1) 直接填 upper[i]；(i+1, i) 填 upper[i]^T（恰好转置一次）。
    for (int i = 0; i + 1 < n; ++i) {
      const double* block = upper + static_cast<std::size_t>(i) * kBlockArea;
      append_block(triplets, i, i + 1, block);
      append_block_transposed(triplets, i + 1, i, block);
    }

    // ---- 回环耦合块 ---------------------------------------------------
    // (li, lj) 填 loop_hij[k]；(lj, li) 填 loop_hji[k]（显式索引，不再转置）。
    for (int k = 0; k < n_loops; ++k) {
      const int64_t li = loop_i[k];
      const int64_t lj = loop_j[k];
      if (li < 0 || li >= n || lj < 0 || lj >= n || li == lj) {
        return -1;
      }
      const double* hij = loop_hij + static_cast<std::size_t>(k) * kBlockArea;
      const double* hji = loop_hji + static_cast<std::size_t>(k) * kBlockArea;
      append_block(triplets, static_cast<int>(li), static_cast<int>(lj), hij);
      append_block(triplets, static_cast<int>(lj), static_cast<int>(li), hji);
    }

    // setFromTriplets 会自动累加坐标重复的三元组。
    Eigen::SparseMatrix<double> H(dim, dim);
    H.setFromTriplets(triplets.begin(), triplets.end());
    H.makeCompressed();

    const Eigen::Map<const Eigen::VectorXd> b(rhs, dim);
    Eigen::VectorXd x;
    bool solved = false;

    // ---- 首选：SimplicialLDLT（对称正定，最快） -----------------------
    {
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
      ldlt.compute(H);
      if (ldlt.info() == Eigen::Success) {
        x = ldlt.solve(b);
        if (ldlt.info() == Eigen::Success && x.size() == dim && all_finite(x)) {
          solved = true;
        }
      }
    }

    // ---- 回退：SparseLU（更稳健，允许非正定/病态） --------------------
    if (!solved) {
      Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
      lu.compute(H);
      if (lu.info() == Eigen::Success) {
        x = lu.solve(b);
        if (lu.info() == Eigen::Success && x.size() == dim && all_finite(x)) {
          solved = true;
        }
      }
    }

    if (!solved) {
      return -2;
    }

    // ---- 写回结果 -----------------------------------------------------
    std::memcpy(out_x, x.data(),
                static_cast<std::size_t>(dim) * sizeof(double));
    return 0;
  } catch (...) {
    return -3;
  }
}