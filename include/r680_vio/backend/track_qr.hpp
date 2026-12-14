#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <utility>

namespace r680_vio::detail {

// In-place square-root elimination on [point | pose | residual]. The bottom
// rows are independent of the landmark, the upper triangular part is retained
// for a possible second elimination. Same rank threshold as the live prior.
inline int EliminateTrack(Eigen::MatrixXd& point, Eigen::MatrixXd& pose, Eigen::VectorXd& residual,
                          int n) {
  int rank = 0;
  for (int col = 0; col < point.cols() && rank < n; ++col) {
    const int rows = n - rank;
    Eigen::VectorXd u = point.col(col).segment(rank, rows);
    const double sigma = u.norm();
    if (!(sigma > 1e-6))
      continue;
    const double s = u(0) >= 0.0 ? sigma : -sigma;
    u(0) += s;
    const double beta = 2.0 / u.squaredNorm();
    point(rank, col) = -s;
    point.col(col).segment(rank + 1, rows - 1).setZero();
    for (int next = col + 1; next < point.cols(); ++next) {
      auto v = point.col(next).segment(rank, rows);
      v.noalias() -= (beta * u.dot(v)) * u;
    }
    auto j_sub = pose.middleRows(rank, rows);
    auto e_sub = residual.segment(rank, rows);
    const Eigen::RowVectorXd u_jx = u.transpose() * j_sub;
    j_sub.noalias() -= (beta * u) * u_jx;
    e_sub.noalias() -= (beta * u.dot(e_sub)) * u;
    ++rank;
  }
  return rank;
}

// Given whitened rows, rotate just the surviving views into [R A a; 0 B b].
// The live track already supplies [B b]. Only [R A a] stacked with the
// outgoing rows may enter the next elimination. At this linearization the two
// reduced factors sum to exactly the unsplit reduced cost, including its RHS.
inline bool PrepareConditionalRows(Eigen::MatrixXd& point, Eigen::MatrixXd& pose,
                                   Eigen::VectorXd& residual, int& n, int first, int count) {
  const int kept = n - count;
  if (count <= 0 || first < 0 || first > kept || kept < point.cols())
    return false;
  auto swap_rows = [&](int i, int j) {
    if (i == j)
      return;
    point.row(i).swap(point.row(j));
    pose.row(i).swap(pose.row(j));
    std::swap(residual(i), residual(j));
  };
  // Row order within either group is immaterial. Swap disjoint ranges.
  const int moved = std::min(count, kept - first);
  for (int k = 0; k < moved; ++k)
    swap_rows(first + k, n - moved + k);
  const int rank = EliminateTrack(point, pose, residual, kept);
  if (rank != point.cols())
    return false;
  for (int k = 0; k < count; ++k)
    swap_rows(rank + k, kept + k);
  n = rank + count;
  return true;
}

}  // namespace r680_vio::detail
