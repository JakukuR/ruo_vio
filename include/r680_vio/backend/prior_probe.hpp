#pragma once

#include <Eigen/QR>
#include <vector>

namespace r680_vio::detail {

// For a diagnostic solve only. Minimize ||J x + e|| over selected variables,
// preserving the prior on the others. Zeroing J's columns directly would
// instead condition those variables at their linearization point.
inline void MarginalizeColumns(Eigen::MatrixXd& j, Eigen::VectorXd& e,
                               const std::vector<int>& columns) {
  if (columns.empty() || !j.rows())
    return;
  Eigen::MatrixXd selected(j.rows(), columns.size());
  for (size_t i = 0; i < columns.size(); ++i)
    selected.col(i) = j.col(columns[i]);
  const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(selected);
  const Eigen::MatrixXd q = qr.householderQ() * Eigen::MatrixXd::Identity(j.rows(), qr.rank());
  j -= q * (q.transpose() * j).eval();
  e -= q * (q.transpose() * e).eval();
  for (int col : columns)
    j.col(col).setZero();
}

}  // namespace r680_vio::detail
