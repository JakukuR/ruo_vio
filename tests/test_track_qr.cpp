#include <gtest/gtest.h>
#include <Eigen/QR>
#include <random>

#include "r680_vio/backend/track_qr.hpp"

namespace r680_vio::detail {
namespace {
Eigen::MatrixXd ReducedGram(const Eigen::MatrixXd& data, int dim) {
  const Eigen::MatrixXd point = data.leftCols(dim);
  const Eigen::MatrixXd rhs = data.rightCols(data.cols() - dim);
  const Eigen::MatrixXd error = rhs - point * point.colPivHouseholderQr().solve(rhs);
  return error.transpose() * error;
}

TEST(TrackQR, PreservesFullCostWithoutDuplicatingSurvivingMeasurements) {
  std::mt19937 rng(17);
  std::normal_distribution<double> normal;
  for (int dim : {1, 3}) {
    for (int kept : {4, 6, 12}) {
      for (int count : {2, 4}) {
        for (int first = 0; first <= kept; first += 2) {
          int n = kept + count;
          Eigen::MatrixXd data =
              Eigen::MatrixXd::NullaryExpr(n, dim + 13, [&]() { return normal(rng); });
          const auto full = ReducedGram(data, dim);
          Eigen::MatrixXd live(kept, data.cols());
          live.topRows(first) = data.topRows(first);
          live.bottomRows(kept - first) = data.bottomRows(kept - first);
          Eigen::MatrixXd p = data.leftCols(dim), x = data.middleCols(dim, 12);
          Eigen::VectorXd e = data.col(dim + 12);
          ASSERT_TRUE(PrepareConditionalRows(p, x, e, n, first, count));
          ASSERT_EQ(n, dim + count);
          ASSERT_EQ(EliminateTrack(p, x, e, n), dim);
          Eigen::MatrixXd cond(count, 13);
          cond << x.middleRows(dim, count), e.segment(dim, count);
          const Eigen::MatrixXd both = ReducedGram(live, dim) + cond.transpose() * cond;
          EXPECT_TRUE(full.isApprox(both, 1e-11));
        }
      }
    }
  }
}

TEST(TrackQR, SkipsDegenerateSurvivors) {
  int n = 8;
  Eigen::MatrixXd p = Eigen::MatrixXd::Ones(n, 3), x = Eigen::MatrixXd::Ones(n, 6);
  Eigen::VectorXd e = Eigen::VectorXd::Ones(n);
  EXPECT_FALSE(PrepareConditionalRows(p, x, e, n, 0, 0));
  EXPECT_FALSE(PrepareConditionalRows(p, x, e, n, -1, 4));
  EXPECT_FALSE(PrepareConditionalRows(p, x, e, n, 2, 4));
  EXPECT_EQ(n, 8);
}
}  // namespace
}  // namespace r680_vio::detail
