#pragma once
#include <Eigen/Core>
#if !EIGEN_VERSION_AT_LEAST(3, 4, 0)
namespace Eigen {
template <typename Scalar> using Vector3 = Matrix<Scalar, 3, 1>;
}
#endif
