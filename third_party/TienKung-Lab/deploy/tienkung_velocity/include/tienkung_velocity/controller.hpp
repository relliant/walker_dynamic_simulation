#pragma once

#include <Eigen/Core>
#include <array>
#include <memory>
#include <string>

namespace tienkung {
using Joints = Eigen::Matrix<double, 20, 1>;
using Vec3 = Eigen::Vector3d;

// Serial joint coordinates in tienkung.xml order, radians and rad/s.
struct State {
  Joints q, dq;
  Vec3 gravity;  // unit down in the base frame
  Vec3 gyro;     // base angular velocity in the base frame
  bool valid() const;
};

class VelocityController {
 public:
  static constexpr double dt = 0.02;
  static constexpr std::array<int, 20> order{0,6,12,16,1,7,13,17,2,8,14,18,3,9,15,19,4,10,5,11};
  static constexpr double brake_rate = 3.;
  static constexpr int quiet_ticks = 60;
  static constexpr int blend_ticks = 6;
  explicit VelocityController(const std::string& model);
  ~VelocityController();
  void reset();
  // One call per 20 ms. Body-frame vx, vy (m/s), yaw rate (rad/s).
  Joints step(const State& state, const Vec3& requested);
  const Vec3& velocity() const { return speed_; }
  const char* mode() const;
  static bool ready(const State& state);

 private:
  struct Policy;
  std::unique_ptr<Policy> policy_;
  std::array<float, 750> history_{};
  Joints previous_, blend_from_;
  Vec3 speed_;
  int phase_tick_, quiet_ticks_, hold_ticks_, blend_ticks_;
  double last_error_, filtered_rate_;
  bool initial_, holding_, moving_;
};
}  // namespace tienkung
