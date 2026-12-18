#include "tienkung_velocity/controller.hpp"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tienkung {
namespace {
const Joints nominal = (Joints() << 0,-.5,0,1,-.5,0, 0,-.5,0,1,-.5,0,
                                   0,.1,0,-.3, 0,-.1,0,-.3).finished();
const Joints lower = (Joints() << -.79,-2.79,-1.04,0,-1.22,-.4363, -.79,-2.79,-1.04,0,-1.22,-.4363,
                                  -2.96,-.2618,-2.96,-2.61, -2.96,-3.4,-2.96,-2.61).finished();
const Joints upper = (Joints() << .79,2.09,1.04,2.39,.5236,.4363, .79,2.09,1.04,2.39,.5236,.4363,
                                  2.96,3.4,2.96,.261, 2.96,.2618,2.96,.261).finished();
// Flat floor, symmetric stance. Reference + gravity torque / joint stiffness,
// using the Lite MJCF and equal load on both feet. These are PD targets, not q.
const Joints standing = (Joints() << -.02878,-.13911,0,.26284,-.01619,0, .02833,-.13911,0,.26284,-.01619,0,
                                     -.00709,.14319,.00740,-.3211, -.00709,-.14319,-.00740,-.3211).finished();

// First-order change of COM x relative to the ankle midpoint (metres).
// Linearized at hip=-0.14, knee=0.28 with the arms in the nominal pose.
double foreAftError(const State& state) {
  const auto& q = state.q;
  return .83248 * std::asin(std::clamp(state.gravity.x(), -1., 1.))
       + .33534 * (q[1]+q[7]+.28) + .18364 * (q[3]+q[9]-.56)
       - .00054 * (q[4]+q[10]+.28) - .00766 * (q[12]+q[16])
       - .00172 * (q[15]+q[19]+.6);
}
}  // namespace

struct VelocityController::Policy {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "tienkung_walk"};
  Ort::Session session{nullptr};
  Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<float, 20> out{};
  Ort::Value input{nullptr}, output{nullptr};

  Policy(const std::string& path, std::array<float, 750>& data) {
    Ort::SessionOptions opt;
    opt.SetIntraOpNumThreads(1);
    opt.SetInterOpNumThreads(1);
    session = Ort::Session(env, path.c_str(), opt);
    const int64_t in_shape[]{750}, out_shape[]{20};
    input = Ort::Value::CreateTensor<float>(cpu, data.data(), data.size(), in_shape, 1);
    output = Ort::Value::CreateTensor<float>(cpu, out.data(), out.size(), out_shape, 1);
    infer();  // validate the model interface and warm up outside the control loop
  }
  void infer() {
    const char* inputs[]{"obs"};
    const char* outputs[]{"action"};
    session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, &output, 1);
  }
};

bool State::valid() const {
  return q.allFinite() && dq.allFinite() && gravity.allFinite() && gyro.allFinite()
      && std::abs(gravity.norm()-1.) < .02 && gravity.z() < -.8 && gyro.norm() < 5.
      && (q.array() > lower.array()-.12).all() && (q.array() < upper.array()+.12).all()
      && dq.cwiseAbs().maxCoeff() < 25.;
}

bool VelocityController::ready(const State& state) {
  return state.valid() && state.gravity.z() < -.995 && state.gyro.norm() < .3
      && state.dq.cwiseAbs().maxCoeff() < .5 && std::abs(foreAftError(state)) < .035
      && (state.q-standing).cwiseAbs().maxCoeff() < .36;
}

VelocityController::VelocityController(const std::string& model) {
  policy_ = std::make_unique<Policy>(model, history_);
  reset();
}
VelocityController::~VelocityController() = default;
void VelocityController::reset() {
  history_.fill(0);
  previous_ = blend_from_ = standing;
  speed_.setZero();
  phase_tick_ = quiet_ticks_ = hold_ticks_ = 0;
  blend_ticks_ = 30;
  last_error_ = filtered_rate_ = 0.;
  initial_ = holding_ = true;
  moving_ = false;
}

const char* VelocityController::mode() const {
  if (initial_ || (holding_ && hold_ticks_ < blend_ticks_)) return "settling";
  if (holding_) return "standing";
  return moving_ ? "walking" : "braking";
}

Joints VelocityController::step(const State& s, const Vec3& requested) {
  if (!s.valid() || !requested.allFinite()) throw std::invalid_argument("invalid feedback or velocity");
  if (initial_) {
    if (!ready(s)) throw std::invalid_argument("start upright with both feet supported and joints near stand");
    previous_ = blend_from_ = s.q;
    initial_ = false;
  }
  Vec3 target = requested.cwiseMax(Vec3(-.4,-.3,-.6)).cwiseMin(Vec3(.8,.3,.6));
  if (holding_ && hold_ticks_ < blend_ticks_) target.setZero();
  // Hysteresis prevents joystick noise from restarting a stopped gait.
  if (target.cwiseAbs().maxCoeff() < (moving_ ? .025 : .05)) target.setZero();
  moving_ = !target.isZero(0.);
  const double change = (moving_ ? 1. : brake_rate) * dt;
  speed_ += (target-speed_).cwiseMin(change).cwiseMax(-change);
  quiet_ticks_ = speed_.isZero(1e-8) ? std::min(quiet_ticks_+1, 1000) : 0;
  const double error = foreAftError(s);
  // Rephase the clock features on takeoff. Otherwise a random wait at rest
  // chooses the first swing, sometimes producing a large sideways lurch.
  if (moving_ && holding_) {
    phase_tick_ = 14;
    for (int i=1; i<10; ++i) {
      const double a = 6.283185307179586*(.38+(phase_tick_-10+i)*dt/.85);
      auto* frame = history_.data()+75*i;
      frame[69] = std::sin(a); frame[70] = -frame[69];
      frame[71] = std::cos(a); frame[72] = -frame[71];
    }
  }
  // The 0.85 s gait repeats after 85 policy samples (two cycles).
  const double left = std::fmod(.38 + phase_tick_ * dt / .85, 1.);
  const double phase = std::fmod(left, .5);
  if (moving_) holding_ = false;
  // Wait for braking to finish, then enter near double support. Phase is a
  // proxy for contact, so also reject a flexed swing knee or an offset COM.
  if (!holding_ && quiet_ticks_ >= quiet_ticks && phase > .458 && phase < .493
      && std::max(s.q[3],s.q[9]) < .41 && std::abs(error) < .027) {
    holding_ = true;
    hold_ticks_ = 0;
    blend_ticks_ = blend_ticks;
    blend_from_ = previous_;
  }
  std::move(history_.begin()+75, history_.end(), history_.begin());
  float* obs = history_.data()+675;
  for (int i=0; i<3; ++i) {
    obs[i] = s.gyro[i];
    obs[3+i] = s.gravity[i];
    obs[6+i] = speed_[i];
  }
  for (int i=0; i<20; ++i) {
    const int j = order[i];
    obs[9+i] = s.q[j]-nominal[j];
    obs[29+i] = s.dq[j];
    obs[49+i] = (previous_[j]-nominal[j])/.25;
  }
  const double angle = 6.283185307179586*left;
  obs[69] = std::sin(angle); obs[70] = -obs[69];
  obs[71] = std::cos(angle); obs[72] = -obs[71];
  obs[73] = obs[74] = .38f;
  phase_tick_ = (phase_tick_+1)%85;

  Joints u;
  if (holding_) {
    if (hold_ticks_ == 0) { last_error_ = error; filtered_rate_ = 0.; }
    filtered_rate_ += .3*((error-last_error_)/dt-filtered_rate_);
    last_error_ = error;
    u = standing;
    const double correction = std::clamp(23.*error + 5.*filtered_rate_, -.8, .5);
    u[4] += correction;
    u[10] += correction;
    hold_ticks_ = std::min(hold_ticks_+1, blend_ticks_);
    u = blend_from_ + (u-blend_from_)*(double(hold_ticks_)/blend_ticks_);
  } else {
    policy_->infer();
    for (int i=0; i<20; ++i) u[order[i]] = nominal[order[i]] + .25*policy_->out[i];
  }
  if (!u.allFinite()) throw std::runtime_error("non-finite policy target");
  // Bound the target change across policy/stance handovers (rad per sample).
  previous_ += (u.cwiseMax(lower).cwiseMin(upper)-previous_).cwiseMin(.22).cwiseMax(-.22);
  return previous_;
}
}  // namespace tienkung
