#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "tienkung_velocity/controller.hpp"

namespace py = pybind11;
using namespace tienkung;
PYBIND11_MODULE(tienkung_velocity, m) {
  m.attr("control_period_s") = VelocityController::dt;
  m.attr("policy_order") = py::cast(VelocityController::order);
  m.attr("brake_rate") = VelocityController::brake_rate;
  m.attr("quiet_ticks") = VelocityController::quiet_ticks;
  m.attr("blend_ticks") = VelocityController::blend_ticks;
  py::class_<VelocityController>(m, "VelocityController")
      .def(py::init<const std::string&>(), py::arg("model"))
      .def("reset", &VelocityController::reset)
      .def_property_readonly("mode", &VelocityController::mode)
      .def_property_readonly("velocity", &VelocityController::velocity, py::return_value_policy::copy)
      .def("step", [](VelocityController& self, const Joints& q, const Joints& dq,
                      const Vec3& gravity, const Vec3& gyro, const Vec3& cmd) {
        return self.step({q, dq, gravity, gyro}, cmd);
      }, py::arg("q"), py::arg("dq"), py::arg("gravity"), py::arg("gyro"), py::arg("cmd"));
}
