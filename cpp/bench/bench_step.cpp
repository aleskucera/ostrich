// Per-step timing of an exported model, collision included, no Python:
//   bench_step <model.json> [steps] [pcr|direct] [dof=velocity ...]
// e.g. bench_step helhest.json 400 pcr 6=6 7=6 8=6 sets velocity targets on DOFs 6-8.
// Prints the median, 99th percentile and maximum per step, split into collide() and step().
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "ostrich_cpu/collision.hpp"
#include "ostrich_cpu/engine.hpp"

namespace {

void report(const char* name, std::vector<double> us) {
  std::sort(us.begin(), us.end());
  const auto at = [&](double q) { return us[static_cast<size_t>(q * (us.size() - 1))]; };
  double sum = 0.0;
  for (double x : us) sum += x;
  std::printf("  %-8s median %7.1f us   mean %7.1f us   p99 %7.1f us   max %7.1f us\n", name, at(0.5),
              sum / us.size(), at(0.99), us.back());
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ostrich_cpu;
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.json [steps] [pcr|direct] [dof=velocity ...]\n", argv[0]);
    return 1;
  }
  const int steps = argc > 2 ? std::stoi(argv[2]) : 1000;
  EngineConfig cfg;
  if (argc > 3 && std::string(argv[3]) == "direct") cfg.linear_solver = LinearSolver::Direct;
  Engine engine(load_model(argv[1]), cfg);
  State s = engine.model().state();
  Control c = engine.model().control();
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    const size_t eq = a.find('=');
    c.joint_target_vel.at(std::stoi(a.substr(0, eq))) = std::stod(a.substr(eq + 1));
  }

  using clock = std::chrono::steady_clock;
  std::vector<double> t_collide, t_step, t_total;
  size_t contacts = 0;
  for (int k = 0; k < steps; ++k) {
    const auto t0 = clock::now();
    const auto cs = collide(engine.model(), s.body_q);
    const auto t1 = clock::now();
    engine.step(s, c, cs, 0.01, s);
    const auto t2 = clock::now();
    t_collide.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    t_step.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
    t_total.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
    contacts += cs.size();
  }
  std::printf("%d steps, %.1f contacts per step on average\n", steps, double(contacts) / steps);
  report("collide", t_collide);
  report("step", t_step);
  report("total", t_total);
  return 0;
}
