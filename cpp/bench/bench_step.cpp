// Per-step timing of an exported model: bench_step <model.json> [steps] [pcr|direct]
// Contacts are not generated yet (native collision is M3), so this times contact-free scenes or
// is driven from Python with injected contacts.
#include <chrono>
#include <cstdio>
#include <string>

#include "ostrich_cpu/engine.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.json [steps] [pcr|direct]\n", argv[0]);
    return 1;
  }
  const int steps = argc > 2 ? std::stoi(argv[2]) : 1000;
  ostrich_cpu::EngineConfig cfg;
  if (argc > 3 && std::string(argv[3]) == "direct") cfg.linear_solver = ostrich_cpu::LinearSolver::Direct;
  ostrich_cpu::Engine engine(ostrich_cpu::load_model(argv[1]), cfg);
  ostrich_cpu::State s = engine.model().state();
  const ostrich_cpu::Control c = engine.model().control();
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < steps; ++k) engine.step(s, c, {}, 0.01, s);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%.4f ms/step over %d steps\n", ms / steps, steps);
  return 0;
}
