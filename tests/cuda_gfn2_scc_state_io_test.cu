#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

#include "xtbloom/xtbloom.h"

namespace {

#define CHECK(test)                                                                    \
  do {                                                                                 \
    if (!(test)) {                                                                     \
      std::fprintf(stderr, "CUDA SCC state I/O failure at line %d: %s; %s\n",       \
                   __LINE__, #test, xtbloom_get_last_error());                        \
      return __LINE__;                                                                 \
    }                                                                                  \
  } while (false)

template <typename T>
xtbloom_const_buffer_t input(const std::vector<T>& values) {
  return {values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST, 0u};
}

template <typename T>
xtbloom_buffer_t output(std::vector<T>& values) {
  return {values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST, 0u};
}

xtbloom_context_t* context(xtbloom_backend_t backend) {
  xtbloom_context_options_t options{};
  if (xtbloom_context_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS) {
    return nullptr;
  }
  options.backend = backend;
  options.cpu_threads = 1;
  xtbloom_context_t* result = nullptr;
  if (xtbloom_context_create(&options, &result) != XTBLOOM_STATUS_SUCCESS) return nullptr;
  return result;
}

struct Molecule {
  std::vector<std::int32_t> numbers;
  std::vector<double> positions;
  std::vector<std::int64_t> offsets;
  std::vector<double> charges{0.0};
  std::vector<std::int32_t> unpaired{0};
  std::vector<std::int32_t> channels{1};
  std::vector<double> energies{0.0};
  std::vector<double> atomic_charges;
  std::vector<std::int32_t> iterations{-1};
  std::vector<std::uint8_t> converged{0};
  std::vector<xtbloom_status_t> statuses{XTBLOOM_STATUS_INTERNAL_ERROR};
  xtbloom_batch_t batch{};
  xtbloom_compute_options_t options{};
  xtbloom_batch_result_t result{};

  Molecule(std::vector<std::int32_t> atomic_numbers = {8, 1, 1},
           std::vector<double> coordinates = {
               0.0, 0.0, 0.0, 1.81, 0.0, 0.0, -0.45, 1.75, 0.0})
      : numbers(std::move(atomic_numbers)), positions(std::move(coordinates)),
        offsets{0, static_cast<std::int64_t>(numbers.size())},
        atomic_charges(numbers.size(), 0.0) {
    (void)xtbloom_batch_init(&batch, sizeof(batch));
    batch.batch_size = 1;
    batch.total_atoms = static_cast<std::int64_t>(numbers.size());
    batch.atom_offsets = input(offsets);
    batch.atomic_numbers = input(numbers);
    batch.positions = input(positions);
    batch.molecular_charges = input(charges);
    batch.unpaired_electrons = input(unpaired);
    batch.spin_channels = input(channels);
    (void)xtbloom_compute_options_init(&options, sizeof(options));
    options.model = XTBLOOM_MODEL_GFN2_XTB;
    options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_ATOMIC_CHARGES;
    options.max_scc_iterations = 500;
    options.charge_tolerance = 1.0e-10;
    options.energy_tolerance = 1.0e-12;
    options.electronic_temperature = 0.0;
    options.scc_start_mode = XTBLOOM_SCC_START_FRESH;
    (void)xtbloom_batch_result_init(&result, sizeof(result));
    result.energies = output(energies);
    result.atomic_charges = output(atomic_charges);
    result.scc_iterations = output(iterations);
    result.scc_converged = output(converged);
    result.per_system_status = output(statuses);
  }
};

double max_difference(const std::vector<double>& first, const std::vector<double>& second) {
  if (first.size() != second.size()) return std::numeric_limits<double>::infinity();
  double maximum = 0.0;
  for (std::size_t index = 0; index < first.size(); ++index) {
    if (!std::isfinite(first[index]) || !std::isfinite(second[index])) {
      return std::numeric_limits<double>::infinity();
    }
    maximum = std::max(maximum, std::abs(first[index] - second[index]));
  }
  return maximum;
}

int compare_default_state(xtbloom_context_t* cpu, xtbloom_context_t* gpu,
                          Molecule& molecule) {
  std::size_t shells = 0;
  for (const std::int32_t number : molecule.numbers) shells += number == 1 ? 1u : 2u;
  const std::size_t elements = shells + 9u * molecule.numbers.size();
  std::vector<double> cpu_state(elements, -11.0);
  std::vector<double> cuda_state(elements, -12.0);
  std::vector<double> residual(1, -13.0);
  xtbloom_gfn2_scc_io_t io{};
  CHECK(xtbloom_gfn2_scc_io_init(&io, sizeof(io)) == XTBLOOM_STATUS_SUCCESS);
  io.converged_state = output(cpu_state);
  io.first_residual_rms = output(residual);
  CHECK(xtbloom_compute_gfn2_scc_io(cpu, &molecule.batch, &molecule.options,
                                    &molecule.result, &io) == XTBLOOM_STATUS_SUCCESS);
  CHECK(molecule.statuses[0] == XTBLOOM_STATUS_SUCCESS && molecule.converged[0] == 1u);
  const double cpu_energy = molecule.energies[0];
  const double cpu_residual = residual[0];
  io.converged_state = output(cuda_state);
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &molecule.batch, &molecule.options,
                                    &molecule.result, &io) == XTBLOOM_STATUS_SUCCESS);
  CHECK(molecule.statuses[0] == XTBLOOM_STATUS_SUCCESS && molecule.converged[0] == 1u);
  CHECK(std::isfinite(cpu_residual) && std::isfinite(residual[0]));
  CHECK(std::abs(molecule.energies[0] - cpu_energy) <= 1.0e-8);
  CHECK(max_difference(cuda_state, cpu_state) <= 1.0e-6);
  return 0;
}

int run() {
  int device_count = 0;
  const cudaError_t devices = cudaGetDeviceCount(&device_count);
  if (devices == cudaErrorNoDevice || device_count == 0) return 77;
  CHECK(devices == cudaSuccess);
  xtbloom_context_t* cpu = context(XTBLOOM_BACKEND_CPU);
  xtbloom_context_t* gpu = context(XTBLOOM_BACKEND_CUDA);
  CHECK(cpu != nullptr && gpu != nullptr);
  Molecule water;
  constexpr std::size_t elements = 4u + 9u * 3u;
  std::vector<double> cpu_state(elements, -11.0);
  std::vector<double> cuda_state(elements, -12.0);
  std::vector<double> replay_state(elements, -13.0);
  std::vector<double> residual(1, -14.0);
  xtbloom_gfn2_scc_io_t io{};
  CHECK(xtbloom_gfn2_scc_io_init(&io, sizeof(io)) == XTBLOOM_STATUS_SUCCESS);
  io.converged_state = output(cpu_state);
  io.first_residual_rms = output(residual);
  CHECK(xtbloom_compute_gfn2_scc_io(cpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(water.statuses[0] == XTBLOOM_STATUS_SUCCESS && water.converged[0] == 1u);
  const double cpu_energy = water.energies[0];
  CHECK(std::isfinite(cpu_energy) && residual[0] > 1.0e-4);

  io.converged_state = output(cuda_state);
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(water.statuses[0] == XTBLOOM_STATUS_SUCCESS && water.converged[0] == 1u);
  CHECK(std::isfinite(water.energies[0]) && std::isfinite(residual[0]));
  CHECK(std::abs(water.energies[0] - cpu_energy) <= 1.0e-8);
  CHECK(max_difference(cuda_state, cpu_state) <= 1.0e-6);
  const double default_residual = residual[0];

  io.ordered_atomic_numbers = input(water.numbers);
  io.initial_state = input(cuda_state);
  io.converged_state = output(replay_state);
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(water.statuses[0] == XTBLOOM_STATUS_SUCCESS && water.converged[0] == 1u);
  CHECK(std::isfinite(residual[0]) && residual[0] < default_residual);
  CHECK(max_difference(replay_state, cuda_state) <= 1.0e-8);

  const double replay_residual = residual[0];
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(water.statuses[0] == XTBLOOM_STATUS_SUCCESS && water.converged[0] == 1u);
  CHECK(std::abs(residual[0] - replay_residual) <= 1.0e-10);
  CHECK(max_difference(replay_state, cuda_state) <= 1.0e-8);

  const std::vector<double> before = replay_state;
  const double before_residual = residual[0];
  const std::vector<double> before_energy = water.energies;
  const std::vector<std::int32_t> before_iterations = water.iterations;
  const std::vector<std::uint8_t> before_converged = water.converged;
  const std::vector<xtbloom_status_t> before_statuses = water.statuses;
  const std::uint32_t before_flags = water.result.flags;
  std::vector<std::int32_t> wrong_order{1, 8, 1};
  io.ordered_atomic_numbers = input(wrong_order);
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  CHECK(replay_state == before && residual[0] == before_residual);
  io.ordered_atomic_numbers = input(water.numbers);
  std::vector<double> hostile = cuda_state;
  hostile[0] = std::numeric_limits<double>::quiet_NaN();
  io.initial_state = input(hostile);
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  hostile[0] = cuda_state[0] + 0.1;
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  io.initial_state = input(cuda_state);
  io.initial_state.memory_space = XTBLOOM_MEMORY_CUDA_DEVICE;
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  io.initial_state = input(cuda_state);
  io.converged_state = output(cuda_state);
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  io.converged_state = output(replay_state);
  water.options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_NOT_SUPPORTED);
  CHECK(replay_state == before && residual[0] == before_residual);
  CHECK(water.energies == before_energy && water.iterations == before_iterations);
  CHECK(water.converged == before_converged && water.statuses == before_statuses);
  CHECK(water.result.flags == before_flags);
  water.options.scc_start_mode = XTBLOOM_SCC_START_FRESH;
  water.options.max_scc_iterations = 1;
  io.initial_state = {};
  io.ordered_atomic_numbers = {};
  CHECK(xtbloom_compute_gfn2_scc_io(gpu, &water.batch, &water.options, &water.result, &io) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(water.converged[0] == 0u && water.statuses[0] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);
  CHECK(std::all_of(replay_state.begin(), replay_state.end(),
                    [](double value) { return std::isnan(value); }));
  CHECK(std::isfinite(residual[0]));
  water.options.max_scc_iterations = 500;
  CHECK(xtbloom_compute(gpu, &water.batch, &water.options, &water.result) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(water.statuses[0] == XTBLOOM_STATUS_SUCCESS && water.converged[0] == 1u);
  CHECK(std::abs(water.energies[0] - cpu_energy) <= 1.0e-8);
  Molecule ammonia({7, 1, 1, 1},
                   {0.0, 0.0, 0.0, 1.78, 0.0, 0.0, -0.59, 1.68, 0.0,
                    -0.59, -0.84, 1.45});
  CHECK(compare_default_state(cpu, gpu, ammonia) == 0);
  Molecule methane({6, 1, 1, 1, 1},
                   {0.0, 0.0, 0.0, 1.2, 1.2, 1.2, -1.2, -1.2, 1.2,
                    -1.2, 1.2, -1.2, 1.2, -1.2, -1.2});
  CHECK(compare_default_state(cpu, gpu, methane) == 0);
  Molecule formaldehyde({6, 8, 1, 1},
                        {0.0, 0.0, 0.0, 2.3, 0.0, 0.0, -1.2, 1.7, 0.0,
                         -1.2, -1.7, 0.0});
  CHECK(compare_default_state(cpu, gpu, formaldehyde) == 0);
  xtbloom_context_destroy(gpu);
  xtbloom_context_destroy(cpu);
  return 0;
}

}  // namespace

int main() { return run(); }
