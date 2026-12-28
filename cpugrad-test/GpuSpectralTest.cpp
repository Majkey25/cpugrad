// SPDX-FileCopyrightText: 2026 Majkey25
// SPDX-License-Identifier: MIT

#include <iostream>

#include "GpuTestModel.h"

using namespace cpugrad;

int main()
{
	bool timestamps;

	try
	{
		gpugrad::GpuDevice device;

		std::cout << device.GetName() << std::endl;
		timestamps = device.HasTimestamps();
	}
	catch (const std::exception& e)
	{
		std::cout << "Skipped, no usable GPU: " << e.what() << std::endl;
		return 0;
	}

	GpuTestTrainerT<4> trainer(0, std::mt19937(123));
	auto gpu = MakeGpuTestTrainer(trainer);

	// Gradient agreement alone also passes when the loss falls back to the CPU.
	if (!timestamps)
		std::cout << "No GPU timestamps, checking gradients only" << std::endl;

	gpu->SetKernelTiming(timestamps);
	const auto& kernels = gpu->GetKernelTimes();
	trainer.SetLoss(ParseLossSpec("mrstft:1:sc=1:logmag=0"));
	trainer.SetMiniBatchTrainer(std::move(gpu));

	std::vector<float> input, target;
	MakeGpuTestSignals(3 * trainer.GetTrainingSize(), input, target);	// a short mini-batch

	const MiniBatchCheck check = trainer.CheckMiniBatchTrainer(input.data(), target.data(), input.size());
	const bool dispatched = kernels.contains("mrstft_norms");
	const bool passed = (!timestamps || dispatched) && (check.ModelDifference <= 1e-5) && (check.LossDifference <= 1e-3);

	if (timestamps && !dispatched)
		std::cout << "Missing mrstft_norms dispatch" << std::endl;

	std::cout << (passed ? "PASS  " : "FAIL  ") << "Spectral convergence: gradients differ by " << check.LossDifference << " (relative)" << std::endl;

	return passed ? 0 : 1;
}
