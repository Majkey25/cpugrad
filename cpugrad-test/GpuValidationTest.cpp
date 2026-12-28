// SPDX-FileCopyrightText: 2026 Majkey25
// SPDX-License-Identifier: MIT

// Checks validation on the GPU (ModelTrainerT::SetValidateOnMiniBatchTrainer()): the same training run, validated on the
// CPU and on the GPU, has to report the same losses and keep the same epoch. Covers validation sections that are shorter
// than a training window, exactly one, that end within one, and that need more than one mini-batch of windows.

#include <cmath>
#include <iostream>

#include "GpuTestModel.h"

using namespace cpugrad;

static constexpr int Channels = 4;
static constexpr size_t Epochs = 4;

using GpuModel = GpuTestModelT<gpugrad::GpuBackend, Channels>;

struct CountingGpuTrainer : gpugrad::GpuMiniBatchTrainerT<GpuModel>
{
	using GpuMiniBatchTrainerT::GpuMiniBatchTrainerT;

	void ComputeValidationOutput(float* output, AdamOptimizerT<float>& optimizer) override
	{
		GpuMiniBatchTrainerT::ComputeValidationOutput(output, optimizer);
		ValidationCalls++;
	}

	size_t ValidationCalls = 0;
};

struct Results
{
	std::vector<double> Losses;	// by epoch
	std::vector<float> BestWeights;
	size_t BestEpoch = 0;
	size_t GpuValidations = 0;
};

static Results Train(bool validateOnGpu, size_t numThreads, const std::vector<float>& input, std::vector<float>& target, size_t numValidationSamples)
{
	GpuTestTrainerT<Channels> trainer(numThreads, std::mt19937(123));

	Results results;

	const size_t windowSamples = trainer.GetTrainingSize() + trainer.GetReceptiveField();
	auto gpu = std::make_unique<CountingGpuTrainer>(std::make_unique<GpuModel>(), trainer.GetMiniBatchSize(), windowSamples, 5 * Channels * (windowSamples + 16));
	const auto& validationCalls = gpu->ValidationCalls;

	trainer.SetLoss(ParseLossSpec("mse:1,mrstft:0.0005"));
	trainer.SetMiniBatchTrainer(std::move(gpu));
	trainer.SetValidateOnMiniBatchTrainer(validateOnGpu);
	trainer.SetMaxEpochs(Epochs);

	trainer.SetEpochCallback([&](size_t epoch, double loss)
		{
			(void)epoch;

			results.Losses.push_back(loss);

			return true;
		});

	const size_t numTrainingSamples = input.size() - numValidationSamples;

	trainer.TrainModel(input.data(), target.data(), numTrainingSamples, input.data() + numTrainingSamples, target.data() + numTrainingSamples, numValidationSamples);

	results.BestWeights = trainer.GetBestWeights();
	results.BestEpoch = trainer.GetBestEpoch();
	results.GpuValidations = validationCalls;

	return results;
}

static bool Check(size_t numThreads, size_t numValidationSamples, size_t expectedGpuValidations)
{
	std::vector<float> input;
	std::vector<float> target;

	MakeGpuTestSignals((20 * 8192) + numValidationSamples, input, target);

	const Results cpu = Train(false, numThreads, input, target, numValidationSamples);
	const Results gpu = Train(true, numThreads, input, target, numValidationSamples);

	double difference = (cpu.Losses.size() == Epochs && gpu.Losses.size() == Epochs) ? 0 : INFINITY;

	for (size_t i = 0; std::isfinite(difference) && (i < Epochs); i++)
	{
		if (!std::isfinite(cpu.Losses[i]) || !std::isfinite(gpu.Losses[i]) || cpu.Losses[i] <= 0)
		{
			difference = INFINITY;
			break;
		}

		difference = std::max(difference, std::abs(gpu.Losses[i] - cpu.Losses[i]) / cpu.Losses[i]);
	}

	// Where validation runs doesn't change training, so the weights are the same to the last bit
	const bool passed = (cpu.GpuValidations == 0) && (gpu.GpuValidations == expectedGpuValidations) &&
		(difference < 1e-5) && (cpu.BestEpoch == gpu.BestEpoch) && (cpu.BestWeights == gpu.BestWeights);

	std::cout << (passed ? "PASS  " : "FAIL  ") << numValidationSamples << " validation samples, " << (numThreads ? std::to_string(numThreads) : "all") << " threads: losses differ by "
		<< difference << " (relative), best epoch " << cpu.BestEpoch << " and " << gpu.BestEpoch
		<< ", GPU validations " << cpu.GpuValidations << " and " << gpu.GpuValidations << " (expected 0 and " << expectedGpuValidations << ")" << std::endl;

	return passed;
}

int main()
{
	try
	{
		gpugrad::GpuDevice device;
		std::cout << device.GetName() << std::endl;
	}
	catch (const std::exception& e)
	{
		std::cout << "Skipped, no usable GPU: " << e.what() << std::endl;

		return 0;
	}

	GpuTestTrainerT<Channels> trainer;
	const size_t windowSamples = trainer.GetTrainingSize() + trainer.GetReceptiveField();
	std::cout << MakeGpuTestTrainer(trainer)->GetDescription() << std::endl;

	bool passed = true;

	for (const size_t numThreads : { 0, 1 })
	{
		for (const size_t numSamples : { windowSamples - 1, windowSamples, windowSamples + 1, windowSamples + (17 * 8192) + 1000 })
			passed &= Check(numThreads, numSamples, numSamples < windowSamples ? 0 : Epochs);
	}

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
