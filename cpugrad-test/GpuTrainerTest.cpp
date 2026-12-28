// SPDX-FileCopyrightText: 2026 Majkey25
// SPDX-License-Identifier: MIT

// Checks a mini-batch's weight gradients on the GPU against the CPU's: the convolution kernels for each number of
// channels, and the training losses

#include <array>
#include <iostream>
#include <string>

#include "GpuTestModel.h"

using namespace cpugrad;

static std::vector<float> input;
static std::vector<float> target;

template <int Channels>
bool Check(const std::string& loss)
{
	// Rounding, and for the losses, float FFTs
	constexpr double MaxModelDifference = 1e-5;
	constexpr double MaxLossDifference = 1e-3;

	GpuTestTrainerT<Channels> trainer(0, std::mt19937(123));

	trainer.SetLoss(ParseLossSpec(loss));
	trainer.SetMiniBatchTrainer(MakeGpuTestTrainer(trainer));

	const MiniBatchCheck check = trainer.CheckMiniBatchTrainer(input.data(), target.data(), input.size());
	const bool passed = (check.ModelDifference <= MaxModelDifference) && (check.LossDifference <= MaxLossDifference);

	std::cout << (passed ? "PASS  " : "FAIL  ") << Channels << " channels, " << loss << ": gradients differ by " << check.ModelDifference << " with MSE, "
		<< check.LossDifference << " with the loss (relative)" << std::endl;

	return passed;
}

// More outputs than a workgroup has threads. One sample exercises every bias write without a wide model's large buffers.
static bool CheckWideBias()
{
	constexpr int Channels = 96;
	constexpr size_t NumWeights = 2 * Channels;

	gpugrad::GpuDevice device;
	gpugrad::GpuTrainingContext context(device, 1, NumWeights, 16 + Channels + gpugrad::MaxWeightGradientFloats(1, 1, NumWeights));
	const auto gradients = context.AllocateParameters(NumWeights);
	gpugrad::GpuSpan<1> x;
	gpugrad::GpuSpan<Channels> dOutput;

	context.GetBufferArena().GetBuffer(x, 1);
	context.GetBufferArena().GetBuffer(dOutput, 1);

	const float sample = 2;
	std::array<float, Channels> values;

	for (int i = 0; i < Channels; i++)
		values[i] = (float)(i + 1);

	context.Upload(x, &sample);
	context.Upload(dOutput, values.data());
	context.Begin();
	gpugrad::RecordConvWeightGradient(x, dOutput, gradients, 1, 0, true);
	context.Submit();
	context.DownloadParameters();

	bool passed = true;

	for (int i = 0; i < Channels; i++)
		passed &= (gradients.host[i] == sample * values[i]) && (gradients.host[Channels + i] == values[i]);

	std::cout << (passed ? "PASS  " : "FAIL  ") << Channels << " output channels, weight and bias gradients" << std::endl;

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

	MakeGpuTestSignals(20 * 8192, input, target);

	bool passed = true;

	const std::string defaultLoss = "mse:1,mrstft:0.0005";

	passed &= Check<1>(defaultLoss);
	passed &= Check<2>(defaultLoss);
	passed &= Check<3>(defaultLoss);
	passed &= Check<4>(defaultLoss);
	passed &= Check<8>(defaultLoss);
	passed &= Check<16>(defaultLoss);
	passed &= CheckWideBias();

	for (const std::string loss : { "mrstft:1", "mrstft:1:sc=1", "mrstft:1:sc=1:logmag=0", "mse:1,mrstft:0.0005:sc=1:floor=-60", "esr" })
		passed &= Check<4>(loss);

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
