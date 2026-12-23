#include "project2_a.h"

// Helper function that times both train_basic and interlaced train on the same problem
void benchmark_interlacing(
	const std::string& label,
	const unsigned& n_input,
	const std::vector<unsigned>& layer_sizes,
	const std::vector<std::pair<DoubleVector, DoubleVector>>& training_data,
	const unsigned& n_iter,
	ActivationFunction* act_pt)
{
	std::vector<std::pair<unsigned, ActivationFunction*>> non_input_layer;
	for (unsigned i = 0; i < layer_sizes.size(); i++)
	{
		non_input_layer.push_back(std::make_pair(layer_sizes[i], act_pt));
	}

	// Baseline train_basic (separate Steps 6 and 7)
	RandomNumber::Random_number_generator.seed(12345);
	NeuralNetwork net_basic(n_input, non_input_layer);
	net_basic.initialise_parameters(0.0, 0.1);

	std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();
	net_basic.train_basic(training_data, 0.01, 0.0, n_iter);
	std::chrono::steady_clock::time_point t_end = std::chrono::steady_clock::now();
	double time_basic = std::chrono::duration<double>(t_end - t_start).count();
	double cost_basic = net_basic.cost_for_training_data(training_data);

	// Interlaced train
	RandomNumber::Random_number_generator.seed(12345);
	NeuralNetwork net_fast(n_input, non_input_layer);
	net_fast.initialise_parameters(0.0, 0.1);

	t_start = std::chrono::steady_clock::now();
	net_fast.train(training_data, 0.01, 0.0, n_iter);
	t_end = std::chrono::steady_clock::now();
	double time_fast = std::chrono::duration<double>(t_end - t_start).count();
	double cost_fast = net_fast.cost_for_training_data(training_data);

	double speedup = time_basic / time_fast;
	double cost_diff = std::fabs(cost_basic - cost_fast);

	std::cout << label
		<< " | Basic: " << time_basic << " s"
		<< " | Interlaced: " << time_fast << " s"
		<< " | Speedup: " << speedup << "x"
		<< " | Cost diff: " << cost_diff << std::endl;
}

int main()
{
	TanhActivationFunction tanh_act;

	// Load the spiral dataset (1000 points)
	std::vector<std::pair<unsigned, ActivationFunction*>> dummy;
	dummy.push_back(std::make_pair(1, &tanh_act));
	NeuralNetwork helper(2, dummy);

	std::vector<std::pair<DoubleVector, DoubleVector>> spiral_data;
	helper.read_training_data("spiral_training_data.dat", spiral_data);

	std::cout << "=== Task 4: Interlaced vs. Separate SGD Benchmark ===" << std::endl;

	// Test on the 3 spiral widths for 1,000,000 iterations each
	// (tol = 0.0 ensures both versions run the exact same number of iterations)
	std::vector<unsigned> s1 = {4, 4, 1};
	benchmark_interlacing("(2,4,4,1)  ", 2, s1, spiral_data, 1000000, &tanh_act);

	std::vector<unsigned> s2 = {8, 8, 1};
	benchmark_interlacing("(2,8,8,1)  ", 2, s2, spiral_data, 1000000, &tanh_act);

	std::vector<unsigned> s3 = {16, 16, 1};
	benchmark_interlacing("(2,16,16,1)", 2, s3, spiral_data, 1000000, &tanh_act);

	// Wider architectures with reduced iteration counts
	std::vector<unsigned> s4 = {32, 32, 1};
	benchmark_interlacing("(2,32,32,1)", 2, s4, spiral_data, 500000, &tanh_act);

	std::vector<unsigned> s5 = {64, 64, 1};
	benchmark_interlacing("(2,64,64,1)", 2, s5, spiral_data, 200000, &tanh_act);

	return 0;
}