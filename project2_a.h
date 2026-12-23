#ifndef PROJECT2_A_H
#define PROJECT2_A_H

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Provided course header files
#include "dense_linear_algebra.h"
#include "project2_a_basics.h"

// Class for a single layer in the neural network (not the input layer)

class NeuralNetworkLayer
{
public:
	// Constructor
	NeuralNetworkLayer(const unsigned& n_input,
		const unsigned& n_neuron,
		ActivationFunction* activation_function_pt)
		: N_input(n_input),
		N_neuron(n_neuron),
		Weights(n_neuron, n_input),
		Biases(n_neuron),
		Activation_function_pt(activation_function_pt)
	{}

	// Number of inputs into layer
	unsigned n_input() const
	{
		return N_input;
	}

	// Number of neurons in layer
	unsigned n_neuron() const
	{
		return N_neuron;
	}

	// Read and change the weight matrix
	DoubleMatrix& weights()
	{
		return Weights;
	}

	// Only read the weight matrix (used inside const functions)
	const DoubleMatrix& weights() const
	{
		return Weights;
	}

	// Read and change the bias vector
	DoubleVector& biases()
	{
		return Biases;
	}

	// Only read the bias vector
	const DoubleVector& biases() const
	{
		return Biases;
	}

	// Returns the pointer to this layer's activation function
	ActivationFunction* activation_function_pt() const
	{
		return Activation_function_pt;
	}

    // Evaluate layer output a = sigma(W * input + b)
	void feed_forward(const DoubleVector& input, DoubleVector& output) const
	{
		
		if (input.n() != N_input)
		{
			throw std::runtime_error(
				"ERROR: Input size does not match layer input size in feed_forward.");
		}

		
		output.resize(N_neuron);
        // Compute z_j = b_j + sum_k W(j,k) * input[k] and apply sigma
		for (unsigned j = 0; j < N_neuron; j++)
		{	
			double z = Biases[j];

			for (unsigned k = 0; k < N_input; k++)
			{
				z += Weights(j, k) * input[k];
			}
			output[j] = Activation_function_pt->sigma(z);
		}
	}

private:
	// Number of inputs coming from the previous layer
	unsigned N_input;

	// Number of neurons in this layer
	unsigned N_neuron;

	// Weight matrix for this layer (rows = N_neuron, columns = N_input)
	DoubleMatrix Weights;

	// Bias vector for this layer (length = N_neuron)
	DoubleVector Biases;

	// Non-owning pointer to activation function (managed externally)
	ActivationFunction* Activation_function_pt;
};


// Feed-forward neural network derived from NeuralNetworkBasis

class NeuralNetwork : public NeuralNetworkBasis
{
public:
	// Constructor: builds each layer in order and starts all weights and biases at 0
	NeuralNetwork(
		const unsigned& n_input,
		const std::vector<std::pair<unsigned, ActivationFunction*>>& non_input_layer)
		: N_input(n_input)
	{
		unsigned n_prev = n_input;

		for (unsigned l = 0; l < non_input_layer.size(); l++)
		{
			unsigned n_curr = non_input_layer[l].first;
			ActivationFunction* act_pt = non_input_layer[l].second;

			Layers.push_back(NeuralNetworkLayer(n_prev, n_curr, act_pt));
            // The outputs of this layer become the inputs to the next layer
			n_prev = n_curr;
		}
	}

	// Destructor
	virtual ~NeuralNetwork() {}

	



    // Runs an input through every layer of the network to get the final output
	void feed_forward(const DoubleVector& input,
		DoubleVector& output) const override
	{
		if (input.n() != N_input)
		{
			throw std::runtime_error(
				"ERROR: Input vector size does not match network input size.");
		}

		DoubleVector current_input = input;
		DoubleVector current_output;

		for (unsigned l = 0; l < Layers.size(); l++)
		{
			Layers[l].feed_forward(current_input, current_output);

			current_input = current_output;
		}

		output = current_output;
	}

	// Helper function: fills weights and biases with simple known numbers for testing
	void initialise_parameters_for_test()
	{
		for (unsigned l = 0; l < Layers.size(); l++)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			unsigned n_input = Layers[l].n_input();

			DoubleVector& b = Layers[l].biases();
			DoubleMatrix& W = Layers[l].weights();

			for (unsigned j = 0; j < n_neuron; j++)
			{
				b[j] = 0.1 * (j + 1);
				for (unsigned k = 0; k < n_input; k++)
				{
					W(j, k) = 0.1 * (j + 1) + 0.2 * (k + 1);
				}
			}
		}
	}

    // Calculates the cost for one input and one target output
	double cost(const DoubleVector& input,
		const DoubleVector& target_output) const override
	{

		DoubleVector output;
		feed_forward(input, output);

		if (output.n() != target_output.n()) {
			throw std::runtime_error(
				"ERROR: Target output size does not match network output size in cost.");
		}

		double sum_sq = 0.0;
		for (unsigned j = 0; j < output.n(); j++) {
			double diff = target_output[j] - output[j];
			sum_sq += diff * diff;
		}

		// Multiply by 0.5 from the cost formula
		return 0.5 * sum_sq;
	}

	// Calculates the average cost across all training data
	double cost_for_training_data(
		const std::vector<std::pair<DoubleVector, DoubleVector>> training_data)
		const override
	{
		unsigned n_data = training_data.size();

		if (n_data == 0)
		{
			throw std::runtime_error(
				"ERROR: Training data is empty in cost_for_training_data.");
		}

		// Add up the single-point cost for every training pair
		double total_cost = 0.0;
		for (unsigned i = 0; i < n_data; i++)
		{
			total_cost += cost(training_data[i].first, training_data[i].second);
		}

		return total_cost / n_data;
	}

    // Saves the network weights, biases, and layer info to a file
	void write_parameters_to_disk(const std::string& filename) const override
	{
		std::ofstream outfile(filename.c_str());

		if (!outfile.is_open())
		{
			throw std::runtime_error(
				"ERROR: Could not open file for writing: " + filename);
		}

		// Loop over every non-input layer and write its data in the required format
		for (unsigned l = 0; l < Layers.size(); l++)
		{
			outfile << Layers[l].activation_function_pt()->name() << std::endl;

			outfile << Layers[l].n_input() << std::endl;
			outfile << Layers[l].n_neuron() << std::endl;

			Layers[l].biases().output(outfile);
			Layers[l].weights().output(outfile);
		}

		outfile.close();
	}

	// Loads the network weights, biases, and layer info from a file
	void read_parameters_from_disk(const std::string& filename) override
	{
		std::ifstream infile(filename.c_str());

		if (!infile.is_open())
		{
			throw std::runtime_error(
				"ERROR: Could not open file for reading: " + filename);
		}

		// Loop over every non-input layer and read its data
		for (unsigned l = 0; l < Layers.size(); l++)
		{
			// Read the activation function name and layer sizes from the file
			std::string act_name;
			unsigned n_in_read = 0;
			unsigned n_neuron_read = 0;

			infile >> act_name;
			infile >> n_in_read;
			infile >> n_neuron_read;


			if (infile.fail()) {			
				throw std::runtime_error(
					"ERROR: File ended early or has bad format in layer " +
					std::to_string(l));
			}

			if (act_name != Layers[l].activation_function_pt()->name()) {
				throw std::runtime_error(
					"ERROR: Activation function mismatch in layer " +
					std::to_string(l));
			}

			if (n_in_read != Layers[l].n_input()) {
				throw std::runtime_error(
					"ERROR: Number of inputs mismatch in layer " +
					std::to_string(l));
			}

			if (n_neuron_read != Layers[l].n_neuron()) {
				throw std::runtime_error(
					"ERROR: Number of neurons mismatch in layer " +
					std::to_string(l));
			}

			Layers[l].biases().read(infile);
			Layers[l].weights().read(infile);

			if (infile.fail())
			{
				throw std::runtime_error(
					"ERROR: Failed while reading biases or weights in layer " +
					std::to_string(l));
			}
		}

		// Check if there is any extra data left over (e.g. file has too many layers)
		std::string extra_data;
		if (infile >> extra_data)
		{
			throw std::runtime_error(
				"ERROR: Parameter file has more data than this network.");
		}

		infile.close();
	}

    // Computes the cost derivatives for one training pair using finite-differencing
	// dC_db[l][j] stores dC/db_j for non-input layer l
	// dC_dW[l](j, k) stores dC/dW_jk for non-input layer l
	void compute_gradients_fd(
		const DoubleVector& input,
		const DoubleVector& target_output,
		std::vector<DoubleVector>& dC_db,
		std::vector<DoubleMatrix>& dC_dW,
		const double& fd_step = 1.0e-7)
	{
		// Clear any old gradient data and make space for every non-input layer
		dC_db.clear();
		dC_dW.clear();
		for (unsigned l = 0; l < Layers.size(); l++)
		{
			dC_db.push_back(DoubleVector(Layers[l].n_neuron()));
			dC_dW.push_back(DoubleMatrix(Layers[l].n_neuron(), Layers[l].n_input()));
		}

		// // Baseline cost before perturbation
		double base_cost = cost(input, target_output);

		for (unsigned l = 0; l < Layers.size(); l++)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			unsigned n_input = Layers[l].n_input();

			DoubleVector& b = Layers[l].biases();
			DoubleMatrix& W = Layers[l].weights();

			// Find the derivative with respect to each bias
			for (unsigned j = 0; j < n_neuron; j++)
			{
				double orig_val = b[j];
				b[j] = orig_val + fd_step;
				double plus_cost = cost(input, target_output);

				b[j] = orig_val;

				dC_db[l][j] = (plus_cost - base_cost) / fd_step;
			}

			// Find the derivative with respect to each weight
			for (unsigned j = 0; j < n_neuron; j++)
			{
				for (unsigned k = 0; k < n_input; k++)
				{

					double orig_val = W(j, k);
					W(j, k) = orig_val + fd_step;
					double plus_cost = cost(input, target_output);

					W(j, k) = orig_val;

					dC_dW[l](j, k) = (plus_cost - base_cost) / fd_step;
				}
			}
		}
	}

    // Computes the cost derivatives for one training pair using back-propagation
	// dC_db[l][j] stores dC/db_j for non-input layer l
	// dC_dW[l](j, k) stores dC/dW_jk for non-input layer l
	void compute_gradients_backprop(
		const DoubleVector& input,
		const DoubleVector& target_output,
		std::vector<DoubleVector>& dC_db,
		std::vector<DoubleMatrix>& dC_dW) const
	{
		unsigned n_layers = Layers.size();


		dC_db.clear();
		dC_dW.clear();
		for (unsigned l = 0; l < n_layers; l++)
		{
			dC_db.push_back(DoubleVector(Layers[l].n_neuron()));
			dC_dW.push_back(DoubleMatrix(Layers[l].n_neuron(), Layers[l].n_input()));
		}

		// Step 1: Forward pass, saving every z and a along the way
		// a_list[0] holds the network input; a_list[l + 1] holds the output of Layers[l]
		std::vector<DoubleVector> z_list;
		std::vector<DoubleVector> a_list;
		a_list.push_back(input);

		for (unsigned l = 0; l < n_layers; l++)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			unsigned n_input = Layers[l].n_input();
			const DoubleVector& b = Layers[l].biases();
			const DoubleMatrix& W = Layers[l].weights();
			ActivationFunction* act_pt = Layers[l].activation_function_pt();

			DoubleVector z(n_neuron);
			DoubleVector a(n_neuron);

			for (unsigned j = 0; j < n_neuron; j++)
			{
				// Weighted sum plus bias: z_j = b_j + sum_k W(j, k) * a_prev[k]
				double val = b[j];
				for (unsigned k = 0; k < n_input; k++)
				{
					val += W(j, k) * a_list[l][k];
				}
				z[j] = val;
				a[j] = act_pt->sigma(val);
			}

			z_list.push_back(z);
			a_list.push_back(a);
		}

		// Make space for the error vector delta in each non-input layer
		std::vector<DoubleVector> delta;
		for (unsigned l = 0; l < n_layers; l++)
		{
			delta.push_back(DoubleVector(Layers[l].n_neuron()));
		}

		// Step 2: Error vector delta for the final (output) layer
		unsigned last = n_layers - 1;
		unsigned n_out = Layers[last].n_neuron();
		ActivationFunction* last_act_pt = Layers[last].activation_function_pt();

		for (unsigned j = 0; j < n_out; j++)
		{
			double dsig = last_act_pt->dsigma(z_list[last][j]);
			delta[last][j] = dsig * (a_list[n_layers][j] - target_output[j]);
		}

		// Step 3: Move backwards through the hidden layers to find the other deltas
	
		for (int l = static_cast<int>(n_layers) - 2; l >= 0; l--)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			unsigned n_next = Layers[l + 1].n_neuron();
			const DoubleMatrix& W_next = Layers[l + 1].weights();
			ActivationFunction* act_pt = Layers[l].activation_function_pt();

			for (unsigned j = 0; j < n_neuron; j++)
			{
				// Multiply transpose of W_next by delta[l + 1]

				double sum = 0.0;
				for (unsigned m = 0; m < n_next; m++)
				{
					sum += W_next(m, j) * delta[l + 1][m];
				}

				delta[l][j] = act_pt->dsigma(z_list[l][j]) * sum;
			}
		}

		// Step 4: Turn the deltas into the bias and weight derivatives
		for (unsigned l = 0; l < n_layers; l++)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			unsigned n_input = Layers[l].n_input();

			for (unsigned j = 0; j < n_neuron; j++)
			{
				// dC/db_j = delta_j
				dC_db[l][j] = delta[l][j];

				// dC/dW_jk = delta_j * a_prev[k]
				for (unsigned k = 0; k < n_input; k++)
				{
					dC_dW[l](j, k) = delta[l][j] * a_list[l][k];
				}
			}
		}
	}

    // Baseline SGD training (Algorithm 2: separate gradient and update steps)
	void train_basic(
		const std::vector<std::pair<DoubleVector, DoubleVector>>& training_data,
		const double& learning_rate,
		const double& tol_training,
		const unsigned& max_iter,
		const std::string& convergence_history_file_name = "")
	{
		unsigned n_data = training_data.size();
		if (n_data == 0)
		{
			throw std::runtime_error(
				"ERROR: Training data is empty in train.");
		}

		// Uniform index distribution over training samples
		std::uniform_int_distribution<unsigned> index_dist(0, n_data - 1);


		bool write_history = (convergence_history_file_name != "");
		std::ofstream history_file;
		if (write_history)
		{
			history_file.open(convergence_history_file_name.c_str());
			if (!history_file.is_open())
			{
				throw std::runtime_error(
					"ERROR: Could not open convergence history file: " +
					convergence_history_file_name);
			}
		}

		// Check the starting cost before doing any updates
		double current_cost = cost_for_training_data(training_data);
		if (write_history)
		{
			history_file << 0 << " " << current_cost << std::endl;
		}

		if (current_cost < tol_training) {
			if (write_history) {
				history_file.close();
			}
			return;
		}

		std::vector<DoubleVector> dC_db;
		std::vector<DoubleMatrix> dC_dW;

		// Only check total cost every 1000 updates because checking all N points is slow
		const unsigned check_interval = 1000;

		// Main stochastic gradient descent loop
		for (unsigned iter = 1; iter <= max_iter; iter++)
		{
			unsigned idx = index_dist(RandomNumber::Random_number_generator);

			// Step 6: Compute the gradients for that single training pair
			compute_gradients_backprop(
				training_data[idx].first,
				training_data[idx].second,
				dC_db,
				dC_dW);

			// Step 7: Update every bias and weight in every non-input layer
			for (unsigned l = 0; l < Layers.size(); l++)
			{
				unsigned n_neuron = Layers[l].n_neuron();
				unsigned n_input = Layers[l].n_input();
				DoubleVector& b = Layers[l].biases();
				DoubleMatrix& W = Layers[l].weights();

				for (unsigned j = 0; j < n_neuron; j++)
				{
					b[j] -= learning_rate * dC_db[l][j];
					for (unsigned k = 0; k < n_input; k++)
					{
						W(j, k) -= learning_rate * dC_dW[l](j, k);
					}
				}
			}

			// Step 8: Periodically check the total cost and stop if below target
			if (iter % check_interval == 0 || iter == max_iter)
			{
				current_cost = cost_for_training_data(training_data);

				if (write_history)
				{
					history_file << iter << " " << current_cost << std::endl;
				}

				if (current_cost < tol_training)
				{
					break;
				}
			}
		}

		if (write_history)
		{
			history_file.close();
		}
	}

    // Optimised training function: interlaces back-propagation (Step 6)
	// with in-place weight and bias updates (Step 7) to speed up training
	void train(
		const std::vector<std::pair<DoubleVector, DoubleVector>>& training_data,
		const double& learning_rate,
		const double& tol_training,
		const unsigned& max_iter,
		const std::string& convergence_history_file_name = "") override
	{
		unsigned n_data = training_data.size();
		if (n_data == 0) {
			throw std::runtime_error(
				"ERROR: Training data is empty in train.");
		}

		unsigned n_layers = Layers.size();

		// Random picker for choosing one training point per iteration
		std::uniform_int_distribution<unsigned> index_dist(0, n_data - 1);


		bool write_history = (convergence_history_file_name != "");
		std::ofstream history_file;
		if (write_history) {
			history_file.open(convergence_history_file_name.c_str());
			if (!history_file.is_open()) {
				throw std::runtime_error(
					"ERROR: Could not open convergence history file: " +
					convergence_history_file_name);
			}
		}

		// Check the starting cost before doing any updates
		double current_cost = cost_for_training_data(training_data);
		if (write_history) {
			history_file << 0 << " " << current_cost << std::endl;
		}

		if (current_cost < tol_training) {
			if (write_history)
			{
				history_file.close();
			}
			return;
		}

		// Pre-allocate small 1D workspace vectors only once before the main loop

		std::vector<DoubleVector> z_list;
		std::vector<DoubleVector> a_list;
		std::vector<DoubleVector> delta_list;

		a_list.push_back(DoubleVector(N_input));
		for (unsigned l = 0; l < n_layers; l++)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			z_list.push_back(DoubleVector(n_neuron));
			a_list.push_back(DoubleVector(n_neuron));
			delta_list.push_back(DoubleVector(n_neuron));
		}

		const unsigned check_interval = 1000;
		unsigned last = n_layers - 1;

		// Main stochastic gradient descent loop
		for (unsigned iter = 1; iter <= max_iter; iter++)
		{
			unsigned idx = index_dist(RandomNumber::Random_number_generator);
			const DoubleVector& x_in = training_data[idx].first;
			const DoubleVector& y_target = training_data[idx].second;

			for (unsigned k = 0; k < N_input; k++)
			{
				a_list[0][k] = x_in[k];
			}

			// Forward pass: compute and store z and a for every layer
			for (unsigned l = 0; l < n_layers; l++)
			{
				unsigned n_neuron = Layers[l].n_neuron();
				unsigned n_input = Layers[l].n_input();
				const DoubleVector& b = Layers[l].biases();
				const DoubleMatrix& W = Layers[l].weights();
				ActivationFunction* act_pt = Layers[l].activation_function_pt();

				for (unsigned j = 0; j < n_neuron; j++)
				{
					double val = b[j];
					for (unsigned k = 0; k < n_input; k++)
					{
						val += W(j, k) * a_list[l][k];
					}
					z_list[l][j] = val;
					a_list[l + 1][j] = act_pt->sigma(val);
				}
			}

			// Compute error vector delta for the final (output) layer
			unsigned n_out = Layers[last].n_neuron();
			ActivationFunction* last_act_pt = Layers[last].activation_function_pt();
			for (unsigned j = 0; j < n_out; j++)
			{
				double dsig = last_act_pt->dsigma(z_list[last][j]);
				delta_list[last][j] = dsig * (a_list[n_layers][j] - y_target[j]);
			}

			// Interlaced backward pass + in-place parameter updates
			for (int l = static_cast<int>(n_layers) - 1; l >= 0; l--)
			{
				unsigned n_neuron = Layers[l].n_neuron();
				unsigned n_input = Layers[l].n_input();
				DoubleVector& b = Layers[l].biases();
				DoubleMatrix& W = Layers[l].weights();

				// Step A: If there is a previous layer, compute its delta first
				// using the OLD (un-updated) weights of layer l
				if (l > 0)
				{
					ActivationFunction* prev_act_pt =
						Layers[l - 1].activation_function_pt();

					for (unsigned k = 0; k < n_input; k++) {
						double sum = 0.0;
						for (unsigned j = 0; j < n_neuron; j++) {
							sum += W(j, k) * delta_list[l][j];
						}
						delta_list[l - 1][k] =
							prev_act_pt->dsigma(z_list[l - 1][k]) * sum;
					}
				}

				// Step B: Now layer l's old weights are no longer needed, so
				// update b and W for layer l immediately in place
				for (unsigned j = 0; j < n_neuron; j++) {
					double step = learning_rate * delta_list[l][j];
					b[j] -= step;
					for (unsigned k = 0; k < n_input; k++) {
						W(j, k) -= step * a_list[l][k];
					}
				}
			}

			// Periodically check the total cost and stop if below target
			if (iter % check_interval == 0 || iter == max_iter)
			{
				current_cost = cost_for_training_data(training_data);

				if (write_history)
				{
					history_file << iter << " " << current_cost << std::endl;
				}

				if (current_cost < tol_training)
				{
					break;
				}
			}
		}

		if (write_history)
		{
			history_file.close();
		}
	}


	void initialise_parameters(const double& mean,
		const double& std_dev) override
	{
		// Set up a normal distribution with the given mean and standard deviation
		std::normal_distribution<> normal_dist(mean, std_dev);

		// Loop over every non-input layer in the network
		for (unsigned l = 0; l < Layers.size(); l++)
		{
			unsigned n_neuron = Layers[l].n_neuron();
			unsigned n_input = Layers[l].n_input();

			DoubleVector& b = Layers[l].biases();
			DoubleMatrix& W = Layers[l].weights();

			for (unsigned j = 0; j < n_neuron; j++)
			{
				b[j] = normal_dist(RandomNumber::Random_number_generator);
			}

			for (unsigned j = 0; j < n_neuron; j++)
			{
				for (unsigned k = 0; k < n_input; k++)
				{
					W(j, k) = normal_dist(RandomNumber::Random_number_generator);
				}
			}
		}
	}

	// Helper function: prints all weights and biases to the screen for checking
	void print_parameters() const
	{
		for (unsigned l = 0; l < Layers.size(); l++)
		{
			std::cout << "--- Non-input layer " << l << " ---" << std::endl;
			std::cout << "Biases:" << std::endl;
			Layers[l].biases().output();
			std::cout << "Weights:" << std::endl;
			Layers[l].weights().output();
		}
	}

private:

	unsigned N_input;

	std::vector<NeuralNetworkLayer> Layers;
};

#endif