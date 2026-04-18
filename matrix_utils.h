#ifndef LINAL_LABA_MATRIX_UTILS_H
#define LINAL_LABA_MATRIX_UTILS_H

#include <vector>
#include <random>

std::vector<std::vector<double>> generate_random_matrix(int size_n, int seed_val);
std::vector<double> generate_random_vector(int size_n, int seed_val);
std::vector<std::vector<double>> generate_hilbert_matrix(int size_n);
double calculate_residual(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_x, const std::vector<double>& vector_b);
double calculate_error(const std::vector<double>& vector_x, const std::vector<double>& vector_exact);

#endif //LINAL_LABA_MATRIX_UTILS_H