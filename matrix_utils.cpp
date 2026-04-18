#include "matrix_utils.h"
#include <cmath>

std::vector<std::vector<double>> generate_random_matrix(int size_n, int seed_val) {
    std::mt19937 random_generator(seed_val);
    std::uniform_real_distribution<double> uniform_dist(-1.0, 1.0);
    std::vector<std::vector<double>> result_matrix(size_n, std::vector<double>(size_n));
    for (int row_i = 0; row_i < size_n; ++row_i) {
        for (int col_j = 0; col_j < size_n; ++col_j) {
            result_matrix[row_i][col_j] = uniform_dist(random_generator);
        }
    }
    return result_matrix;
}

std::vector<double> generate_random_vector(int size_n, int seed_val) {
    std::mt19937 random_generator(seed_val + 1);
    std::uniform_real_distribution<double> uniform_dist(-1.0, 1.0);
    std::vector<double> result_vector(size_n);
    for (int row_i = 0; row_i < size_n; ++row_i) {
        result_vector[row_i] = uniform_dist(random_generator);
    }
    return result_vector;
}

std::vector<std::vector<double>> generate_hilbert_matrix(int size_n) {
    std::vector<std::vector<double>> result_matrix(size_n, std::vector<double>(size_n));
    for (int row_i = 0; row_i < size_n; ++row_i) {
        for (int col_j = 0; col_j < size_n; ++col_j) {
            result_matrix[row_i][col_j] = 1.0 / (row_i + col_j + 1.0);
        }
    }
    return result_matrix;
}

double calculate_residual(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_x, const std::vector<double>& vector_b) {
    double max_diff = 0.0;
    int size_n = matrix_a.size();
    for (int row_i = 0; row_i < size_n; ++row_i) {
        double current_sum = 0.0;
        for (int col_j = 0; col_j < size_n; ++col_j) {
            current_sum += matrix_a[row_i][col_j] * vector_x[col_j];
        }
        max_diff = std::max(max_diff, std::abs(current_sum - vector_b[row_i]));
    }
    return max_diff;
}

double calculate_error(const std::vector<double>& vector_x, const std::vector<double>& vector_exact) {
    double diff_norm = 0.0;
    double exact_norm = 0.0;
    for (size_t iter_i = 0; iter_i < vector_x.size(); ++iter_i) {
        double current_diff = vector_x[iter_i] - vector_exact[iter_i];
        diff_norm += current_diff * current_diff;
        exact_norm += vector_exact[iter_i] * vector_exact[iter_i];
    }
    return std::sqrt(diff_norm) / std::sqrt(exact_norm);
}