#include "linear_solver.h"

std::vector<double> gauss_no_pivot_solver::solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) {
    int size_n = matrix_a.size();
    std::vector<std::vector<double>> work_matrix = matrix_a;
    std::vector<double> work_vector = vector_b;

    for (int step_k = 0; step_k < size_n - 1; ++step_k) {
        if (std::abs(work_matrix[step_k][step_k]) < 1e-12) {
            throw std::runtime_error("Zero pivot detected at step " + std::to_string(step_k));
        }

        for (int row_i = step_k + 1; row_i < size_n; ++row_i) {
            double factor_m = work_matrix[row_i][step_k] / work_matrix[step_k][step_k];
            work_vector[row_i] -= factor_m * work_vector[step_k];
            for (int col_j = step_k; col_j < size_n; ++col_j) {
                work_matrix[row_i][col_j] -= factor_m * work_matrix[step_k][col_j];
            }
        }
    }

    std::vector<double> result_x(size_n);
    for (int row_i = size_n - 1; row_i >= 0; --row_i) {
        double current_sum = 0.0;
        for (int col_j = row_i + 1; col_j < size_n; ++col_j) {
            current_sum += work_matrix[row_i][col_j] * result_x[col_j];
        }
        result_x[row_i] = (work_vector[row_i] - current_sum) / work_matrix[row_i][row_i];
    }
    return result_x;
}

std::vector<double> gauss_pivot_solver::solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) {
    int size_n = matrix_a.size();
    std::vector<std::vector<double>> work_matrix = matrix_a;
    std::vector<double> work_vector = vector_b;

    for (int step_k = 0; step_k < size_n - 1; ++step_k) {
        int max_row = step_k;
        for (int row_i = step_k + 1; row_i < size_n; ++row_i) {
            if (std::abs(work_matrix[row_i][step_k]) > std::abs(work_matrix[max_row][step_k])) {
                max_row = row_i;
            }
        }
        std::swap(work_matrix[step_k], work_matrix[max_row]);
        std::swap(work_vector[step_k], work_vector[max_row]);

        for (int row_i = step_k + 1; row_i < size_n; ++row_i) {
            double factor_m = work_matrix[row_i][step_k] / work_matrix[step_k][step_k];
            work_vector[row_i] -= factor_m * work_vector[step_k];
            for (int col_j = step_k; col_j < size_n; ++col_j) {
                work_matrix[row_i][col_j] -= factor_m * work_matrix[step_k][col_j];
            }
        }
    }

    std::vector<double> result_x(size_n);
    for (int row_i = size_n - 1; row_i >= 0; --row_i) {
        double current_sum = 0.0;
        for (int col_j = row_i + 1; col_j < size_n; ++col_j) {
            current_sum += work_matrix[row_i][col_j] * result_x[col_j];
        }
        result_x[row_i] = (work_vector[row_i] - current_sum) / work_matrix[row_i][row_i];
    }
    return result_x;
}

void lu_solver::decompose(const std::vector<std::vector<double>>& matrix_a) {
    int size_n = matrix_a.size();

    matrix_l.assign(size_n, std::vector<double>(size_n, 0.0));
    matrix_u.assign(size_n, std::vector<double>(size_n, 0.0));

    for (int i = 0; i < size_n; ++i) {
        for (int j = i; j < size_n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < i; ++k) {
                sum += matrix_l[i][k] * matrix_u[k][j];
            }
            matrix_u[i][j] = matrix_a[i][j] - sum;
        }
        matrix_l[i][i] = 1.0;
        for (int j = i + 1; j < size_n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < i; ++k) {
                sum += matrix_l[j][k] * matrix_u[k][i];
            }
            if (std::abs(matrix_u[i][i]) < 1e-12) {
                throw std::runtime_error("Zero pivot in LU decomposition at row " + std::to_string(i));
            }
            matrix_l[j][i] = (matrix_a[j][i] - sum) / matrix_u[i][i];
        }
    }
}

std::vector<double> lu_solver::solve_decomposed(const std::vector<double>& vector_b) {
    int size_n = matrix_l.size();

    std::vector<double> vector_y(size_n, 0.0);
    for (int row_i = 0; row_i < size_n; ++row_i) {
        double current_sum = 0.0;
        for (int col_j = 0; col_j < row_i; ++col_j) {
            current_sum += matrix_l[row_i][col_j] * vector_y[col_j];
        }
        if (std::abs(matrix_l[row_i][row_i]) < 1e-12) {
            throw std::runtime_error("Zero diagonal in L during forward substitution");
        }
        vector_y[row_i] = (vector_b[row_i] - current_sum) / matrix_l[row_i][row_i];
    }

    std::vector<double> vector_x(size_n, 0.0);
    for (int row_i = size_n - 1; row_i >= 0; --row_i) {
        double current_sum = 0.0;
        for (int col_j = row_i + 1; col_j < size_n; ++col_j) {
            current_sum += matrix_u[row_i][col_j] * vector_x[col_j];
        }
        if (std::abs(matrix_u[row_i][row_i]) < 1e-12) {
            throw std::runtime_error("Zero diagonal in U during backward substitution");
        }
        vector_x[row_i] = (vector_y[row_i] - current_sum) / matrix_u[row_i][row_i];
    }
    return vector_x;
}

std::vector<double> lu_solver::solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) {
    decompose(matrix_a);
    return solve_decomposed(vector_b);
}