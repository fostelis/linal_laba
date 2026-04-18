#include <iostream>
#include <chrono>
#include "linear_solver.h"
#include "matrix_utils.h"

void run_experiment_single_system() {
    std::vector<int> sizes = {100, 200, 500};
    int fixed_seed = 42;

    for (int size_n : sizes) {
        auto matrix_a = generate_random_matrix(size_n, fixed_seed);
        auto vector_b = generate_random_vector(size_n, fixed_seed);

        gauss_no_pivot_solver solver_gauss;
        auto start_time = std::chrono::high_resolution_clock::now();
        solver_gauss.solve(matrix_a, vector_b);
        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration_gauss = end_time - start_time;

        gauss_pivot_solver solver_gauss_pivot;
        start_time = std::chrono::high_resolution_clock::now();
        solver_gauss_pivot.solve(matrix_a, vector_b);
        end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration_gauss_pivot = end_time - start_time;

        lu_solver solver_lu;
        start_time = std::chrono::high_resolution_clock::now();
        solver_lu.decompose(matrix_a);
        auto mid_time = std::chrono::high_resolution_clock::now();
        solver_lu.solve_decomposed(vector_b);
        end_time = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> duration_lu_decomp = mid_time - start_time;
        std::chrono::duration<double> duration_lu_solve = end_time - mid_time;
        std::chrono::duration<double> duration_lu_total = end_time - start_time;

        std::cout << "Size: " << size_n << "\n";
        std::cout << "Gauss: " << duration_gauss.count() << " s\n";
        std::cout << "Gauss Pivot: " << duration_gauss_pivot.count() << " s\n";
        std::cout << "LU Decomp: " << duration_lu_decomp.count() << " s\n";
        std::cout << "LU Solve: " << duration_lu_solve.count() << " s\n";
        std::cout << "LU Total: " << duration_lu_total.count() << " s\n\n";
    }
}

void run_experiment_multiple_rhs() {
    int size_n = 500;
    int fixed_seed = 42;
    std::vector<int> rhs_counts = {1, 10, 100};
    auto matrix_a = generate_random_matrix(size_n, fixed_seed);

    for (int count_k : rhs_counts) {
        std::vector<std::vector<double>> multiple_b;
        for (int iter_i = 0; iter_i < count_k; ++iter_i) {
            multiple_b.push_back(generate_random_vector(size_n, fixed_seed + iter_i));
        }

        gauss_pivot_solver solver_gauss;
        auto start_time = std::chrono::high_resolution_clock::now();
        for (const auto& vector_b : multiple_b) {
            solver_gauss.solve(matrix_a, vector_b);
        }
        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration_gauss = end_time - start_time;

        lu_solver solver_lu;
        start_time = std::chrono::high_resolution_clock::now();
        solver_lu.decompose(matrix_a);
        for (const auto& vector_b : multiple_b) {
            solver_lu.solve_decomposed(vector_b);
        }
        end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration_lu = end_time - start_time;

        std::cout << "K: " << count_k << "\n";
        std::cout << "Gauss Total: " << duration_gauss.count() << " s\n";
        std::cout << "LU Total: " << duration_lu.count() << " s\n\n";
    }
}

void run_experiment_hilbert() {
    std::vector<int> sizes = {5, 10, 15};
    for (int size_n : sizes) {
        auto matrix_h = generate_hilbert_matrix(size_n);
        std::vector<double> vector_exact(size_n, 1.0);
        std::vector<double> vector_b(size_n, 0.0);

        for (int row_i = 0; row_i < size_n; ++row_i) {
            for (int col_j = 0; col_j < size_n; ++col_j) {
                vector_b[row_i] += matrix_h[row_i][col_j] * vector_exact[col_j];
            }
        }

        std::cout << "Hilbert Size: " << size_n << "\n";

        // Гаусс без выбора ведущего
        try {
            gauss_no_pivot_solver solver_gauss;
            auto result_gauss = solver_gauss.solve(matrix_h, vector_b);
            double err_gauss = calculate_error(result_gauss, vector_exact);
            double res_gauss = calculate_residual(matrix_h, result_gauss, vector_b);
            std::cout << "Gauss No Pivot - Error: " << err_gauss << " Residual: " << res_gauss << "\n";
        } catch (const std::runtime_error& e) {
            std::cout << "Gauss No Pivot - FAILED: " << e.what() << "\n";
        }

        // Гаусс с выбором ведущего
        try {
            gauss_pivot_solver solver_pivot;
            auto result_pivot = solver_pivot.solve(matrix_h, vector_b);
            double err_pivot = calculate_error(result_pivot, vector_exact);
            double res_pivot = calculate_residual(matrix_h, result_pivot, vector_b);
            std::cout << "Gauss Pivot - Error: " << err_pivot << " Residual: " << res_pivot << "\n";
        } catch (const std::runtime_error& e) {
            std::cout << "Gauss Pivot - FAILED: " << e.what() << "\n";
        }

        // LU-разложение
        try {
            lu_solver solver_lu;
            auto result_lu = solver_lu.solve(matrix_h, vector_b);
            double err_lu = calculate_error(result_lu, vector_exact);
            double res_lu = calculate_residual(matrix_h, result_lu, vector_b);
            std::cout << "LU - Error: " << err_lu << " Residual: " << res_lu << "\n";
        } catch (const std::runtime_error& e) {
            std::cout << "LU - FAILED: " << e.what() << "\n";
        }
        std::cout << "\n";
    }
}

int main() {
    run_experiment_single_system();
    run_experiment_multiple_rhs();
    run_experiment_hilbert();
    return 0;
}