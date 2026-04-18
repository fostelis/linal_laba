#ifndef LINAL_LABA_LINEAR_SOLVER_H
#define LINAL_LABA_LINEAR_SOLVER_H

#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

class linear_solver {
public:
    virtual ~linear_solver() = default;
    virtual std::vector<double> solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) = 0;
};

class gauss_no_pivot_solver : public linear_solver {
public:
    std::vector<double> solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) override;
};

class gauss_pivot_solver : public linear_solver {
public:
    std::vector<double> solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) override;
};

class lu_solver : public linear_solver {
private:
    std::vector<std::vector<double>> matrix_l;
    std::vector<std::vector<double>> matrix_u;
public:
    void decompose(const std::vector<std::vector<double>>& matrix_a);
    std::vector<double> solve_decomposed(const std::vector<double>& vector_b);
    std::vector<double> solve(const std::vector<std::vector<double>>& matrix_a, const std::vector<double>& vector_b) override;
};

#endif