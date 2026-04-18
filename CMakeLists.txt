cmake_minimum_required(VERSION 4.0)
project(linal_laba)

set(CMAKE_CXX_STANDARD 20)

add_executable(linal_laba
        main.cpp
        matrix_utils.cpp
        matrix_utils.h
        linear_solver.cpp
        linear_solver.h
)
