cmake_minimum_required(VERSION 3.18)
project(capybara_python LANGUAGES CXX)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

nanobind_add_module(_core bindings.cpp)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_definitions(_core PRIVATE CAPYBARA_PYTHON ARMA_DONT_USE_WRAPPER ARMA_USE_BLAS ARMA_USE_LAPACK ARMA_64BIT_WORD)
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/armadillo" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(_core PRIVATE ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
install(TARGETS _core LIBRARY DESTINATION capybara RUNTIME DESTINATION capybara)
