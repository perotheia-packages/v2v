cmake_minimum_required(VERSION 3.16)
project(meshtopo_v2v CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

add_executable(mesh_estimate tools/estimate_main.cpp)
target_include_directories(mesh_estimate PRIVATE include)

add_executable(mesh_consensus tools/consensus_main.cpp)
target_include_directories(mesh_consensus PRIVATE include)
