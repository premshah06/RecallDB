cmake_minimum_required(VERSION 3.12)
project(AI_Memory_Store)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Source files
set(SOURCES
    src/vector.cpp
    src/memory_entry.cpp
    src/memory_store.cpp
    src/index/brute_force_index.cpp
    src/index/kdtree_index.cpp
    src/index/hnsw_index.cpp
    src/utils/uuid.cpp
)

# Main library
add_library(aimemory_core STATIC ${SOURCES})
target_include_directories(aimemory_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Find pybind11
find_package(pybind11 REQUIRED)

# Python bindings
pybind11_add_module(aimemory src/bindings.cpp)
target_link_libraries(aimemory PRIVATE aimemory_core)

# Tests
enable_testing()
add_executable(test_vector tests/cpp/test_vector.cpp)
target_link_libraries(test_vector PRIVATE aimemory_core)
add_test(NAME TestVector COMMAND test_vector)
