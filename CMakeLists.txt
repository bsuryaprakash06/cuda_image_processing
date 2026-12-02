cmake_minimum_required(VERSION 3.18)
project(cuda_image_processing VERSION 1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs cudaarithm cudaimgproc cudafilters)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "all")
endif()

add_executable(image_processor src/main.cu)

target_include_directories(image_processor PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(image_processor PRIVATE ${OpenCV_LIBS})

file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/input_images)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/output_images)
