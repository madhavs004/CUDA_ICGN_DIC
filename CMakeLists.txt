cmake_minimum_required(VERSION 3.18)
project(cuda_dic LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 14)

# Prefer to auto-detect the right CUDA GPU architecture and reduce forward-compatibility failures
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES AUTO CACHE STRING "CUDA architectures" FORCE)
endif()

# Or override manually: -DCMAKE_CUDA_ARCHITECTURES=53

# Sources
file(GLOB_RECURSE CUDA_DIC_SOURCES
     "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

add_executable(cuda_dic ${CUDA_DIC_SOURCES})

# Include folders
target_include_directories(cuda_dic PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# Enable separable compilation for multi-file CUDA device code
set_target_properties(cuda_dic PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Prefer modern find; fallback to locating cudart if imported target missing
find_package(CUDAToolkit QUIET)
if(TARGET CUDAToolkit::cudart)
    target_link_libraries(cuda_dic PRIVATE CUDAToolkit::cudart)
elseif(TARGET CUDA::cudart)
    target_link_libraries(cuda_dic PRIVATE CUDA::cudart)
else()
    find_library(CUDA_CUDART_LIBRARY cudart HINTS ENV CUDA_HOME /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu)
    if(NOT CUDA_CUDART_LIBRARY)
        message(FATAL_ERROR "Could not locate cudart library. Ensure CUDA is installed and CUDA_HOME is set.")
    endif()
    target_link_libraries(cuda_dic PRIVATE ${CUDA_CUDART_LIBRARY})
endif()

# Find OpenCV for video I/O and visualization
find_package(OpenCV REQUIRED)
if(OpenCV_FOUND)
    target_include_directories(cuda_dic PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(cuda_dic PRIVATE ${OpenCV_LIBS})
endif()

# Optional: helpful CUDA compile flags
if(CMAKE_CUDA_COMPILER)
    target_compile_options(cuda_dic PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>
    )
endif()