cmake_minimum_required(VERSION 3.18)

# Название проекта
project(dg_jfnk_period LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 14)

# Опции компиляции для CUDA
#set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_50")  # Укажите архитектуру вашей GPU (sm_50 — пример)

# Список исходных файлов
set(SOURCES
    src/dg_jfnk_period.cu
    src/cnpy.cpp
)

# Создаём исполняемый файл
add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} z)
