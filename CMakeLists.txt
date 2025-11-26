cmake_minimum_required(VERSION 4.0)
project(tensorcodec)

set(CMAKE_CXX_STANDARD 20)


Include(FetchContent)

set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -DDEBUG")

FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.8.1 # or a later release
)

FetchContent_MakeAvailable(Catch2)


add_executable(tests tests/test_gguf_deserialize.cpp
        tests/test_load.cpp)

target_link_libraries(tests PRIVATE Catch2::Catch2WithMain tensorcodec_lib)
include(CTest)
include(ParseAndAddCatchTests)
ParseAndAddCatchTests(tests)

file(GLOB SRC_FILES "src/*.cpp")
file(GLOB INCLUDE_FILES "include/*.h")
include_directories(include)

add_library(tensorcodec_lib ${SRC_FILES} ${INCLUDE_FILES}
        include/gguf_utils.h
        src/gguf_utils.cpp)

add_executable(tensorcodec src/main.cpp)

target_link_libraries(tensorcodec PRIVATE tensorcodec_lib)

