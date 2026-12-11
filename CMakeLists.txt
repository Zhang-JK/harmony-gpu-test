cmake_minimum_required(VERSION 3.16)
project(harmony_gpu_test C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Install prefix of tools/build_swscale.sh for the same target (build/ff-<target>/install).
set(FFMPEG_ROOT "" CACHE PATH "libavutil + libswscale install prefix")
if(NOT FFMPEG_ROOT OR NOT EXISTS "${FFMPEG_ROOT}/lib/libswscale.a")
    message(FATAL_ERROR "set FFMPEG_ROOT to a tools/build_swscale.sh install prefix")
endif()

set(OPENCL_HEADERS "${CMAKE_SOURCE_DIR}/third_party/opencl-headers/opencl-headers-CL" CACHE PATH
    "directory containing CL/cl.h")

set(CL_SRC "${CMAKE_SOURCE_DIR}/cl/sws_nv12.cl")
set(CL_HDR "${CMAKE_BINARY_DIR}/gen/sws_nv12_cl.h")
add_custom_command(
    OUTPUT "${CL_HDR}"
    COMMAND ${CMAKE_COMMAND} -DIN=${CL_SRC} -DOUT=${CL_HDR} -DNAME=kSwsNv12ClSource
            -P "${CMAKE_SOURCE_DIR}/cmake/embed_cl.cmake"
    DEPENDS "${CL_SRC}" "${CMAKE_SOURCE_DIR}/cmake/embed_cl.cmake")

add_library(sws_ref STATIC ref/sws_ref.c)
target_include_directories(sws_ref PUBLIC ref)
target_link_libraries(sws_ref PUBLIC m)

add_library(sws_cl STATIC host/sws_cl.c host/cl_api.c host/cl_emu.c "${CL_HDR}")
target_include_directories(sws_cl PUBLIC host PRIVATE cl "${CMAKE_BINARY_DIR}/gen" "${OPENCL_HEADERS}")
target_link_libraries(sws_cl PUBLIC sws_ref ${CMAKE_DL_LIBS})

add_executable(sws_test test/sws_test.c)
target_include_directories(sws_test PRIVATE "${FFMPEG_ROOT}/include")
target_link_libraries(sws_test PRIVATE sws_cl "${FFMPEG_ROOT}/lib/libswscale.a" "${FFMPEG_ROOT}/lib/libavutil.a" m)
if(NOT OHOS)
    find_package(Threads REQUIRED)
    target_link_libraries(sws_test PRIVATE Threads::Threads)
endif()

add_executable(cl_probe tools/cl_probe.c)
target_link_libraries(cl_probe PRIVATE ${CMAKE_DL_LIBS})
