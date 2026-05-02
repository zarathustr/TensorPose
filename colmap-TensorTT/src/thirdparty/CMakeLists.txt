set(FOLDER_NAME "thirdparty")

# Only show moderate warnings for external library code.
if(IS_MSVC)
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "/Wall" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REGEX REPLACE "/Wall" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
elseif(IS_GNU OR IS_CLANG)
    string(REGEX REPLACE "-Wall" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "-Wall" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

if(IS_MSVC)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /W0")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W0")
elseif(IS_GNU OR IS_CLANG)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -w")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")
endif()

set(CLANG_TIDY_EXE_TEMP ${CLANG_TIDY_EXE})
set(CLANG_TIDY_EXE "")
if(LSD_ENABLED)
    add_subdirectory(LSD)
endif()
add_subdirectory(PoissonRecon)
if(GPU_ENABLED)
    add_subdirectory(SiftGPU)
endif()
add_subdirectory(VLFeat)

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
    set(_fetch_content_declare_args "SYSTEM" "EXCLUDE_FROM_ALL")
endif()

function(COLMAP_REMOVE_TARGET_COMPILE_OPTIONS target_name)
    if(NOT TARGET ${target_name})
        return()
    endif()

    get_target_property(target_compile_options ${target_name} COMPILE_OPTIONS)
    if(NOT target_compile_options OR
       target_compile_options STREQUAL "target_compile_options-NOTFOUND")
        return()
    endif()

    set(filtered_compile_options)
    foreach(target_compile_option ${target_compile_options})
        set(remove_option FALSE)
        foreach(option_pattern ${ARGN})
            string(FIND "${target_compile_option}" "${option_pattern}" option_pattern_pos)
            if(NOT option_pattern_pos EQUAL -1)
                set(remove_option TRUE)
                break()
            endif()
        endforeach()
        if(NOT remove_option)
            list(APPEND filtered_compile_options "${target_compile_option}")
        endif()
    endforeach()

    set_target_properties(${target_name} PROPERTIES
                          COMPILE_OPTIONS "${filtered_compile_options}")
endfunction()

function(COLMAP_SANITIZE_FAISS_CPU_DISPATCH_TARGETS)
    if(NOT TARGET faiss)
        return()
    endif()

    set(CMAKE_REQUIRED_QUIET TRUE)
    check_cxx_compiler_flag("-march=sapphirerapids" COLMAP_COMPILER_SUPPORTS_SAPPHIRERAPIDS_MARCH)
    check_cxx_compiler_flag("-mtune=sapphirerapids" COLMAP_COMPILER_SUPPORTS_SAPPHIRERAPIDS_MTUNE)
    check_cxx_compiler_flag("-march=armv8-a+sve" COLMAP_COMPILER_SUPPORTS_ARMV8_A_SVE_MARCH)

    if(TARGET faiss_avx512_spr AND
       (NOT COLMAP_COMPILER_SUPPORTS_SAPPHIRERAPIDS_MARCH OR
        NOT COLMAP_COMPILER_SUPPORTS_SAPPHIRERAPIDS_MTUNE))
        message(STATUS
                "Sanitizing faiss_avx512_spr target: compiler does not support "
                "-march/-mtune=sapphirerapids")
        COLMAP_REMOVE_TARGET_COMPILE_OPTIONS(
            faiss_avx512_spr "-march=sapphirerapids" "-mtune=sapphirerapids")
    endif()

    if(TARGET faiss_sve AND NOT COLMAP_COMPILER_SUPPORTS_ARMV8_A_SVE_MARCH)
        message(STATUS
                "Sanitizing faiss_sve target: compiler does not support "
                "-march=armv8-a+sve")
        COLMAP_REMOVE_TARGET_COMPILE_OPTIONS(
            faiss_sve "-march=armv" "+sve")
    endif()
endfunction()

if(FETCH_POSELIB)
    include(FetchContent)
    FetchContent_Declare(poselib
        URL https://github.com/PoseLib/PoseLib/archive/v2.0.5.zip
        URL_HASH SHA256=3d8d71d94813da8e0c3a6df11ec3591614ad2e731e73f3de4982b9297321a38d
        ${_fetch_content_declare_args}
    )
    message(STATUS "Configuring PoseLib...")
    set(MARCH_NATIVE OFF CACHE BOOL "")
    FetchContent_MakeAvailable(poselib)
    # Rename PoseLib's benchmark folder to avoid conflict with Google Benchmark's
    # benchmark/benchmark.h header (PoseLib exposes its entire source dir as include path)
    if(EXISTS "${poselib_SOURCE_DIR}/benchmark")
        file(RENAME "${poselib_SOURCE_DIR}/benchmark" "${poselib_SOURCE_DIR}/poselib_benchmark")
    endif()
    message(STATUS "Configuring PoseLib... done")
endif()

if(FETCH_FAISS)
    include(FetchContent)
    FetchContent_Declare(faiss
        URL https://github.com/ahojnnes/faiss/archive/36b77353dc435383e0c23a709e7997a29d049041.zip
        URL_HASH SHA256=aaf90b3dd3e353ff0bc3391581788cda7c510749023d1937707fc99c38ef2587
        ${_fetch_content_declare_args}
    )
    message(STATUS "Configuring faiss...")
    set(FAISS_OPT_LEVEL "generic" CACHE STRING "" FORCE)
    set(FAISS_ENABLE_GPU OFF CACHE BOOL "" FORCE)
    set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
    set(FAISS_ENABLE_MKL OFF CACHE BOOL "" FORCE)
    set(FAISS_ENABLE_EXTRAS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(faiss)
    COLMAP_SANITIZE_FAISS_CPU_DISPATCH_TARGETS()
    # Fix MSVC linker warning LNK4286: faiss headers use FAISS_API which
    # defaults to dllimport on Windows, but we build faiss as a static library.
    # Adding FAISS_MAIN_LIB as PUBLIC ensures consumers also get this defined.
    if(WIN32 AND TARGET faiss)
        target_compile_definitions(faiss PUBLIC FAISS_MAIN_LIB)
    endif()
    message(STATUS "Configuring faiss... done")
endif()

set(CLANG_TIDY_EXE ${CLANG_TIDY_EXE_TEMP})
