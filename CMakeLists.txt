cmake_minimum_required(VERSION 3.20)

# ============================================================================
# Kung Fu Chaos for Nintendo Switch — Game-Code-Free Public Runtime
#
# Contains zero proprietary game code or assets. Executes the user's own
# verified retail default.xbe via the clean-room x86 -> ARM64 JIT backend.
# ============================================================================

project(kfc_recomp C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Common definitions
add_compile_definitions(
    WIN32_LEAN_AND_MEAN
    NOMINMAX
)

# ── xboxrecomp toolkit ──────────────────────────────────────────
#
# Option A: xboxrecomp as a subdirectory (simplest)
#   Place xboxrecomp/ next to your game project and use a relative path.
#
# Option B: find_package (if you install xboxrecomp system-wide)
#   find_package(xboxrecomp REQUIRED)
#
# The toolkit with the D3D11 pushbuffer backend (apexJCL's fork, see README),
# cloned next to this repository by default:
set(XBOXRECOMP_DIR "${CMAKE_SOURCE_DIR}/third_party/xboxrecomp-kfc" CACHE PATH
    "Path to the xboxrecomp toolkit root directory")

# Off Windows, xbox_kernel links OpenSSL::Crypto PUBLIC but finds it inside its
# own subdirectory, where the imported target stays invisible to this
# executable ("target not found" for OpenSSL::Crypto). Finding it here first
# puts it in scope for both.
if(NOT WIN32 AND NOT NINTENDO_SWITCH)
    find_package(OpenSSL REQUIRED)
endif()

# Add xboxrecomp as a subdirectory -- this builds all 6 runtime libraries
# and provides the 'xboxrecomp' umbrella target to link against.
add_subdirectory(${XBOXRECOMP_DIR} ${CMAKE_BINARY_DIR}/xboxrecomp)
option(KFC_GL_BACKEND "Build reused NFS GPU renderer with KFC adapter" ON)
option(KFC_NX_GPU_DEFAULT "Select reused GL renderer in Switch GPU diagnostic" OFF)
option(KFC_BUILD_ZETA_PROBE "Build the standalone packed depth graphics test" OFF)
option(KFC_PUBLIC_NRO "Build game-code-free public runtime using dynamic x86 CPU backend" ON)
if(KFC_GL_BACKEND AND NOT WIN32)
    find_package(SDL2 REQUIRED)
    add_library(kfc_nv2a_gl STATIC
        ${XBOXRECOMP_DIR}/src/nv2a_gl/nv2a_gl.c
        ${XBOXRECOMP_DIR}/src/nv2a_gl/gl_api.c
        ${XBOXRECOMP_DIR}/src/nv2a_gl/gl_zeta.c
        ${XBOXRECOMP_DIR}/src/nv2a_gl/gl_vsh.c
        ${XBOXRECOMP_DIR}/src/nv2a_gl/gl_psh.c
        ${XBOXRECOMP_DIR}/src/nv2a_gl/kfc_adapter.c)
    target_include_directories(kfc_nv2a_gl PRIVATE ${XBOXRECOMP_DIR}/src ${XBOXRECOMP_DIR}/src/kernel)
    target_link_libraries(kfc_nv2a_gl PUBLIC platform SDL2::SDL2)
    target_link_libraries(xbox_d3d8 PUBLIC kfc_nv2a_gl)
    target_compile_definitions(xbox_kernel PRIVATE KFC_GL_BACKEND)
    target_compile_definitions(xbox_video PRIVATE KFC_GL_BACKEND)
    if(KFC_BUILD_ZETA_PROBE)
        add_executable(kfc_zeta_probe tests/nx-gl/zeta_probe.c tests/nx-gl/w_depth_probe.c
            ${XBOXRECOMP_DIR}/src/nv2a_gl/gl_api.c ${XBOXRECOMP_DIR}/src/nv2a_gl/gl_zeta.c)
        target_include_directories(kfc_zeta_probe PRIVATE ${XBOXRECOMP_DIR}/src/nv2a_gl)
        target_link_libraries(kfc_zeta_probe PRIVATE SDL2::SDL2)
        if(NINTENDO_SWITCH)
            target_link_libraries(kfc_zeta_probe PRIVATE EGL glapi drm_nouveau nx m stdc++)
            nx_generate_nacp(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kfc_zeta_probe.nacp"
                NAME "Kung Fu Chaos W-depth probe" AUTHOR "OutlastCode" VERSION "1.0.0")
            nx_create_nro(kfc_zeta_probe NACP "${CMAKE_CURRENT_BINARY_DIR}/kfc_zeta_probe.nacp")
        endif()
    endif()
    if(NOT NINTENDO_SWITCH)
        add_executable(kfc_gl_smoke tests/nx-gl/smoke.c)
        target_include_directories(kfc_gl_smoke PRIVATE ${XBOXRECOMP_DIR}/src/d3d ${XBOXRECOMP_DIR}/src/kernel)
        target_link_libraries(kfc_gl_smoke PRIVATE xboxrecomp)
    endif()
endif()


# Keep title-specific runtime defaults in one place, before the environment
# is cached. PUBLIC makes the runtime and generated code share the same keys.
target_compile_definitions(recomp_env PUBLIC RECOMP_ENV_HAVE_GAME_KEYS)
target_include_directories(recomp_env PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")


# ── Recompiled game executable ──────────────────────────────────

if(KFC_PUBLIC_NRO)
    # Game-code-free public build: zero generated C from any retail XBE.
    set(RECOMP_GEN_SOURCES
        src/cpu/kfc_cpu.c
        src/cpu/kfc_hooks.c
        src/cpu/kfc_jit_arm64.c
        src/cpu/kfc_jit_mem.c
        src/cpu/kfc_runtime_glue.c
        src/cpu/kfc_x86_decode.c
        src/cpu/kfc_x86_interp.c
    )
else()
    # Static recompilation build (reference / parity baseline).
    set(KFC_GEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/recomp/gen" CACHE PATH "Generated game C")
    if(NOT EXISTS "${KFC_GEN_DIR}/recomp_funcs.h")
        message(FATAL_ERROR "Game C is missing; run regen.sh with your own verified XBE first (or pass -DKFC_PUBLIC_NRO=ON)")
    endif()
    file(GLOB RECOMP_GEN_SOURCES CONFIGURE_DEPENDS "${KFC_GEN_DIR}/*.c")
endif()

# Core game sources
if(NINTENDO_SWITCH)
    set(KFC_HOST_MAIN switch/main.c switch/disc_import.c switch/host_nx.c switch/profile_nx.c switch/clock_nx.c)
else()
    set(KFC_HOST_MAIN src/main.c)
endif()
set(GAME_SOURCES
    ${KFC_HOST_MAIN}
    src/recomp_manual.c
    # Add game-specific sources here, e.g.:
    # src/asset_loader.c
    # src/custom_renderer.c
)

# The recomp pipeline also generates a dispatch header and function declarations.
# These are included by the generated .c files:
#   src/recomp/gen/recomp_funcs.h    - extern declarations for all recompiled functions
#   src/recomp/recomp_dispatch.h     - binary search dispatch table
#   src/recomp/recomp_types.h        - register model, ICALL macros, MEM helpers

# WIN32 selects the GUI subsystem on Windows and is ignored elsewhere, so the
# macOS build is a plain console executable.
add_executable(${PROJECT_NAME} WIN32
    ${GAME_SOURCES}
    ${RECOMP_GEN_SOURCES}
)

# Link against the xboxrecomp umbrella target (all 6 runtime libraries)
target_link_libraries(${PROJECT_NAME} PRIVATE xboxrecomp)

# The toolkit's opt-in enhancements layer (render scale, present filter,
# fullscreen; config/config.toml over config.default.toml beside the
# executable). Configure with -DXBOXRECOMP_ENHANCE=ON to build it; main.c's
# host_enhance_init then loads it, and without it main.c builds as before.
if(TARGET xbox_enhance)
    target_link_libraries(${PROJECT_NAME} PRIVATE xbox_enhance)
endif()

# The option defaults the layer reads beside the executable, once the game
# has a packaging/config.default.toml (the template ships none). Copied at
# build time, as a file that depends on packaging/config.default.toml, so a
# developer build has the defaults layer and an edit of the file refreshes
# it; a bundle stages the file itself (xbr package).
if(EXISTS ${CMAKE_SOURCE_DIR}/packaging/config.default.toml)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/config.default.toml
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_SOURCE_DIR}/packaging/config.default.toml
                ${CMAKE_CURRENT_BINARY_DIR}/config.default.toml
        DEPENDS ${CMAKE_SOURCE_DIR}/packaging/config.default.toml
        COMMENT "config.default.toml beside ${PROJECT_NAME}")
    add_custom_target(${PROJECT_NAME}_config_default ALL
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/config.default.toml)
    add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}_config_default)
endif()

if(NINTENDO_SWITCH)
    find_path(KFC_NX_EGL_INCLUDE_DIR EGL/egl.h HINTS "$ENV{DEVKITPRO}/portlibs/switch/include" REQUIRED)
    set_property(SOURCE switch/host_nx.c APPEND PROPERTY INCLUDE_DIRECTORIES "${KFC_NX_EGL_INCLUDE_DIR}")
endif()

if(KFC_NX_GPU_DEFAULT AND NINTENDO_SWITCH)
    target_compile_definitions(${PROJECT_NAME} PRIVATE KFC_NX_GPU_DEFAULT)
endif()

# Include paths for runtime and CPU/recomp headers
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/recomp
    ${XBOXRECOMP_DIR}/include
)
if(KFC_PUBLIC_NRO)
    target_compile_definitions(${PROJECT_NAME} PRIVATE KFC_PUBLIC_NRO=1)
endif()

# Windows SDK libraries needed at link time. Other hosts get graphics (SDL2,
# Metal), input and crypto through the xboxrecomp targets and need nothing
# extra here.
#
# The executable stays unstripped on every host: the fault handler names the
# generated function a crash happened in from the symbol table (dbghelp on
# Windows, dladdr elsewhere). macOS needs no -export_dynamic for that, only no
# strip -x / -Wl,-x.
if(WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE
        d3d11
        dxgi
        dxguid
        $<IF:$<BOOL:${MINGW}>,xinput1_4,xinput>
        winmm
        # Lets the fault handler resolve the host RIP back to the generated
        # function's symbol, i.e. to the guest function that faulted.
        dbghelp
    )
endif()

# MSVC-specific: large address aware, increase section limit for big generated files
if(MSVC)
    target_link_options(${PROJECT_NAME} PRIVATE
        /LARGEADDRESSAWARE
    )
    # The generated code files can be very large. Increase object file section limit.
    target_compile_options(${PROJECT_NAME} PRIVATE /bigobj)
endif()

# The lifter writes compares as `if ((a == b))`, which Clang (Apple clang and
# llvm-mingw alike) flags as -Wparentheses-equality once per site: tens of
# thousands of warnings a full build, burying the real ones. Generated code
# only.
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE ${RECOMP_GEN_SOURCES} APPEND PROPERTY
        COMPILE_OPTIONS -Wno-parentheses-equality)
endif()

# ── Game-specific additions ─────────────────────────────────────
#
# Add any game-specific libraries, loaders, or custom renderers below.
# Examples:
#
# # Custom texture loader for your game's format
# target_sources(${PROJECT_NAME} PRIVATE src/texture_loader.c)
#
# # If your game uses RenderWare, you may need a RW bridge layer
# target_sources(${PROJECT_NAME} PRIVATE src/rw_bridge.c)
#
# # Additional compile definitions for debugging
# target_compile_definitions(${PROJECT_NAME} PRIVATE
#     ENABLE_ICALL_TRACE=1
#     VERBOSE_KERNEL_LOG=1
# )

if(NOT NINTENDO_SWITCH AND KFC_PUBLIC_NRO)
    enable_testing()
    add_executable(kfc_cpu_tests
        tests/cpu/test_cpu_standalone.c
        src/cpu/kfc_cpu.c
        src/cpu/kfc_hooks.c
        src/cpu/kfc_jit_arm64.c
        src/cpu/kfc_jit_mem.c
        src/cpu/kfc_x86_decode.c
        src/cpu/kfc_x86_interp.c
    )
    target_include_directories(kfc_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu")
    target_compile_definitions(kfc_cpu_tests PRIVATE KFC_CPU_STANDALONE=1)
    target_link_libraries(kfc_cpu_tests PRIVATE m pthread)
    add_test(NAME kfc_cpu_interp COMMAND kfc_cpu_tests interp)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        add_test(NAME kfc_cpu_jit COMMAND kfc_cpu_tests jit)
    endif()
endif()

if(NINTENDO_SWITCH)
    if(NOT KFC_PUBLIC_NRO)
        option(KFC_NX_FAST_GUEST_TLS "Reuse the Switch TLS base in lifted guest code" ${KFC_NX_GPU_DEFAULT})
        if(KFC_NX_FAST_GUEST_TLS)
            target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/switch")
            target_compile_definitions(${PROJECT_NAME} PRIVATE KFC_NX_FAST_GUEST_TLS)
        endif()
        set(KFC_NX_GUEST_OPT "-O1" CACHE STRING "Horizon diagnostic guest-code optimization")
        target_compile_options(${PROJECT_NAME} PRIVATE ${KFC_NX_GUEST_OPT} -fsigned-char -fwrapv -fno-strict-aliasing)
        set(KFC_NX_VERSION "0.5.13")
    else()
        target_compile_options(${PROJECT_NAME} PRIVATE -O2 -fsigned-char -fwrapv -fno-strict-aliasing)
        target_link_options(${PROJECT_NAME} PRIVATE "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/kfc_recomp.map")
        set(KFC_NX_VERSION "0.6.3")
    endif()
    target_compile_definitions(${PROJECT_NAME} PRIVATE KFC_NX_VERSION_STR="${KFC_NX_VERSION}")
    target_link_libraries(${PROJECT_NAME} PRIVATE EGL glapi drm_nouveau nx m stdc++)
    nx_generate_nacp(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kfc_recomp.nacp"
        NAME "Kung Fu Chaos" AUTHOR "OutlastCode" VERSION "${KFC_NX_VERSION}")
    nx_create_nro(${PROJECT_NAME}
        NACP "${CMAKE_CURRENT_BINARY_DIR}/kfc_recomp.nacp"
        ICON "${CMAKE_CURRENT_SOURCE_DIR}/switch/icon.jpg")
endif()
