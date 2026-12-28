# =============================================================================
#  st_install.cmake — portable install rules and CPack packaging
# =============================================================================
#  Package layout (Windows):
#
#    bin/StatStudio.exe, bin/statcli.exe       applications
#    bin/*.dll, bin/<qt plugin dirs>/          vcpkg runtime DLLs, Qt (windeployqt),
#                                              MSVC runtime (app-local)
#    bin/platforms/qoffscreen.dll              offscreen plugin (headless smoke tests)
#    docs/README.md, ARCHITECTURE.md,          project documentation & spec catalog
#    docs/SPEC_CATALOG.json
#
#  cmake --install <build> --prefix <dir>      staged install
#  cmake --build <build> --target package      ZIP archive
# =============================================================================
include_guard(GLOBAL)

option(ST_INSTALL "Add install rules and CPack packaging" ON)
if(NOT ST_INSTALL OR ST_CONTRACTS_ONLY)
    return()
endif()

set(ST_INSTALL_BINDIR bin)
set(ST_INSTALL_DOCSDIR docs)

# ---- applications and their runtime DLLs ------------------------------------
set(_st_apps "")
foreach(_t IN ITEMS StatStudio statcli)
    if(TARGET ${_t})
        list(APPEND _st_apps ${_t})
    endif()
endforeach()
if(NOT _st_apps)
    message(STATUS "[st] install: no applications configured, packaging skipped")
    return()
endif()

if(DEFINED VCPKG_INSTALLED_DIR AND DEFINED VCPKG_TARGET_TRIPLET)
    set(ST_VCPKG_TRIPLET_DIR "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}")
else()
    set(ST_VCPKG_TRIPLET_DIR "")
endif()

if(WIN32)
    install(TARGETS ${_st_apps}
        RUNTIME_DEPENDENCY_SET st_runtime_deps
        RUNTIME DESTINATION ${ST_INSTALL_BINDIR})

    # Qt DLLs are left to windeployqt (it also deploys their plugins); system
    # DLLs stay on the system. Everything else (tinyxml2, etc. and transitive
    # imports) comes from the vcpkg tree.
    set(_st_dep_dirs "")
    if(ST_VCPKG_TRIPLET_DIR AND EXISTS "${ST_VCPKG_TRIPLET_DIR}/bin")
        set(_st_dep_dirs DIRECTORIES "${ST_VCPKG_TRIPLET_DIR}/bin")
    endif()
    install(RUNTIME_DEPENDENCY_SET st_runtime_deps
        DESTINATION ${ST_INSTALL_BINDIR}
        PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-" "^[Qq]t6"
        POST_EXCLUDE_REGEXES "[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\]" "[/\\\\][Ww][Ii][Nn][Dd][Oo][Ww][Ss][/\\\\]"
        ${_st_dep_dirs})

    # MSVC runtime, app-local, so the ZIP runs without the VC++ redistributable.
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ${ST_INSTALL_BINDIR})
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_NO_WARNINGS ON)
    include(InstallRequiredSystemLibraries)

    # Qt: run windeployqt when the GUI target (StatStudio) is built.
    # statcli does not link Qt, so deploying StatStudio.exe covers all Qt
    # runtime DLLs and plugins without risking a non-Qt binary error.
    if(TARGET StatStudio)
        set(ST_WINDEPLOYQT "" CACHE FILEPATH "windeployqt executable (default: next to the Qt used for the build)")
        if(NOT ST_WINDEPLOYQT)
            if(TARGET Qt6::windeployqt)
                get_target_property(ST_WINDEPLOYQT Qt6::windeployqt IMPORTED_LOCATION)
            elseif(DEFINED QT6_INSTALL_PREFIX)
                set(ST_WINDEPLOYQT "${QT6_INSTALL_PREFIX}/bin/windeployqt.exe")
            endif()
        endif()

        if(ST_WINDEPLOYQT AND EXISTS "${ST_WINDEPLOYQT}")
            install(CODE "
                set(_st_bin \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${ST_INSTALL_BINDIR}\")
                message(STATUS \"[st] windeployqt -> \${_st_bin}\")
                execute_process(
                    COMMAND \"${ST_WINDEPLOYQT}\"
                            --release
                            --no-translations
                            --no-system-d3d-compiler
                            --no-system-dxc-compiler
                            --no-opengl-sw
                            --no-compiler-runtime
                            --verbose 0
                            --dir \"\${_st_bin}\"
                            \"\${_st_bin}/$<TARGET_FILE_NAME:StatStudio>\"
                    RESULT_VARIABLE _st_rc)
                if(NOT _st_rc EQUAL 0)
                    message(FATAL_ERROR \"windeployqt failed (\${_st_rc})\")
                endif()")

            # Offscreen platform plugin for headless CI/smoke tests
            # (QT_QPA_PLATFORM=offscreen); windeployqt deploys only qwindows.
            set(_st_qoffscreen "")
            if(DEFINED QT6_INSTALL_PREFIX AND EXISTS "${QT6_INSTALL_PREFIX}/plugins/platforms/qoffscreen.dll")
                set(_st_qoffscreen "${QT6_INSTALL_PREFIX}/plugins/platforms/qoffscreen.dll")
            else()
                get_filename_component(_st_qt_bin_dir "${ST_WINDEPLOYQT}" DIRECTORY)
                get_filename_component(_st_qt_root "${_st_qt_bin_dir}" DIRECTORY)
                if(EXISTS "${_st_qt_root}/plugins/platforms/qoffscreen.dll")
                    set(_st_qoffscreen "${_st_qt_root}/plugins/platforms/qoffscreen.dll")
                endif()
            endif()
            if(_st_qoffscreen)
                install(FILES "${_st_qoffscreen}"
                    DESTINATION ${ST_INSTALL_BINDIR}/platforms)
            else()
                message(WARNING "[st] install: qoffscreen.dll not found; headless smoke tests may fail")
            endif()
        else()
            message(WARNING "[st] install: windeployqt not found; the package will lack the Qt runtime")
        endif()
    endif()
else()
    install(TARGETS ${_st_apps} RUNTIME DESTINATION ${ST_INSTALL_BINDIR})
endif()

# ---- documentation & spec catalog -------------------------------------------
set(_st_doc_files
    "${CMAKE_SOURCE_DIR}/README.md"
    "${CMAKE_SOURCE_DIR}/docs/ARCHITECTURE.md"
    "${CMAKE_SOURCE_DIR}/docs/SPEC_CATALOG.json"
)
foreach(_doc IN LISTS _st_doc_files)
    if(EXISTS "${_doc}")
        install(FILES "${_doc}" DESTINATION ${ST_INSTALL_DOCSDIR})
    else()
        message(WARNING "[st] install: documentation file not found: ${_doc}")
    endif()
endforeach()

# ---- CPack ------------------------------------------------------------------
set(CPACK_PACKAGE_NAME "StatStudio")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "StatStudio Statistical Analysis Workbench")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "StatStudio")
if(TARGET StatStudio)
    set(CPACK_PACKAGE_EXECUTABLES "StatStudio" "StatStudio")
endif()
if(WIN32)
    set(CPACK_PACKAGE_FILE_NAME "StatStudio-${PROJECT_VERSION}-win64")
else()
    set(CPACK_PACKAGE_FILE_NAME "StatStudio-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}")
endif()
set(CPACK_GENERATOR "ZIP")
set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY ON)
message(STATUS "[st] CPack generator: ${CPACK_GENERATOR}")
include(CPack)
