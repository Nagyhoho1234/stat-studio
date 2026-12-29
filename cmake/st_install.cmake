# =============================================================================
#  st_install.cmake — portable install rules and CPack packaging
# =============================================================================
#  Package layout (Windows):
#
#    bin/StatStudio.exe, bin/statcli.exe       applications
#    bin/*.dll, bin/<qt plugin dirs>/          vcpkg runtime DLLs, Qt (windeployqt),
#                                              MSVC runtime (app-local)
#    bin/platforms/qoffscreen.dll              offscreen plugin (headless smoke tests)
#    docs/README.md, LICENSE, ARCHITECTURE.md, project documentation & spec catalog
#    docs/SPEC_CATALOG.json
#
#  macOS:  StatStudio.app (statcli in Contents/MacOS), docs/; a disk image. Signed ad hoc only.
#  Linux:  bin/, lib/ (Qt, ICU, C++ runtime, XCB helpers), plugins/, docs/; a .tar.gz.
#
#  cmake --install <build> --prefix <dir>      staged install
#  cmake --build <build> --target package      ZIP, DMG or TGZ archive
#  tools/package_unix.sh <build> <out>         the same with a test of the finished package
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
    if(NOT MSVC_REDIST_DIR AND DEFINED ENV{VCToolsRedistDir})  # set by vcvars; CMake does not always find the folder itself
        file(TO_CMAKE_PATH "$ENV{VCToolsRedistDir}" _st_redist)
        string(REGEX REPLACE "/$" "" _st_redist "${_st_redist}")
        set(MSVC_REDIST_DIR "${_st_redist}" CACHE PATH "Folder of the MSVC runtime to install" FORCE)
    endif()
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
elseif(APPLE AND TARGET StatStudio)
    set(_st_macos "StatStudio.app/Contents/MacOS")
    install(TARGETS StatStudio BUNDLE DESTINATION .)
    set(_st_extra "")
    if(TARGET statcli)
        install(TARGETS statcli RUNTIME DESTINATION ${_st_macos})
        set(_st_extra "\"-executable=\${_st_app}/Contents/MacOS/statcli\"")
    endif()
    get_target_property(_st_core Qt6::Core LOCATION)
    string(REGEX REPLACE "/lib/QtCore\\.framework.*" "" _st_qt_root "${_st_core}")
    install(FILES "${_st_qt_root}/plugins/platforms/libqoffscreen.dylib"
        DESTINATION StatStudio.app/Contents/PlugIns/platforms)
    # macdeployqt changes the binaries, so the signature comes last. It is an ad hoc one: without a
    # Developer ID, macOS asks before the first start.
    install(CODE "
        set(_st_app \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/StatStudio.app\")
        execute_process(COMMAND \"${_st_qt_root}/bin/macdeployqt\" \"\${_st_app}\" ${_st_extra} -verbose=1 RESULT_VARIABLE _st_rc)
        if(NOT _st_rc EQUAL 0)
            message(FATAL_ERROR \"macdeployqt failed (\${_st_rc})\")
        endif()
        execute_process(COMMAND codesign --force --deep --sign - \"\${_st_app}\" RESULT_VARIABLE _st_rc)
        if(NOT _st_rc EQUAL 0)
            message(FATAL_ERROR \"codesign failed (\${_st_rc})\")
        endif()")
else()
    set_target_properties(${_st_apps} PROPERTIES INSTALL_RPATH "$ORIGIN/../lib" INSTALL_RPATH_USE_LINK_PATH OFF)
    # DT_RPATH instead of DT_RUNPATH: it also applies to the libraries of the bundled libraries.
    foreach(_t IN LISTS _st_apps)
        target_link_options(${_t} PRIVATE "LINKER:--disable-new-dtags")
    endforeach()
    install(TARGETS ${_st_apps} RUNTIME DESTINATION ${ST_INSTALL_BINDIR})
    if(TARGET StatStudio AND TARGET Qt6::Core)
        get_target_property(_st_core Qt6::Core LOCATION)
        get_filename_component(_st_qt_lib "${_st_core}" DIRECTORY)
        set(_st_plugins "${_st_qt_lib}/../plugins")
        foreach(_plugin IN ITEMS platforms/libqxcb.so platforms/libqoffscreen.so imageformats/libqsvg.so imageformats/libqjpeg.so
                                 iconengines/libqsvgicon.so printsupport/libcupsprintersupport.so
                                 xcbglintegrations/libqxcb-egl-integration.so xcbglintegrations/libqxcb-glx-integration.so
                                 platforminputcontexts/libcomposeplatforminputcontextplugin.so
                                 platforminputcontexts/libibusplatforminputcontextplugin.so)
            get_filename_component(_dir "${_plugin}" DIRECTORY)
            install(FILES "${_st_plugins}/${_plugin}" DESTINATION plugins/${_dir})
        endforeach()
        file(WRITE "${CMAKE_BINARY_DIR}/qt.conf" "[Paths]\nPrefix = ..\nPlugins = plugins\n")
        install(FILES "${CMAKE_BINARY_DIR}/qt.conf" DESTINATION ${ST_INSTALL_BINDIR})
        get_target_property(_st_xml tinyxml2::tinyxml2 LOCATION)
        get_filename_component(_st_xml_dir "${_st_xml}" DIRECTORY)
        # CMake would look for dependencies in the system first and find an older Qt there, so they are listed. The graphics driver,
        # X11, fontconfig and glibc must be those of the system. The XCB helpers next to tinyxml2 (conda) work with an older glibc.
        set(_st_bundled "")
        foreach(_lib IN ITEMS Core Gui Widgets Charts OpenGL OpenGLWidgets Svg PrintSupport DBus XcbQpa)
            list(APPEND _st_bundled "${_st_qt_lib}/libQt6${_lib}.so.6*")
        endforeach()
        file(GLOB _st_bundled ${_st_bundled} "${_st_qt_lib}/libicu*.so.[0-9]*" "${_st_xml_dir}/libtinyxml2.so.[0-9]*" "${_st_xml_dir}/libxcb-*.so.*")
        install(FILES ${_st_bundled} DESTINATION lib)
        # The C++ runtime of the compiler, not an older one of the system.
        foreach(_lib IN ITEMS libstdc++.so.6 libgcc_s.so.1)
            execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=${_lib} OUTPUT_VARIABLE _path OUTPUT_STRIP_TRAILING_WHITESPACE)
            get_filename_component(_path "${_path}" REALPATH)
            install(FILES "${_path}" DESTINATION lib RENAME ${_lib})
        endforeach()
        install(CODE "
            set(_st_root \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}\")
            foreach(_st_exe IN ITEMS StatStudio statcli)  # some compilers (conda) add their own folder
                file(RPATH_SET FILE \"\${_st_root}/bin/\${_st_exe}\" NEW_RPATH \"\\\$ORIGIN/../lib\")
            endforeach()")
    endif()
endif()

# ---- documentation & spec catalog -------------------------------------------
set(_st_doc_files
    "${CMAKE_SOURCE_DIR}/LICENSE"
    "${CMAKE_SOURCE_DIR}/docs/THIRD_PARTY.txt"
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
    string(TOLOWER "${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}" _st_platform)
    string(REPLACE "darwin" "macos" _st_platform "${_st_platform}")
    set(CPACK_PACKAGE_FILE_NAME "StatStudio-${PROJECT_VERSION}-${_st_platform}")
    set(CPACK_STRIP_FILES ON)
endif()
if(APPLE)
    set(CPACK_GENERATOR "DragNDrop")
elseif(UNIX)
    set(CPACK_GENERATOR "TGZ")
else()
    set(CPACK_GENERATOR "ZIP")
endif()
if(NOT APPLE)  # the disk image would contain itself
    set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY ON)
endif()
message(STATUS "[st] CPack generator: ${CPACK_GENERATOR}")
include(CPack)
