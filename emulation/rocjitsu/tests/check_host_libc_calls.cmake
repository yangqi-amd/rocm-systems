# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT IS_DIRECTORY "${ROCJITSU_SOURCE_DIR}/lib")
    message(FATAL_ERROR "ROCJITSU_SOURCE_DIR must name a rocjitsu source tree")
endif()

# Check the owned sources, including launcher and test code. Test filters and
# wait-state observations use operation numbers without invoking them.
set(ENTRY "(__)?syscall")
set(CALL "(^|[^a-zA-Z0-9_])${ENTRY}[ \t\r\n]*\\(")
set(REFERENCE "(\\.|->|::|&|\\*|=)[ \t\r\n]*${ENTRY}([^a-zA-Z0-9_]|$)")
set(SYMBOL "[\"']${ENTRY}[\"']")
set(INSTRUCTION "(^|\n|\\\\n|\")[ \t]*syscall([ \t\r\n\"\\\\]|$)")
foreach(
    DIRECTORY
    lib
    tools
    scripts
    tests
    python
    fuzz
    demos
)
    file(GLOB_RECURSE SOURCES "${ROCJITSU_SOURCE_DIR}/${DIRECTORY}/*")
    foreach(SOURCE IN LISTS SOURCES)
        if(NOT SOURCE MATCHES "\\.(c|cc|cpp|cxx|h|hh|hpp|inc|hip|py|s|S)$")
            continue()
        endif()
        file(READ "${SOURCE}" CONTENT)
        string(FIND "${CONTENT}" "syscall" POSITION)
        if(POSITION LESS 0)
            continue()
        endif()
        if(
            CONTENT MATCHES "${CALL}"
            OR CONTENT MATCHES "${REFERENCE}"
            OR CONTENT MATCHES "${SYMBOL}"
            OR CONTENT MATCHES "${INSTRUCTION}"
        )
            message(FATAL_ERROR "Use the named libc operation in ${SOURCE}")
        endif()
    endforeach()
endforeach()
