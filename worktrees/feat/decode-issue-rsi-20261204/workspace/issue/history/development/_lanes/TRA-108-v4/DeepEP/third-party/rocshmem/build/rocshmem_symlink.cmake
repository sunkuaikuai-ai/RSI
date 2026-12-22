
                set(SRC_DIR $ENV{DESTDIR}${CMAKE_INSTALL_PREFIX})
                set(LINK_DIR ${SRC_DIR}/rocshmem)
                if(NOT EXISTS ${LINK_DIR}/lib)
                    file(MAKE_DIRECTORY ${LINK_DIR}/lib)
                endif()
                file(RELATIVE_PATH LINK_PATH
                    ${LINK_DIR}/lib
                    ${SRC_DIR}/lib)
                if(NOT EXISTS ${LINK_DIR}/lib/librocshmem.a)
                    execute_process(COMMAND ${CMAKE_COMMAND} -E create_symlink
                        ${LINK_PATH}/librocshmem.a
                        ${LINK_DIR}/lib/librocshmem.a
                    )
                endif()
            