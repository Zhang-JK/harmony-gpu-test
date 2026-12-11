# cmake -DIN=<file.cl> -DOUT=<header.h> -DNAME=<symbol> -P embed_cl.cmake
file(READ "${IN}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
file(WRITE "${OUT}" "/* generated from ${IN} */\nstatic const char ${NAME}[] = {${bytes}0x00};\n")
