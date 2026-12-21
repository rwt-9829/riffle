// Windows opens stdin and stdout as text and would rewrite bytes in the float data the tools exchange.
#pragma once
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
static const int binary_io = (_setmode(0, _O_BINARY), _setmode(1, _O_BINARY));
#endif
