#!/usr/bin/env zsh
sw_vers 2>/dev/null || uname -a
sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize hw.cachelinesize 2>/dev/null \
  || lscpu
g++ --version | head -n 2
python3 -c "import sys, numpy; print(sys.version.split()[0], numpy.__version__)"