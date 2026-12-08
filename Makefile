CXX ?= g++
CXXFLAGS ?= -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror

.PHONY: all test serve clean

all: solvers/fast_pbqp

solvers/fast_pbqp: solvers/fast_pbqp.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	PYTHONPATH=. python3 tests/test_regalloc_studio.py

serve: all
	python3 server.py

clean:
	rm -f solvers/fast_pbqp
	rm -rf __pycache__ tests/__pycache__
