CXX ?= $(shell command -v g++-14 >/dev/null 2>&1 && echo g++-14 || echo g++)
CXXFLAGS = -O3 -march=native -std=c++20 -fopenmp -fno-math-errno -fno-trapping-math -flto=auto

.PHONY: all data test clean

all: cpp/libselfplay.so cpp/libucimcts.so cpp/test_chess

cpp/libselfplay.so: cpp/mcts_selfplay.cpp cpp/chess.hpp cpp/lc0_policy_table.hpp
	$(CXX) $(CXXFLAGS) -shared -fPIC cpp/mcts_selfplay.cpp -o cpp/libselfplay.so

cpp/libucimcts.so: cpp/uci_mcts.cpp cpp/chess.hpp cpp/lc0_policy_table.hpp
	$(CXX) $(CXXFLAGS) -shared -fPIC cpp/uci_mcts.cpp -o cpp/libucimcts.so

cpp/test_chess: cpp/test_chess.cpp cpp/chess.hpp cpp/lc0_policy_table.hpp
	$(CXX) -O3 -march=native -std=c++20 cpp/test_chess.cpp -o cpp/test_chess

data: curations/positions_v2.fen

curations/positions_v2.fen: curations/positions_v2.fen.gz
	gzip -dkc curations/positions_v2.fen.gz > curations/positions_v2.fen

test: all
	./cpp/test_chess
	python3 tests/test_pipeline.py

clean:
	rm -f cpp/libselfplay.so cpp/libucimcts.so cpp/test_chess
