CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude
LDFLAGS  ?=

SRC      := src/matrix.cpp src/ols.cpp src/timeseries.cpp src/diagnostics.cpp
OBJ      := $(SRC:.cpp=.o)
LIB      := libecon.a

DEMO_SRC := examples/demo.cpp
DEMO_BIN := bin/demo

.PHONY: all clean run

all: $(LIB) $(DEMO_BIN)

$(LIB): $(OBJ)
	ar rcs $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

bin:
	mkdir -p bin

$(DEMO_BIN): $(DEMO_SRC) $(LIB) | bin
	$(CXX) $(CXXFLAGS) $(DEMO_SRC) -L. -lecon -o $@ $(LDFLAGS)

run: $(DEMO_BIN)
	./$(DEMO_BIN)

clean:
	rm -f $(OBJ) $(LIB)
	rm -rf bin
