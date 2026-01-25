# Makefile for ECG BNN Inference

# Compiler settings
CC = gcc
CFLAGS = -Wall -O2 -std=c99 -Iextracted_weights/ecg_5class
LDFLAGS = -lm

# Source files
SRCS = main.c inf_engine.c
OBJS = $(SRCS:.c=.o)

# Output binary
TARGET = ecg_inference

# Default target
all: $(TARGET)

# Build the executable
$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(LDFLAGS)
	@echo ""
	@echo "✅ Build successful! Run with:"
	@echo "  ./$(TARGET) <path_to_npy_file>"
	@echo ""
	@echo "Or test with random files:"
	@echo "  make test N=10"

# Compile source files
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Clean build artifacts
clean:
	rm -f $(OBJS) $(TARGET)
	@echo "Cleaned build artifacts"

# Run with example file
run: $(TARGET)
	./$(TARGET) "ECG_Dataset/ECG-5/1 N/N_11.npy"

# Test with N random files (default N=50)
N ?= 50
test: $(TARGET)
	@chmod +x test_random.py 2>/dev/null || true
	@python3 test_random.py $(N)

# Help target
help:
	@echo "ECG BNN Inference Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  make              - Build the inference engine"
	@echo "  make clean        - Remove build artifacts"
	@echo "  make run          - Build and run with example file"
	@echo "  make test N=<num> - Test with N random files (default N=50)"
	@echo "  make help         - Show this help message"
	@echo ""
	@echo "Examples:"
	@echo "  make test         - Test with 50 random files"
	@echo "  make test N=10    - Test with 10 random files"
	@echo "  make test N=100   - Test with 100 random files"
	@echo ""
	@echo "Single file usage:"
	@echo "  ./ecg_inference <path_to_npy_file>"

.PHONY: all clean run test help
