# Makefile

# Compiler
HIPCC = hipcc

# Source and target
SRC = emb_segment_reduce_bwd.hip
TARGET = applications_emb_segment_reduce_bwd

# Compiler flags
CFLAGS = -O3

# Default target
all: $(TARGET)

$(TARGET): $(SRC)
	$(HIPCC) $(CFLAGS) -o $@ $<

# Clean rule
clean:
	rm -f $(TARGET)


