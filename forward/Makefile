# Makefile

# Compiler
HIPCC = hipcc

# Source and target
SRC = emb_segment_reduce_fwd.hip
TARGET = applications_emb_segment_reduce_fwd

# Compiler flags
CFLAGS = -O3

# Default target
all: $(TARGET)

$(TARGET): $(SRC)
	$(HIPCC) $(CFLAGS) -o $@ $<

# Clean rule
clean:
	rm -f $(TARGET)


