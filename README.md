# Conv Field Tracer

Check a convolutional encoder design before training. This offline Python CLI traces one spatial axis through a stack of convolution or floor-mode pooling layers and reports when a layer collapses the signal.

## Quick start

Download the repository, enter its directory and use Python 3.10 or newer. There are no packages to install or environment variables to configure.

    python trace_conv.py examples/encoder.json
    python -m unittest discover -s tests -v

The example starts with 32 samples. The final layer has 12 positions spaced two input samples apart. Its first position spans input coordinates −1 through 10, including padding.

## Input and results

Set length to a positive integer and layers to an ordered array. Each layer requires kernel. Optional stride and dilation default to one, and symmetric padding defaults to zero per side. Use integer dimensions. The output is an array of per-layer records. Length uses floor division. Field is the theoretical bounding span, which may contain gaps for dilated kernels. Jump is the spacing between output positions in original input units. Left gives the starting coordinate for position zero. Position i begins at left + i × jump.

trace_conv.py maintains the current length, field, jump and left offset in one pass. examples/ contains the encoder and tests/ checks its geometry. The tool assumes a single sequential path with symmetric zero padding. Branches and transposed convolutions are possible extensions. Use input files small enough to fit in memory. The program reads JSON locally and requires no weights or credentials.

See faq.md for interpretation, CONTRIBUTING.md for changes and LICENSE for licensing.
