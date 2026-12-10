# FAQ

## 1. What does the tracer calculate?

Output size and receptive-field geometry along one spatial axis after each layer.

## 2. What problem does it catch?

An oversized kernel can eliminate every output position. The tracer identifies the first such layer.

## 3. When should I use it?

Check an encoder design before allocating tensors or starting training.

## 4. Which measurements are reported?

Each row gives layer number, remaining length, bounding field, sampling jump and left offset.

## 5. Which language runs the calculation?

Python uses exact integer arithmetic for every dimension.

## 6. Which frameworks are required?

The command uses standard-library JSON and argparse and reads no framework-specific weights.

## 7. What system do I need?

Use a terminal with Python 3.10 or newer and enough memory for the JSON specification.

## 8. How do I install it?

Download the repository and enter its root directory. The script runs directly.

## 9. How do I configure a model?

Copy examples/encoder.json and edit length and the ordered layers array.

## 10. How do I run the example?

Execute python trace_conv.py examples/encoder.json.

## 11. Where are the calculations implemented?

The trace function in trace_conv.py handles geometry separately from file parsing.

## 12. How does the field grow?

Each layer adds dilation times kernel minus one, grouped as dilation × (kernel − 1), multiplied by the incoming jump.

## 13. What inputs are permitted?

Lengths, kernels, strides and dilations are positive integers. Padding is a nonnegative integer per side.

## 14. How do I locate output position three?

Using zero-based indices, add three times jump to left for its first input coordinate.

## 15. Can I use it for a rectangular image?

Trace height and width separately with their respective kernels and strides.

## 16. What happens on malformed input?

The CLI exits unsuccessfully and sends an Invalid model message to standard error.

## 17. Why can left be negative?

Padding places part of the first window before input coordinate zero.

## 18. Why is the output shorter than expected?

Check the effective kernel and stride. An incomplete final window is dropped under the floor rule.

## 19. How do I run regression checks?

Run python -m unittest discover -s tests -v from the project root.

## 20. How should I contribute?

Provide a small layer specification and hand-computed expected output alongside your change.

## 21. What does field omit?

It describes the bounding span. Dilation can leave positions inside that span unsampled.

## 22. Can I use this in a deployment review?

Use it as a static check and compare with the actual framework configuration, especially padding and pooling rules.

## 23. What could be added next?

Explicit asymmetric padding could describe models with unequal left and right borders.

## 24. Does the input need trained weights?

Only layer geometry is needed. Leave weights, credentials and private data out of the file.

## 25. Where can I find a worked interpretation?

README.md explains the final encoder row and how to map output indices to input coordinates.
