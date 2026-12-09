# Arrays and axes

Not built yet: the next change to [`array`](../kitchen-math/src/array/mod.rs).

| | Today | Next |
|---|---|---|
| Input | A row-major `[rows, columns]` device buffer (dsp-kitchen's `[channels, samples]`) | One array type with a shape, strides and an axis |
| Works along | The last axis | Any axis |
| Who needs it | dsp-kitchen | lucem's N-D images, and dsp-kitchen unchanged |

With it, an FFT, a convolution, a median filter or a peak finder is one kernel for both projects.
It is designed before lucem's operations move here.
