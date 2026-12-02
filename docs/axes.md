# Arrays and axes

Today every operation takes a row-major `[rows, columns]` device buffer (dsp-kitchen's
`[channels, samples]`) and works along the last axis. lucem's operations work on N-D images along
any axis. The shared form: one array type with a shape, strides and an axis to work along, so an
FFT, a convolution, a median filter or a peak finder is one kernel for both. To design before
lucem's code moves (plan 01, step 3).
