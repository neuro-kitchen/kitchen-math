# kitchen-math

The general math of the neuro-kitchen projects ([dsp-kitchen](https://github.com/neuro-kitchen/dsp-kitchen),
lucem, garnish, [kitchen](https://github.com/neuro-kitchen/kitchen)), written once in CubeCL on top of
[kitchen-compute](https://github.com/neuro-kitchen/kitchen-compute): statistics, linear algebra,
clustering, FFT, general signal tools (convolution, filters, peaks, windows) and interpolation. Each
operation runs on the device (CUDA, wgpu, HIP, CPU) and, where one exists, has a host version the
device results are checked against.

Domain code stays in the projects: recordings and spike detection in dsp-kitchen, image filters and
morphology in lucem, plots and tests in garnish.

Status: early work in progress.
