# mlpack_sandbox

A sandbox for learning the [mlpack](https://www.mlpack.org/) C++ machine learning library.

The application trains a small LeNet-5 style convolutional network on MNIST in a
background thread and visualises it with Dear ImGui / ImPlot:

* live plots of the per-batch loss and gradient norm, a progress bar and a *Stop training* button;
* the test-set accuracy once training finishes;
* a 28x28 canvas where you can draw a digit and see the network's prediction and class probabilities.

![model](/Neural_network.svg)

## Dependencies

All dependencies are downloaded automatically by the superbuild:

| Library | Version | Notes |
|---|---|---|
| mlpack | 4.8.0 | header-only |
| Armadillo | 15.8.0 | header-only; on Windows uses the bundled OpenBLAS (`examples/lib_win64`) |
| ensmallen | 3.11.2 | header-only |
| cereal | 1.3.2 | header-only |
| GLFW | 3.4 | built from source |
| Dear ImGui | 1.93.1 | compiled into the app |
| ImPlot | 1.1 | compiled into the app |

On Linux/macOS a system BLAS and LAPACK are required instead of the bundled OpenBLAS.

## Build

Requires CMake ≥ 3.20 and a C++17 compiler (tested with Visual Studio 2022).

```sh
cmake -S superbuild -B build
cmake --build build --config Release
```

The executable ends up in `build/mlpack_sandbox/src/mlpack_sandbox-build/<Config>/`.
Use the **Release** configuration for training: Debug builds keep Armadillo's
bounds checks and are much slower.

## Run

```sh
mlpack_sandbox [path/to/MNIST_DATABASE]
```

Without an argument the `MNIST_DATABASE` directory of this repository is used.
