# mlpack_sandbox

A sandbox for learning the [mlpack](https://www.mlpack.org/) C++ machine learning library.

The application trains a small LeNet-5 style convolutional network (or, with `--rnn`, a
recurrent LSTM network) on MNIST in a background thread and visualises it with
Dear ImGui / ImPlot:

* **Training** – per-batch loss with a moving average, train vs. validation accuracy
  (2,000 held-out samples), gradient norm and the cosine learning-rate schedule on a
  shared x axis; progress bar and a *Stop training* button.
* **Evaluation** (test set, after training) – confusion matrix, accuracy per digit,
  confidence histograms for correct vs. wrong predictions and a gallery of misclassified images.
* **Network** – a node-and-edge graph of the whole network (one node per feature map or
  digit, edges sized by kernel strength, and the per-map contributions to each digit's score
  for your drawing; hover over a node for its activation map and kernels), the first conv
  layer's kernels updating live during training, the feature
  maps your drawing produces in both conv layers, and weight/gradient histograms per layer.
  For the recurrent network, a *Sequence* tab shows how it reads your drawing row by row:
  the LSTM state and the class probabilities after every row.
* **Data** – a 2-D PCA of 1,000 held-out images colored by digit, computed from the raw
  pixels, the 256 features after the second pooling layer, or the 10 logits; the network
  projections are recomputed during training and can be replayed with a slider. Also the
  number of images per digit in each split and the average image of each digit.
* **Digit** – a 28x28 canvas where you draw a digit and see the prediction, the class
  probabilities and the centered/scaled image the network actually receives.

The plots and the network graph can be zoomed with the mouse wheel and panned by dragging;
a right-drag zooms into a box. A zoomed plot stops following new data until you double-click
it, which fits it again. The four training plots share the batch axis and zoom together.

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
mlpack_sandbox [--rnn] [path/to/MNIST_DATABASE]
```

Without a path the `MNIST_DATABASE` directory of this repository is used.

| Network | Option | Input | Test accuracy | Training time |
|---|---|---|---|---|
| CNN (`mlpack::FFN`) | | the whole 28x28 image | 97.7% | about 1 minute |
| LSTM (`mlpack::RNN`) | `--rnn` | one row of 28 pixels per time step, 28 steps | 95.3% | about 2.5 minutes (240k samples) |

## Changing the network

The layers are defined in `source/MVC/Model.cpp`, in `BuildArchitecture(FFNType&)` for the
feed-forward network and `BuildArchitecture(RNNType&)` for the recurrent one. All views read
the structure from the built network (layer types, output shapes, parameter layout), so
the graph, filters, feature maps, histograms and embeddings follow any change. A network
must end with `Linear(10)` + `LogSoftMax`; the feed-forward one gets the 28x28 image, the
recurrent one a row of 28 pixels per step. Convolution, max/mean pooling, recurrent (LSTM,
GRU) and linear layers get their own column in the graph; activation functions are shown
merged into the layer before them. The layer list is printed at startup, e.g.:

```
Network: conv1 6@24x24 -> pool1 6@12x12 -> conv2 16@8x8 -> pool2 16@4x4 -> dense1 10 (5142 parameters)
Network: 28 rows of 28 pixels -> lstm1 64 -> dense1 10 (24650 parameters)
```

Both network types share one implementation, `NetworkImpl<NetType>`. A type trait,
`IsRecurrent<NetType>`, is true for any `mlpack::RNN<...>`, and `if constexpr` branches on
it at compile time for the parts that differ: how the network is constructed, the data
layout (`DataType<NetType>` is `arma::mat` for an FFN and `arma::cube` for an RNN), and
stepping the recurrent layers through time. The training schedule is a variable template,
`SCHEDULE<NetType>`, specialized for the RNN. `NetworkFor<Model::NetworkType>` maps the
startup choice to the mlpack type, and the rest of the model uses the type-erased
`NetworkBase` interface.
