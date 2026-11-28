#include "Model.h"

#include <mlpack/core.hpp>
#include <mlpack/methods/ann/ann.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cctype>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#if defined(__GNUG__)
#include <cxxabi.h>
#endif

#include "MNISTReader.h"

std::string Model::Shape::ToString() const
{
    if (width == 1 && height == 1)
        return std::to_string(maps);
    return std::to_string(maps) + "@" + std::to_string(width) + "x" + std::to_string(height);
}

const Model::NetworkSnapshot::Layer* Model::NetworkSnapshot::Find(int layer) const
{
    for (const Layer& l : layers)
        if (l.layer == layer)
            return &l;
    return nullptr;
}

namespace
{
    // Training hyper-parameters.
    //! Training length and cosine-decayed learning rate; each network type has its own (SCHEDULE).
    struct Schedule
    {
        size_t maxIterations;   //!< Number of samples visited.
        double stepSize;        //!< Initial learning rate...
        double minStepSize;     //!< ...decayed down to this value.
    };
    constexpr size_t BATCH_SIZE = 100;

    // Monitoring.
    constexpr size_t VALIDATION_SIZE = 2'000;       // Held out from the training set.
    constexpr size_t TRAIN_EVAL_SIZE = 2'000;       // Training subset used to measure training accuracy.
    constexpr size_t EVAL_INTERVAL = 50;            // Batches between accuracy measurements.
    constexpr size_t SNAPSHOT_INTERVAL = 5;         // Batches between parameter snapshots.
    constexpr size_t TEST_CHUNK = 1'000;            // Test samples predicted per chunk.
    constexpr size_t MAX_MISCLASSIFIED = 48;        // Misclassified test samples kept for display.
    constexpr size_t EMBEDDING_SIZE = 1'000;        // Validation samples projected with PCA.

    constexpr int N = Model::IMAGE_SIZE;
    constexpr double PI = 3.14159265358979323846;

    // He initialization suits the (Leaky)ReLU layers. The uniform [-1, 1]
    // RandomInitialization produced logits in the hundreds (initial loss ~126
    // instead of ln(10) ~ 2.3) and trained very slowly.
    using FFNType = mlpack::FFN<mlpack::NegativeLogLikelihood, mlpack::HeInitialization>;
    // HeInitialization scales by each layer's total weight count, which leaves an
    // LSTM with tiny weights that learn very slowly; small uniform weights work.
    using RNNType = mlpack::RNN<mlpack::NegativeLogLikelihood, mlpack::RandomInitialization>;

    // --- Compile-time description of the network types -------------------------
    //
    // Everything that differs between a feed-forward and a recurrent network (how
    // the network is constructed, the shape of the data, how to run it) is chosen
    // at compile time from these traits, so NetworkImpl<FFNType> and
    // NetworkImpl<RNNType> (below) share one implementation.

    //! True for mlpack::RNN<...>, whatever its template arguments.
    template<typename NetType>
    struct IsRecurrent : std::false_type {};
    template<typename OutputLayer, typename Initialization, typename MatType>
    struct IsRecurrent<mlpack::RNN<OutputLayer, Initialization, MatType>> : std::true_type {};
    template<typename NetType>
    inline constexpr bool IS_RECURRENT = IsRecurrent<NetType>::value;

    //! Data the network trains on: one column per image (FFN), or
    //! (pixels per row) x images x rows (RNN: slice t holds row t of every image).
    template<typename NetType>
    using DataType = std::conditional_t<IS_RECURRENT<NetType>, arma::cube, arma::mat>;

    //! The mlpack network type for a Model::NetworkType.
    template<Model::NetworkType Type>
    struct NetworkFor;
    template<>
    struct NetworkFor<Model::NetworkType::FeedForward> { using type = FFNType; };
    template<>
    struct NetworkFor<Model::NetworkType::Recurrent> { using type = RNNType; };

    //! Training schedule of each network type (cosine decay from stepSize to minStepSize).
    //! CNN, test accuracy after 80k samples (~1.4 epochs): constant 1.2e-3: 96.6%,
    //! cosine 2e-3 -> 2e-4: 96.7%, cosine 3e-3 -> 1e-4: 97.7%.
    template<typename NetType>
    inline constexpr Schedule SCHEDULE{ 80'000, 3e-3, 1e-4 };
    //! LSTM(64), test accuracy: 3e-3 for 80k samples: 73.7%, 240k: 86.6%; 1e-2 for 80k: 92.5%,
    //! 240k (~4 epochs, 2.5 minutes): 95.3%; 2e-2: 92.9%, 3e-2: 91.0%; LSTM(128) with 1e-2: 91.9%.
    template<>
    inline constexpr Schedule SCHEDULE<RNNType>{ 240'000, 1e-2, 1e-4 };

    //! Range of the uniform initial weights of a recurrent network.
    constexpr double RNN_INIT_RANGE = 0.1;

    /*
     * The networks. They can be changed freely: the views read the structure from
     * the built network (see DescribeNetwork()). Requirements: the last Linear
     * layer has NUM_CLASSES outputs and is followed only by LogSoftMax (the output
     * layer is NegativeLogLikelihood). The feed-forward network gets the 28x28
     * image, the recurrent one a row of 28 pixels per time step.
     *
     * LeNet-5 like architecture:
     *   28x28x1 --- conv (6 filters 5x5, stride 1) ---> 24x24x6
     *           --- LeakyReLU
     *           --- max pooling (2x2, stride 2) ------> 12x12x6
     *           --- conv (16 filters 5x5, stride 1) --> 8x8x16
     *           --- LeakyReLU
     *           --- max pooling (2x2, stride 2) ------> 4x4x16
     *           --- dense ----------------------------> 10
     *           --- LogSoftMax
     */
    void BuildArchitecture(FFNType& net)
    {
        net.Add<mlpack::Convolution>(6, 5, 5, 1, 1, 0, 0);     // maps, kernel width/height, stride, padding
        net.Add<mlpack::LeakyReLU>();
        net.Add<mlpack::MaxPooling>(2, 2, 2, 2, true);
        net.Add<mlpack::Convolution>(16, 5, 5, 1, 1, 0, 0);
        net.Add<mlpack::LeakyReLU>();
        net.Add<mlpack::MaxPooling>(2, 2, 2, 2, true);
        net.Add<mlpack::Linear>(Model::NUM_CLASSES);
        net.Add<mlpack::LogSoftMax>();
        net.InputDimensions() = { size_t(N), size_t(N) };


        /*net.Add<mlpack::Convolution>(8, 3, 3, 1, 1, 0, 0);    // 28x28x1  -> 26x26x8
        net.Add<mlpack::ReLU>();
        net.Add<mlpack::MaxPooling>(2, 2, 2, 2, true);        //          -> 13x13x8
        net.Add<mlpack::Convolution>(12, 3, 3, 1, 1, 0, 0);   //          -> 11x11x12
        net.Add<mlpack::LeakyReLU>();
        net.Add<mlpack::MaxPooling>(2, 2, 2, 2, true);        //          -> 5x5x12 (floor of 11/2)
        net.Add<mlpack::Linear>(32);                          // 300      -> 32
        net.Add<mlpack::LeakyReLU>();
        net.Add<mlpack::Linear>(Model::NUM_CLASSES);          // 32       -> 10
        net.Add<mlpack::LogSoftMax>();
        net.InputDimensions() = { size_t(N), size_t(N) };*/

        
        /*net.Add<mlpack::Linear>(16);                      // 784 pixels -> 16
        net.Add<mlpack::ReLU>();
        net.Add<mlpack::Linear>(16);                      // 16 -> 16
        net.Add<mlpack::ReLU>();
        net.Add<mlpack::Linear>(Model::NUM_CLASSES);      // 16 -> 10
        net.Add<mlpack::LogSoftMax>();
        net.InputDimensions() = { size_t(N), size_t(N) };*/
    }

    /*
     * Recurrent network: reads the image top to bottom, one row of 28 pixels per
     * time step, and classifies it after the last row.
     *   28 pixels/step --- LSTM (64 units) ---> 64   (state carried to the next step)
     *                  --- dense -------------> 10   (only used after the last step)
     *                  --- LogSoftMax
     */
    void BuildArchitecture(RNNType& net)
    {
        net.Add<mlpack::LSTM>(64);
        net.Add<mlpack::Linear>(Model::NUM_CLASSES);
        net.Add<mlpack::LogSoftMax>();
        net.InputDimensions() = { size_t(N) };      // One image row per time step.
    }

    //! Construct a network: an RNN backpropagates through all N rows and has one label per image.
    template<typename NetType>
    NetType MakeNetwork()
    {
        if constexpr (IS_RECURRENT<NetType>)
            return NetType(N /* BPTT steps */, true /* single response per sequence */,
                           mlpack::NegativeLogLikelihood(), mlpack::RandomInitialization(-RNN_INIT_RANGE, RNN_INIT_RANGE));
        else
            return NetType();
    }

    //! Images (one column each, row-major pixels) in the layout the network expects.
    template<typename NetType>
    DataType<NetType> ToPredictors(const arma::mat& images)
    {
        if constexpr (IS_RECURRENT<NetType>)
        {
            arma::cube sequences(N, images.n_cols, N);
            for (int row = 0; row < N; ++row)
                sequences.slice(row) = images.rows(row * N, row * N + N - 1);
            return sequences;
        }
        else
            return images;
    }

    //! Labels (1 x images) in the layout the network expects.
    template<typename NetType>
    DataType<NetType> ToResponses(arma::mat labels)
    {
        if constexpr (IS_RECURRENT<NetType>)
        {
            arma::cube responses(1, labels.n_cols, 1);
            responses.slice(0) = labels;
            return responses;
        }
        else
            return labels;
    }

    //! "LSTM" -> "lstm".
    std::string Lowercase(std::string text)
    {
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return text;
    }

    //! "class mlpack::LeakyReLUType<arma::Mat<double> >" -> "LeakyReLU".
    std::string LayerTypeName(const mlpack::Layer<arma::mat>& layer)
    {
        std::string name = typeid(layer).name();
#if defined(__GNUG__)
        int status = 0;
        if (char* demangled = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status))
        {
            name = demangled;
            std::free(demangled);
        }
#endif
        name = name.substr(0, name.find('<'));
        const size_t scope = name.rfind("::");
        if (scope != std::string::npos)
            name = name.substr(scope + 2);
        else if (const size_t space = name.rfind(' '); space != std::string::npos)
            name = name.substr(space + 1);
        if (name.size() > 4 && name.compare(name.size() - 4, 4, "Type") == 0)
            name.resize(name.size() - 4);
        return name;
    }

    Model::Shape ToShape(const std::vector<size_t>& dims)
    {
        Model::Shape shape;
        // A vector, possibly reported as (n x 1 x ...) (e.g. Linear's output).
        if (!dims.empty() && std::all_of(dims.begin() + 1, dims.end(), [](size_t d) { return d == 1; }))
        {
            shape.maps = int(dims[0]);      // A vector: one 1x1 "map" per value.
            return shape;
        }
        if (dims.size() >= 2)
        {
            shape.width = int(dims[0]);
            shape.height = int(dims[1]);
            for (size_t i = 2; i < dims.size(); ++i)
                shape.maps *= int(dims[i]);
        }
        return shape;
    }

    /*!
     * Read the layer structure of a network whose parameters have been
     * initialized. Throws if the network can't classify MNIST digits.
     */
    template<typename NetType>
    Model::Architecture DescribeNetwork(NetType& net)
    {
        using Kind = Model::LayerInfo::Kind;
        Model::Architecture arch;
        if constexpr (IS_RECURRENT<NetType>)
        {
            arch.recurrent = true;
            arch.steps = N;
        }
        const auto& layers = net.Network();
        std::vector<size_t> inputDims = net.InputDimensions();
        int convCount = 0, poolCount = 0, denseCount = 0, recurrentCount = 0;
        size_t offset = 0;

        for (size_t i = 0; i < layers.size(); ++i)
        {
            mlpack::Layer<arma::mat>* layer = layers[i];
            Model::LayerInfo info;
            info.type = LayerTypeName(*layer);
            info.input = ToShape(inputDims);
            info.output = ToShape(layer->OutputDimensions());
            info.weightOffset = offset;
            info.weightCount = layer->WeightSize();
            info.displayLayer = int(i);
            offset += info.weightCount;

            if (auto* conv = dynamic_cast<mlpack::Convolution<arma::mat>*>(layer))
            {
                info.kind = Kind::Convolution;
                info.name = "conv" + std::to_string(++convCount);
                info.kernelWidth = int(conv->KernelWidth());
                info.kernelHeight = int(conv->KernelHeight());
            }
            else if (dynamic_cast<mlpack::MaxPooling<arma::mat>*>(layer) ||
                     dynamic_cast<mlpack::MeanPooling<arma::mat>*>(layer))
            {
                info.kind = Kind::Pooling;
                info.name = "pool" + std::to_string(++poolCount);
            }
            else if (dynamic_cast<mlpack::Linear<arma::mat>*>(layer))
            {
                info.kind = Kind::Dense;
                info.name = "dense" + std::to_string(++denseCount);
            }
            else if (dynamic_cast<mlpack::RecurrentLayer<arma::mat>*>(layer))
            {
                info.kind = Kind::Recurrent;
                info.name = Lowercase(info.type) + std::to_string(++recurrentCount);   // "lstm1", "gru1", ...
            }
            else
            {
                info.name = info.type;
            }
            if (info.kind != Kind::Other)
                arch.stages.push_back(int(i));
            if (info.kind == Kind::Dense)
                arch.logitsLayer = int(i);
            arch.layers.push_back(std::move(info));
            inputDims = layer->OutputDimensions();
        }

        // Show a layer's output after the activation functions that follow it
        // (parameter-free layers that keep the shape), but never after the final
        // (Log)Softmax, so the last dense layer shows the raw class scores.
        for (int s : arch.stages)
        {
            Model::LayerInfo& info = arch.layers[s];
            for (size_t next = size_t(s) + 1; next < arch.layers.size(); ++next)
            {
                const Model::LayerInfo& candidate = arch.layers[next];
                if (candidate.kind != Kind::Other || candidate.weightCount != 0 ||
                    candidate.output.Size() != info.output.Size() ||
                    candidate.type == "LogSoftMax" || candidate.type == "Softmax")
                    break;
                info.displayLayer = int(next);
            }
        }

        if (arch.logitsLayer < 0 || arch.layers[arch.logitsLayer].output.Size() != Model::NUM_CLASSES)
            throw std::runtime_error("BuildArchitecture(): the last Linear layer must have " +
                                     std::to_string(Model::NUM_CLASSES) + " outputs.");
        if (arch.logitsLayer == 0)
            throw std::runtime_error("BuildArchitecture(): the network needs at least one layer before the last Linear layer.");
        arch.featureLayer = arch.logitsLayer - 1;   // The exact input of the classifier.

        for (int s : arch.stages)
        {
            if (!arch.description.empty())
                arch.description += " -> ";
            arch.description += arch.layers[s].name + " " + arch.layers[s].output.ToString();
        }
        return arch;
    }

    double CosineStepSize(const Schedule& schedule, size_t samplesSeen)
    {
        const double t = std::min(1.0, double(samplesSeen) / double(schedule.maxIterations));
        return schedule.minStepSize + 0.5 * (schedule.stepSize - schedule.minStepSize) * (1.0 + std::cos(PI * t));
    }

    /*!
     * Project the columns of `features` (dimensions x samples) onto their first
     * two principal components. If `previousAxes` holds the axes of an earlier
     * projection, the signs are flipped to match it so consecutive frames don't
     * mirror each other.
     */
    bool ProjectPCA(const arma::mat& features, arma::mat* previousAxes, Model::Projection& frame)
    {
        arma::mat coeff, score;
        arma::vec latent;
        if (!arma::princomp(coeff, score, latent, arma::mat(features.t())) || coeff.n_cols < 2)
            return false;

        if (previousAxes != nullptr)
        {
            if (previousAxes->n_rows == coeff.n_rows)
                for (arma::uword k = 0; k < 2; ++k)
                    if (arma::dot(coeff.col(k), previousAxes->col(k)) < 0.0)
                    {
                        coeff.col(k) *= -1.0;
                        score.col(k) *= -1.0;
                    }
            *previousAxes = coeff.cols(0, 1);
        }

        frame.x = arma::conv_to<std::vector<float>>::from(score.col(0));
        frame.y = arma::conv_to<std::vector<float>>::from(score.col(1));
        const double total = arma::accu(latent);
        for (int k = 0; k < 2; ++k)
            frame.explained[k] = total > 0.0 ? float(latent(k) / total) : 0.f;
        return true;
    }

    Model::Image ColumnToImage(const double* column)
    {
        Model::Image image{};
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c)
                image[r][c] = float(column[r * N + c]);
        return image;
    }

    float Sample(const Model::Image& img, float x, float y)
    {
        // Bilinear sample at pixel coordinates (x, y); outside is 0.
        const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
        const float fx = x - x0, fy = y - y0;
        auto at = [&](int r, int c) {
            return (r >= 0 && r < N && c >= 0 && c < N) ? img[r][c] : 0.f;
        };
        return (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x0 + 1)) +
               fy * ((1 - fx) * at(y0 + 1, x0) + fx * at(y0 + 1, x0 + 1));
    }

    /*!
     * Make a free-hand drawing look like an MNIST sample: MNIST digits are
     * scaled to fit a 20x20 box and then centered by their center of mass in
     * the 28x28 image. Returns false if the drawing is empty.
     */
    bool NormalizeLikeMNIST(const Model::Image& in, Model::Image& out)
    {
        int top = N, bottom = -1, left = N, right = -1;
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c)
                if (in[r][c] > 0.05f)
                {
                    top = std::min(top, r); bottom = std::max(bottom, r);
                    left = std::min(left, c); right = std::max(right, c);
                }
        if (bottom < 0)
            return false;

        const float width = float(right - left + 1), height = float(bottom - top + 1);
        const float scale = 20.f / std::max(width, height);
        const float centerX = (left + right + 1) / 2.f, centerY = (top + bottom + 1) / 2.f;

        Model::Image scaled{};
        double mass = 0, massX = 0, massY = 0;
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c)
            {
                const float sx = centerX + (c + 0.5f - N / 2.f) / scale - 0.5f;
                const float sy = centerY + (r + 0.5f - N / 2.f) / scale - 0.5f;
                const float v = std::clamp(Sample(in, sx, sy), 0.f, 1.f);
                scaled[r][c] = v;
                mass += v; massX += v * (c + 0.5); massY += v * (r + 0.5);
            }

        out = {};
        if (mass <= 0)
            return false;
        const int dx = int(std::lround(N / 2.0 - massX / mass));
        const int dy = int(std::lround(N / 2.0 - massY / mass));
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c)
            {
                const int sr = r - dy, sc = c - dx;
                if (sr >= 0 && sr < N && sc >= 0 && sc < N)
                    out[r][c] = scaled[sr][sc];
            }
        return true;
    }
}

class TrainingMonitor;

/*!
 * The network, type-erased so the Model doesn't depend on the network type.
 * Implemented by NetworkImpl<FFNType> and NetworkImpl<RNNType> below. Images
 * are always passed as one column per image (row-major pixels, like
 * MNISTReader); the implementation converts them to the network's layout.
 */
class NetworkBase
{
public:
    //! Visitor for Forward(): called with (time step, layer index, layer output).
    using Visitor = std::function<void(size_t, size_t, const arma::mat&)>;

    virtual ~NetworkBase() = default;

    //! Build the network and its evaluator, initialize the parameters and fill `arch`.
    virtual void Build() = 0;
    virtual const arma::mat& Parameters() const = 0;
    virtual Schedule TrainingSchedule() const = 0;
    //! Train on `images` with `labels` (1 x images); returns the final objective.
    virtual double Train(arma::mat images, arma::mat labels, ens::Adam& optimizer, TrainingMonitor& monitor) = 0;
    //! Copy the current parameters into the evaluator.
    virtual void SyncEvaluator() = 0;
    //! Log-probabilities (NUM_CLASSES x images), from the trained network or the evaluator.
    virtual arma::mat Classify(const arma::mat& images, bool useEvaluator) = 0;
    /*!
     * Run `images` through layers [0, lastLayer], one layer at a time, calling
     * visit(step, layer, output) after each layer (a recurrent network does this for
     * every time step). Returns the output of `lastLayer` after the last step.
     * FFN::Forward(begin, end) can't be used for this: it sizes its output for the
     * network's last layer.
     */
    virtual arma::mat Forward(const arma::mat& images, size_t lastLayer, bool useEvaluator, const Visitor& visit) = 0;

    Model::Architecture arch;       //!< Structure of the network (DescribeNetwork()).

    arma::mat validationData, trainEvalData;
    arma::urowvec validationLabels, trainEvalLabels;

    arma::mat embeddingData;        //!< EMBEDDING_SIZE validation images, sorted by digit.
    arma::mat featureAxes;          //!< Principal axes of the previous projections (keeps signs stable).
    arma::mat logitAxes;
};

/*!
 * ensmallen callback: forwards per-batch statistics to the Model, applies the
 * cosine learning-rate schedule and stops the optimizer when requested.
 */
class TrainingMonitor
{
public:
    TrainingMonitor(Model& model, const Schedule& schedule) : mModel(model), mSchedule(schedule) {}

    template<typename OptimizerType, typename FunctionType, typename MatType>
    void BeginOptimization(OptimizerType& optimizer, FunctionType&, MatType&)
    {
        optimizer.StepSize() = CosineStepSize(mSchedule, 0) * double(optimizer.BatchSize());
    }

    template<typename OptimizerType, typename FunctionType, typename MatType>
    bool Evaluate(OptimizerType& optimizer, FunctionType&, const MatType&, const double objective)
    {
        mLastLoss = objective / double(optimizer.BatchSize());
        return false;
    }

    template<typename OptimizerType, typename FunctionType, typename MatType, typename GradType>
    bool Gradient(OptimizerType& optimizer, FunctionType&, const MatType&, const GradType& gradient)
    {
        // ensmallen >= 3.10 divides the step size by the batch size; report the effective rate.
        const double learningRate = optimizer.StepSize() / double(optimizer.BatchSize());
        return mModel.OnBatch(mLastLoss, learningRate, optimizer.BatchSize(), gradient.memptr(), gradient.n_elem);
    }

    template<typename OptimizerType, typename FunctionType, typename MatType>
    bool StepTaken(OptimizerType& optimizer, FunctionType&, MatType&)
    {
        // Since ensmallen 3.10 SGD-like optimizers divide the step size by the
        // batch size. Adam is invariant to gradient scale, so multiply it back.
        optimizer.StepSize() = CosineStepSize(mSchedule, mModel.mSamplesSeen.load()) * double(optimizer.BatchSize());
        return false;
    }

private:
    Model& mModel;
    const Schedule mSchedule;
    double mLastLoss = 0.0;
};

namespace
{
    /*!
     * NetworkBase for an mlpack network type (FFNType or RNNType). The
     * differences between the two are resolved at compile time (IS_RECURRENT).
     */
    template<typename NetType>
    class NetworkImpl final : public NetworkBase
    {
    public:
        static constexpr bool RECURRENT = IS_RECURRENT<NetType>;

        void Build() override
        {
            // Initialize the parameters now (Train() would otherwise do it) so the
            // structure can be read. The evaluator only ever receives copies.
            BuildArchitecture(mNet);
            BuildArchitecture(mEvaluator);
            mNet.Reset();
            arch = DescribeNetwork(mNet);
        }

        const arma::mat& Parameters() const override { return mNet.Parameters(); }
        Schedule TrainingSchedule() const override { return SCHEDULE<NetType>; }

        double Train(arma::mat images, arma::mat labels, ens::Adam& optimizer, TrainingMonitor& monitor) override
        {
            if constexpr (RECURRENT)
            {
                arma::cube predictors = ToPredictors<NetType>(images);
                images.reset();     // The network got a rearranged copy; free the original.
                return mNet.Train(std::move(predictors), ToResponses<NetType>(std::move(labels)), optimizer, monitor);
            }
            else
                return mNet.Train(std::move(images), std::move(labels), optimizer, monitor);
        }

        void SyncEvaluator() override { mEvaluator.Parameters() = mNet.Parameters(); }

        arma::mat Classify(const arma::mat& images, bool useEvaluator) override
        {
            DataType<NetType> output;
            Select(useEvaluator).Predict(ToPredictors<NetType>(images), output);
            if constexpr (RECURRENT)
                return output.slice(output.n_slices - 1);   // Single response: the prediction after the last row.
            else
                return output;
        }

        arma::mat Forward(const arma::mat& images, size_t lastLayer, bool useEvaluator, const Visitor& visit) override
        {
            const auto& layers = Select(useEvaluator).Network();
            const size_t count = images.n_cols;
            lastLayer = std::min(lastLayer, layers.size() - 1);

            // The recurrent layers keep their state from one step to the next; in
            // forward-only mode one step of storage is enough (as in RNN::Predict()).
            std::vector<mlpack::RecurrentLayer<arma::mat>*> recurrent;
            if constexpr (RECURRENT)
                for (mlpack::Layer<arma::mat>* layer : layers)
                    if (auto* r = dynamic_cast<mlpack::RecurrentLayer<arma::mat>*>(layer))
                    {
                        r->ClearRecurrentState(0, count);
                        recurrent.push_back(r);
                    }

            const size_t steps = RECURRENT ? size_t(N) : 1;
            const size_t rowsPerStep = images.n_rows / steps;
            arma::mat activation;
            for (size_t t = 0; t < steps; ++t)
            {
                for (mlpack::RecurrentLayer<arma::mat>* r : recurrent)
                {
                    r->CurrentStep(t, t + 1 == steps);
                    r->OnStepChanged(t, count, count, false);
                }
                activation = images.rows(t * rowsPerStep, (t + 1) * rowsPerStep - 1);
                for (size_t i = 0; i <= lastLayer; ++i)
                {
                    arma::mat next(layers[i]->OutputSize(), count);
                    layers[i]->Forward(activation, next);
                    activation = std::move(next);
                    visit(t, i, activation);
                }
            }
            return activation;
        }

    private:
        NetType& Select(bool useEvaluator) { return useEvaluator ? mEvaluator : mNet; }

        NetType mNet = MakeNetwork<NetType>();
        // Same architecture; receives a copy of the parameters for the periodic
        // accuracy checks, so the network being trained is never disturbed (and
        // its training data is never copied).
        NetType mEvaluator = MakeNetwork<NetType>();
    };

    template<Model::NetworkType Type>
    std::unique_ptr<NetworkBase> CreateNetwork()
    {
        return std::make_unique<NetworkImpl<typename NetworkFor<Type>::type>>();
    }

    std::unique_ptr<NetworkBase> CreateNetwork(Model::NetworkType type)
    {
        switch (type)
        {
        case Model::NetworkType::Recurrent:
            return CreateNetwork<Model::NetworkType::Recurrent>();
        case Model::NetworkType::FeedForward:
        default:
            return CreateNetwork<Model::NetworkType::FeedForward>();
        }
    }

    size_t CountCorrect(NetworkBase& net, const arma::mat& data, const arma::urowvec& labels)
    {
        const arma::urowvec predicted = arma::index_max(net.Classify(data, true), 0);
        return arma::accu(predicted == labels);
    }
}

Model::Model(std::string mnistDataPath, NetworkType type)
    : mNetwork(CreateNetwork(type)), mDataPath(std::move(mnistDataPath))
{
}

Model::~Model()
{
    Shutdown();
}

void Model::StartTraining()
{
    if (mThread.joinable())
        return;
    mThread = std::thread(&Model::Run, this);
}

void Model::StopTraining()
{
    mStopRequested = true;
}

void Model::Shutdown()
{
    mShutdownRequested = true;
    mStopRequested = true;
    if (mThread.joinable())
        mThread.join();
}

Model::Status Model::GetStatus() const
{
    Status status;
    status.state = mState.load();
    status.samplesSeen = mSamplesSeen.load();
    status.totalSamples = mTotalSamples.load();
    std::lock_guard<std::mutex> lock(mMutex);
    status.message = mMessage;
    status.testAccuracy = mTestAccuracy;
    return status;
}

namespace
{
    template<typename T>
    void AppendNew(std::vector<T>& destination, const std::vector<T>& source)
    {
        if (destination.size() < source.size())
            destination.insert(destination.end(), source.begin() + destination.size(), source.end());
    }
}

void Model::CopyNewHistory(History& history) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    AppendNew(history.loss, mHistory.loss);
    AppendNew(history.gradientNorm, mHistory.gradientNorm);
    AppendNew(history.learningRate, mHistory.learningRate);
}

void Model::CopyNewAccuracy(std::vector<AccuracyPoint>& points) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    AppendNew(points, mAccuracy);
}

std::shared_ptr<const Model::Architecture> Model::GetArchitecture() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mArchitecture;
}

std::shared_ptr<const Model::NetworkSnapshot> Model::GetSnapshot() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mSnapshot;
}

std::shared_ptr<const Model::Evaluation> Model::GetEvaluation() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mEvaluation;
}

bool Model::OnBatch(double loss, double learningRate, size_t batchSize,
                    const double* gradient, size_t gradientSize)
{
    double squaredNorm = 0.0;
    for (size_t i = 0; i < gradientSize; ++i)
        squaredNorm += gradient[i] * gradient[i];

    {
        std::lock_guard<std::mutex> lock(mMutex);
        mHistory.loss.push_back(float(loss));
        mHistory.gradientNorm.push_back(float(std::sqrt(squaredNorm)));
        mHistory.learningRate.push_back(float(learningRate));
    }
    mSamplesSeen += batchSize;
    ++mBatches;

    if (mBatches == 1 || mBatches % SNAPSHOT_INTERVAL == 0)
        TakeSnapshot(mBatches, gradient, gradientSize);
    if (mBatches == 1 || mBatches % EVAL_INTERVAL == 0)
    {
        MeasureAccuracy(mBatches);
        MeasureEmbedding(mBatches);
    }

    return mStopRequested.load();
}

void Model::TakeSnapshot(size_t batch, const double* gradient, size_t gradientSize)
{
    auto snapshot = std::make_shared<NetworkSnapshot>();
    snapshot->batch = batch;
    std::shared_ptr<const NetworkSnapshot> previous;
    if (gradient == nullptr)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        previous = mSnapshot;
    }

    // The network's parameters (and so the gradient) are the layers' weights
    // concatenated in layer order. Convolution kernels are (width x height)
    // slices; mlpack's "width" axis is our column axis, so every kernel is
    // already a row-major image.
    const arma::mat& parameters = mNetwork->Parameters();
    const Architecture& arch = mNetwork->arch;
    for (size_t i = 0; i < arch.layers.size(); ++i)
    {
        const LayerInfo& info = arch.layers[i];
        if (info.weightCount == 0 || info.weightOffset + info.weightCount > parameters.n_elem)
            continue;

        NetworkSnapshot::Layer layer;
        layer.layer = int(i);
        layer.name = info.name;
        const double* first = parameters.memptr() + info.weightOffset;
        layer.weights.assign(first, first + info.weightCount);
        if (gradient != nullptr && info.weightOffset + info.weightCount <= gradientSize)
            layer.gradients.assign(gradient + info.weightOffset, gradient + info.weightOffset + info.weightCount);
        else if (previous)
            if (const NetworkSnapshot::Layer* old = previous->Find(int(i)))
                layer.gradients = old->gradients;
        snapshot->layers.push_back(std::move(layer));
    }

    std::lock_guard<std::mutex> lock(mMutex);
    mSnapshot = std::move(snapshot);
}

void Model::MeasureAccuracy(size_t batch)
{
    NetworkBase& net = *mNetwork;
    net.SyncEvaluator();

    AccuracyPoint point;
    point.batch = float(batch);
    point.train = float(CountCorrect(net, net.trainEvalData, net.trainEvalLabels)) / float(net.trainEvalData.n_cols);
    point.validation = float(CountCorrect(net, net.validationData, net.validationLabels)) / float(net.validationData.n_cols);

    std::lock_guard<std::mutex> lock(mMutex);
    mAccuracy.push_back(point);
}

void Model::MeasureEmbedding(size_t batch)
{
    // Must follow MeasureAccuracy(): the evaluator already holds the current parameters.
    NetworkBase& net = *mNetwork;
    if (net.embeddingData.n_cols == 0)
        return;

    arma::mat features;
    const size_t lastStep = size_t(net.arch.steps) - 1;
    const arma::mat logits = net.Forward(net.embeddingData, size_t(net.arch.logitsLayer), true,
        [&](size_t step, size_t layer, const arma::mat& activation) {
            if (step == lastStep && layer == size_t(net.arch.featureLayer))
                features = activation;
        });
    EmbeddingFrame frame;
    frame.batch = batch;
    if (!ProjectPCA(features, &net.featureAxes, frame.features) ||
        !ProjectPCA(logits, &net.logitAxes, frame.logits))
        return;

    std::lock_guard<std::mutex> lock(mMutex);
    mEmbeddings.push_back(std::move(frame));
}

std::shared_ptr<const Model::DatasetInfo> Model::GetDatasetInfo() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mDatasetInfo;
}

void Model::CopyNewEmbeddings(std::vector<EmbeddingFrame>& frames) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    AppendNew(frames, mEmbeddings);
}

void Model::SetState(State state, std::string message)
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mMessage = std::move(message);
    }
    std::cout << mMessage << std::endl;
    mState = state;
}

void Model::Run()
{
    try
    {
        SetState(State::Loading, "Loading MNIST from " + mDataPath + " ...");

        arma::mat trainLabels, trainData, testLabels, testData;
        std::string error;
        if (!MNISTReader::Load(mDataPath + "/training/train-labels.idx1-ubyte",
                               mDataPath + "/training/train-images.idx3-ubyte",
                               trainLabels, trainData, error) ||
            !MNISTReader::Load(mDataPath + "/testing/t10k-labels.idx1-ubyte",
                               mDataPath + "/testing/t10k-images.idx3-ubyte",
                               testLabels, testData, error))
        {
            SetState(State::Failed, "Failed to load MNIST: " + error);
            return;
        }
        if (trainData.n_rows != size_t(N * N) || testData.n_rows != size_t(N * N) ||
            trainData.n_cols <= VALIDATION_SIZE + TRAIN_EVAL_SIZE)
        {
            SetState(State::Failed, "Unexpected MNIST data size.");
            return;
        }

        // Hold out the last VALIDATION_SIZE training samples for validation and
        // keep a fixed training subset for measuring training accuracy.
        NetworkBase& net = *mNetwork;
        const size_t trainCount = trainData.n_cols - VALIDATION_SIZE;
        net.validationData = trainData.cols(trainCount, trainData.n_cols - 1);
        net.validationLabels = arma::conv_to<arma::urowvec>::from(trainLabels.cols(trainCount, trainData.n_cols - 1));
        trainData.shed_cols(trainCount, trainData.n_cols - 1);
        trainLabels.shed_cols(trainCount, trainLabels.n_cols - 1);
        net.trainEvalData = trainData.cols(0, TRAIN_EVAL_SIZE - 1);
        net.trainEvalLabels = arma::conv_to<arma::urowvec>::from(trainLabels.cols(0, TRAIN_EVAL_SIZE - 1));

        // Dataset overview: class counts per split and the average image of each digit.
        auto info = std::make_shared<DatasetInfo>();
        {
            arma::mat sums(N * N, NUM_CLASSES, arma::fill::zeros);
            for (arma::uword i = 0; i < trainData.n_cols; ++i)
            {
                const int label = int(trainLabels(0, i));
                info->classCounts[DatasetInfo::TRAIN][label]++;
                sums.col(label) += trainData.col(i);
            }
            for (arma::uword i = 0; i < net.validationLabels.n_elem; ++i)
                info->classCounts[DatasetInfo::VALIDATION][net.validationLabels(i)]++;
            for (arma::uword i = 0; i < testLabels.n_cols; ++i)
                info->classCounts[DatasetInfo::TEST][int(testLabels(0, i))]++;

            info->meanImages.resize(size_t(NUM_CLASSES) * N * N);
            for (int d = 0; d < NUM_CLASSES; ++d)
            {
                const double count = std::max(1, info->classCounts[DatasetInfo::TRAIN][d]);
                for (int p = 0; p < N * N; ++p)
                    info->meanImages[size_t(d) * N * N + p] = float(sums(p, d) / count);
            }

            // Embedding sample: the first EMBEDDING_SIZE validation images, sorted by digit.
            const size_t sampleCount = std::min(EMBEDDING_SIZE, size_t(net.validationData.n_cols));
            const arma::urowvec sampleLabels = net.validationLabels.head(sampleCount);
            const arma::uvec order = arma::stable_sort_index(sampleLabels);
            net.embeddingData = net.validationData.cols(order);
            info->embeddingLabels.resize(sampleCount);
            for (size_t i = 0; i < sampleCount; ++i)
            {
                const int label = int(sampleLabels(order(i)));
                info->embeddingLabels[i] = label;
                info->embeddingClassOffsets[label + 1] = int(i + 1);
            }
            for (int d = 1; d <= NUM_CLASSES; ++d)   // Digits without samples get empty ranges.
                info->embeddingClassOffsets[d] = std::max(info->embeddingClassOffsets[d], info->embeddingClassOffsets[d - 1]);

            ProjectPCA(net.embeddingData, nullptr, info->pixelEmbedding);
        }
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mDatasetInfo = std::move(info);
        }

        net.Build();
        std::cout << "Network: " << (net.arch.recurrent ? "28 rows of 28 pixels -> " : "") << net.arch.description
                  << " (" << net.Parameters().n_elem << " parameters)" << std::endl;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mArchitecture = std::make_shared<const Architecture>(net.arch);
        }

        if (mShutdownRequested)
        {
            SetState(State::Cancelled, "Cancelled.");
            return;
        }

        const Schedule schedule = net.TrainingSchedule();
        mTotalSamples = schedule.maxIterations;
        SetState(State::Training, "Training on " + std::to_string(trainCount) + " samples (" +
                 std::to_string(VALIDATION_SIZE) + " held out for validation) ...");

        // The step size is set by TrainingMonitor (cosine schedule, scaled by the batch size).
        ens::Adam optimizer(
            schedule.stepSize * BATCH_SIZE, // Step size of the optimizer.
            BATCH_SIZE,     // Batch size.
            0.9,            // Exponential decay rate for the first moment estimates.
            0.999,          // Exponential decay rate for the weighted infinity norm estimates.
            1e-8,           // Value used to initialise the mean squared gradient parameter.
            schedule.maxIterations, // Max number of iterations (samples visited).
            1e-6,           // Tolerance.
            true            // Shuffle.
        );

        TrainingMonitor monitor(*this, schedule);
        const double objective = net.Train(std::move(trainData), std::move(trainLabels), optimizer, monitor);

        if (mShutdownRequested)
        {
            SetState(State::Cancelled, "Cancelled.");
            return;
        }
        if (!std::isfinite(objective))
        {
            SetState(State::Failed, "Training diverged (objective is not finite).");
            return;
        }
        if (mBatches % EVAL_INTERVAL != 0)
        {
            MeasureAccuracy(mBatches);
            MeasureEmbedding(mBatches);
        }
        TakeSnapshot(mBatches, nullptr, 0);     // The final parameters, used by Predict().

        SetState(State::Testing, mStopRequested ? "Training stopped early. Evaluating on the test set ..."
                                                : "Evaluating on the test set ...");

        auto evaluation = std::make_shared<Evaluation>();
        size_t correct = 0;
        for (size_t first = 0; first < testData.n_cols; first += TEST_CHUNK)
        {
            if (mShutdownRequested)
            {
                SetState(State::Cancelled, "Cancelled.");
                return;
            }
            const size_t last = std::min(first + TEST_CHUNK, size_t(testData.n_cols)) - 1;
            const arma::mat output = net.Classify(testData.cols(first, last), false);    // Log-probabilities, NUM_CLASSES x chunk.

            for (size_t j = 0; j < output.n_cols; ++j)
            {
                const size_t sample = first + j;
                const int label = int(testLabels(0, sample));
                const int predicted = int(output.col(j).index_max());
                const float confidence = float(std::exp(output(predicted, j)));

                evaluation->confusion[label][predicted]++;
                if (predicted == label)
                {
                    ++correct;
                    evaluation->confidenceCorrect.push_back(confidence);
                }
                else
                {
                    evaluation->confidenceWrong.push_back(confidence);
                    if (evaluation->misclassified.size() < MAX_MISCLASSIFIED)
                        evaluation->misclassified.push_back({ ColumnToImage(testData.colptr(sample)), label, predicted, confidence });
                }
            }
        }

        for (int i = 0; i < NUM_CLASSES; ++i)
        {
            int total = 0;
            for (int j = 0; j < NUM_CLASSES; ++j)
                total += evaluation->confusion[i][j];
            evaluation->classAccuracy[i] = total > 0 ? float(evaluation->confusion[i][i]) / float(total) : 0.f;
        }
        evaluation->totalWrong = evaluation->confidenceWrong.size();

        const double accuracy = double(correct) / double(testData.n_cols);
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mTestAccuracy = accuracy;
            mEvaluation = std::move(evaluation);
        }
        char text[128];
        std::snprintf(text, sizeof(text), "Ready. Test accuracy: %.2f%% (%zu / %zu).",
                      accuracy * 100.0, correct, size_t(testData.n_cols));
        SetState(State::Ready, text);
    }
    catch (const std::exception& e)
    {
        SetState(State::Failed, std::string("Error: ") + e.what());
    }
}

Model::Prediction Model::Predict(const Image& drawing)
{
    Prediction prediction;
    if (!CanPredict() || !NormalizeLikeMNIST(drawing, prediction.input))
        return prediction;

    // Same layout as MNISTReader: row-major pixels in one column.
    arma::mat input(N * N, 1);
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            input(r * N + c, 0) = prediction.input[r][c];

    // Capture every layer's output (and, for a recurrent network, every step's).
    // Each map is stored (width x height) column-major by mlpack, which is
    // row-major in our orientation, so the blocks can be displayed directly.
    // The last layer is LogSoftMax, so its output is the log-probabilities.
    const Architecture& arch = mNetwork->arch;
    const size_t layerCount = arch.layers.size();
    const size_t lastStep = size_t(arch.steps) - 1;
    prediction.activations.resize(layerCount);
    if (arch.recurrent)
    {
        prediction.stepActivations.resize(layerCount);
        prediction.stepProbabilities.resize(size_t(arch.steps));
    }
    const arma::mat output = mNetwork->Forward(input, layerCount - 1, false,
        [&](size_t step, size_t layer, const arma::mat& activation) {
            if (arch.recurrent)
            {
                std::vector<float>& steps = prediction.stepActivations[layer];
                for (double value : activation)
                    steps.push_back(float(value));
                if (layer + 1 == layerCount)
                    for (int i = 0; i < NUM_CLASSES; ++i)
                        prediction.stepProbabilities[step][i] = float(std::exp(activation(i, 0)));
            }
            if (step == lastStep)
                prediction.activations[layer] = arma::conv_to<std::vector<float>>::from(activation);
        });

    prediction.digit = int(output.col(0).index_max());
    for (int i = 0; i < NUM_CLASSES; ++i)
        prediction.probabilities[i] = float(std::exp(output(i, 0)));
    return prediction;
}
