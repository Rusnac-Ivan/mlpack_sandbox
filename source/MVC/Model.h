#ifndef _MODEL_H_
#define _MODEL_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class NetworkBase;      // Type-erased network (Model.cpp).

/*!
 * Owns the MNIST data and the network, and trains it on a background thread.
 *
 * Threading contract:
 *  - StartTraining() spawns the worker; everything else is called from the UI
 *    thread.
 *  - Training history, snapshots and evaluation results are shared through a
 *    mutex/atomics, so the UI can read them at any time.
 *  - The network itself is only touched by the worker until the state becomes
 *    Ready; after that only the UI thread uses it (Predict()).
 */
class Model
{
public:
    static constexpr int IMAGE_SIZE = 28;
    static constexpr int NUM_CLASSES = 10;

    using Image = std::array<std::array<float, IMAGE_SIZE>, IMAGE_SIZE>;

    //! Kind of network, chosen at startup. Each one has its own BuildArchitecture() in Model.cpp.
    enum class NetworkType
    {
        FeedForward,    //!< mlpack::FFN: the whole image at once (CNN or MLP).
        Recurrent,      //!< mlpack::RNN: the image is read one row per time step (LSTM).
    };

    //! Shape of a layer's input or output: `maps` planes of width x height values.
    //! One-dimensional data (dense layers) is `maps` values of 1 x 1.
    struct Shape
    {
        int width = 1, height = 1, maps = 1;
        int Size() const { return width * height * maps; }
        int MapSize() const { return width * height; }
        std::string ToString() const;   //!< "6@24x24" or "10".
    };

    /*!
     * Description of one layer of the network, read from the network built by
     * BuildArchitecture() (see Model.cpp), so the views follow any change to it.
     */
    struct LayerInfo
    {
        enum class Kind { Convolution, Pooling, Dense, Recurrent, Other };
        Kind kind = Kind::Other;
        std::string type;               //!< mlpack class name, e.g. "Convolution", "LeakyReLU".
        std::string name;               //!< Short display name, e.g. "conv1", "pool2", "dense1".
        Shape input, output;
        int kernelWidth = 0, kernelHeight = 0;     //!< Convolution only.
        //! Position of the layer's parameters in the network's parameter vector.
        //! Convolution: (kernelWidth x kernelHeight) kernels, kernel (out * input.maps + in), then biases.
        //! Dense: (output.Size() x input.Size()) column-major weights, then biases.
        //! Recurrent (LSTM): 4 (output.Size() x input.Size()) input weight matrices (block input,
        //! input/forget/output gates), the biases, then the recurrent and peephole weights.
        size_t weightOffset = 0, weightCount = 0;
        //! Layer whose output is shown for this layer: itself, or the last of the
        //! element-wise layers (activation functions) directly after it.
        int displayLayer = 0;
    };

    struct Architecture
    {
        std::vector<LayerInfo> layers;
        std::vector<int> stages;        //!< Convolution, pooling, recurrent and dense layers, in order.
        int logitsLayer = -1;           //!< The last dense layer (one output per digit).
        int featureLayer = -1;          //!< The layer that feeds logitsLayer (used for the embeddings).
        std::string description;        //!< "conv1 6@24x24 -> pool1 6@12x12 -> ...".
        //! Recurrent networks read the image one row per time step: `steps` rows of IMAGE_SIZE
        //! pixels. Feed-forward networks see the whole image in a single step.
        bool recurrent = false;
        int steps = 1;
    };

    enum class State { Idle, Loading, Training, Testing, Ready, Failed, Cancelled };

    struct Status
    {
        State state = State::Idle;
        std::string message;
        size_t samplesSeen = 0;
        size_t totalSamples = 0;
        double testAccuracy = -1.0;     //!< In [0, 1]; negative until measured.
    };

    //! Per-batch training history.
    struct History
    {
        std::vector<float> loss;
        std::vector<float> gradientNorm;
        std::vector<float> learningRate;
    };

    //! Accuracy on a training subset and the held-out validation set, measured periodically.
    struct AccuracyPoint
    {
        float batch = 0.f;
        float train = 0.f;
        float validation = 0.f;
    };

    //! Copy of the trainable parameters (and their last gradient), taken periodically
    //! during training and once more with the final parameters.
    struct NetworkSnapshot
    {
        struct Layer
        {
            int layer = 0;                  //!< Index into Architecture::layers.
            std::string name;
            std::vector<float> weights;     //!< Layout: see LayerInfo::weightOffset.
            std::vector<float> gradients;
        };

        size_t batch = 0;
        std::vector<Layer> layers;          //!< Layers that have parameters, in network order.

        //! Parameters of architecture layer `layer` (nullptr if it has none).
        const Layer* Find(int layer) const;
    };

    //! 2-D PCA projection of the embedding sample (see DatasetInfo).
    struct Projection
    {
        std::vector<float> x, y;            //!< PC1 / PC2 coordinates, in DatasetInfo::embeddingLabels order.
        std::array<float, 2> explained{};   //!< Fraction of the variance explained by PC1 and PC2.
    };

    //! Projections of the network's internal representations at one point of training.
    struct EmbeddingFrame
    {
        size_t batch = 0;
        Projection features;                //!< Output of Architecture::featureLayer.
        Projection logits;                  //!< Output of Architecture::logitsLayer (before LogSoftMax).
    };

    //! Dataset overview, available once the data is loaded.
    struct DatasetInfo
    {
        enum Split { TRAIN, VALIDATION, TEST, SPLIT_COUNT };
        std::array<std::array<int, NUM_CLASSES>, SPLIT_COUNT> classCounts{};    //!< [split][digit]
        std::vector<float> meanImages;      //!< NUM_CLASSES average images (row-major 28x28 each).

        //! Fixed validation sample used for the embeddings, sorted by digit:
        //! samples of digit d are [embeddingClassOffsets[d], embeddingClassOffsets[d + 1]).
        std::vector<int> embeddingLabels;
        std::array<int, NUM_CLASSES + 1> embeddingClassOffsets{};
        Projection pixelEmbedding;          //!< PCA of the raw pixels (baseline).
    };

    //! Test-set results, available once the state is Ready.
    struct Evaluation
    {
        struct Sample
        {
            Image image{};
            int label = 0;
            int predicted = 0;
            float confidence = 0.f;
        };

        std::array<std::array<int, NUM_CLASSES>, NUM_CLASSES> confusion{};   //!< [true label][predicted]
        std::array<float, NUM_CLASSES> classAccuracy{};
        std::vector<float> confidenceCorrect;   //!< Top probability of correctly classified samples.
        std::vector<float> confidenceWrong;     //!< Top probability of misclassified samples.
        std::vector<Sample> misclassified;      //!< The first MAX_MISCLASSIFIED errors.
        size_t totalWrong = 0;
    };

    struct Prediction
    {
        int digit = -1;                                 //!< -1 if the input was empty.
        std::array<float, NUM_CLASSES> probabilities{};
        Image input{};                                  //!< Centered/scaled image fed to the network.
        //! Output of every layer (index = Architecture::layers index). Maps are stored
        //! one after another, each row-major (LayerInfo::output gives the shape).
        //! Recurrent networks: the output after the last time step.
        std::vector<std::vector<float>> activations;

        //! Recurrent networks only (empty otherwise): the class probabilities after each
        //! time step (image row), and every layer's output at each step, stored step after
        //! step (stepActivations[layer][step * output.Size() + i]).
        std::vector<std::array<float, NUM_CLASSES>> stepProbabilities;
        std::vector<std::vector<float>> stepActivations;
    };

    explicit Model(std::string mnistDataPath, NetworkType type = NetworkType::FeedForward);
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    //! Load the data and train on a background thread. Does nothing if already started.
    void StartTraining();
    //! Stop training early; the test set is still evaluated and the model becomes usable.
    void StopTraining();
    //! Abort everything (including test evaluation) and wait for the worker to exit.
    void Shutdown();

    Status GetStatus() const;

    //! Append the per-batch values recorded since `history` was last updated.
    void CopyNewHistory(History& history) const;
    //! Append the accuracy points recorded since `points` was last updated.
    void CopyNewAccuracy(std::vector<AccuracyPoint>& points) const;
    //! Layer structure (nullptr until the network has been built).
    std::shared_ptr<const Architecture> GetArchitecture() const;
    //! Latest parameter snapshot (nullptr before training starts).
    std::shared_ptr<const NetworkSnapshot> GetSnapshot() const;
    //! Test-set evaluation (nullptr until the state is Ready).
    std::shared_ptr<const Evaluation> GetEvaluation() const;
    //! Dataset overview (nullptr until the data is loaded).
    std::shared_ptr<const DatasetInfo> GetDatasetInfo() const;
    //! Append the embedding frames (network features at different batches) recorded since the last call.
    void CopyNewEmbeddings(std::vector<EmbeddingFrame>& frames) const;

    bool CanPredict() const { return mState.load() == State::Ready; }

    //! Classify a hand-drawn digit (values in [0, 1], row 0 at the top). Requires CanPredict().
    Prediction Predict(const Image& drawing);

private:
    friend class TrainingMonitor;

    void Run();
    //! Called by the optimizer callback once per batch; returns true to stop training.
    bool OnBatch(double loss, double learningRate, size_t batchSize,
                 const double* gradient, size_t gradientSize);
    //! Publish the current parameters; with a null gradient the previous snapshot's gradients are kept.
    void TakeSnapshot(size_t batch, const double* gradient, size_t gradientSize);
    void MeasureAccuracy(size_t batch);
    void MeasureEmbedding(size_t batch);
    void SetState(State state, std::string message);

    std::unique_ptr<NetworkBase> mNetwork;

    const std::string mDataPath;
    std::thread mThread;

    std::atomic<State> mState{ State::Idle };
    std::atomic<bool> mStopRequested{ false };
    std::atomic<bool> mShutdownRequested{ false };
    std::atomic<size_t> mSamplesSeen{ 0 };
    std::atomic<size_t> mTotalSamples{ 0 };
    size_t mBatches = 0;    //!< Worker thread only.

    mutable std::mutex mMutex;      //!< Guards the members below.
    std::string mMessage;
    History mHistory;
    std::vector<AccuracyPoint> mAccuracy;
    std::shared_ptr<const Architecture> mArchitecture;     //!< Set once, before training.
    std::shared_ptr<const NetworkSnapshot> mSnapshot;
    std::shared_ptr<const Evaluation> mEvaluation;
    std::shared_ptr<const DatasetInfo> mDatasetInfo;
    std::vector<EmbeddingFrame> mEmbeddings;
    double mTestAccuracy = -1.0;
};

#endif // !_MODEL_H_
