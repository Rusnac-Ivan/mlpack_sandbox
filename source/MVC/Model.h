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

/*!
 * Owns the MNIST data and the CNN, and trains it on a background thread.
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

    // Architecture constants (see Model.cpp for the layer list).
    static constexpr int FILTER_SIZE = 5;
    static constexpr int CONV1_MAPS = 6;
    static constexpr int CONV1_SIZE = 24;   //!< Spatial size of the first conv layer output.
    static constexpr int CONV2_MAPS = 16;
    static constexpr int CONV2_SIZE = 8;    //!< Spatial size of the second conv layer output.

    using Image = std::array<std::array<float, IMAGE_SIZE>, IMAGE_SIZE>;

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

    //! Copy of the trainable parameters (and their last gradient), taken periodically during training.
    struct NetworkSnapshot
    {
        struct Layer
        {
            std::string name;
            std::vector<float> weights;
            std::vector<float> gradients;
        };

        size_t batch = 0;
        //! First conv layer kernels: CONV1_MAPS blocks of FILTER_SIZE x FILTER_SIZE, row-major.
        std::vector<float> filters;
        std::vector<Layer> layers;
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
        Projection features;                //!< Second pooling layer output (256 values).
        Projection logits;                  //!< Dense layer output before LogSoftMax (10 values).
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
        //! Activations after each conv + LeakyReLU, one row-major map after another.
        std::vector<float> conv1Maps;                   //!< CONV1_MAPS x CONV1_SIZE x CONV1_SIZE
        std::vector<float> conv2Maps;                   //!< CONV2_MAPS x CONV2_SIZE x CONV2_SIZE
    };

    explicit Model(std::string mnistDataPath);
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
    void TakeSnapshot(size_t batch, const double* gradient, size_t gradientSize);
    void MeasureAccuracy(size_t batch);
    void MeasureEmbedding(size_t batch);
    void SetState(State state, std::string message);

    struct Network;
    std::unique_ptr<Network> mNetwork;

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
    std::shared_ptr<const NetworkSnapshot> mSnapshot;
    std::shared_ptr<const Evaluation> mEvaluation;
    std::shared_ptr<const DatasetInfo> mDatasetInfo;
    std::vector<EmbeddingFrame> mEmbeddings;
    double mTestAccuracy = -1.0;
};

#endif // !_MODEL_H_
