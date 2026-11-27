#include "Model.h"

#include <mlpack/core.hpp>
#include <mlpack/methods/ann/ann.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>

#include "MNISTReader.h"

namespace
{
    // Training hyper-parameters.
    constexpr size_t MAX_ITERATIONS = 80'000;   // Number of samples visited (~1.3 epochs).
    constexpr double STEP_SIZE = 1.2e-3;
    constexpr size_t BATCH_SIZE = 100;
    constexpr size_t TEST_CHUNK = 1000;          // Test samples predicted per chunk.

    constexpr int N = Model::IMAGE_SIZE;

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

struct Model::Network
{
    // He initialization suits the LeakyReLU layers. The uniform [-1, 1]
    // RandomInitialization produced logits in the hundreds (initial loss ~126
    // instead of ln(10) ~ 2.3) and trained very slowly.
    mlpack::FFN<mlpack::NegativeLogLikelihood, mlpack::HeInitialization> ffn;
};

/*!
 * ensmallen callback forwarding per-batch loss / gradient norm to the Model and
 * stopping the optimizer when requested.
 */
class TrainingMonitor
{
public:
    explicit TrainingMonitor(Model& model) : mModel(model) {}

    template<typename OptimizerType, typename FunctionType, typename MatType>
    bool Evaluate(OptimizerType& optimizer, FunctionType&, const MatType&, const double objective)
    {
        mLastLoss = objective / double(optimizer.BatchSize());
        return false;
    }

    template<typename OptimizerType, typename FunctionType, typename MatType, typename GradType>
    bool Gradient(OptimizerType& optimizer, FunctionType&, const MatType&, const GradType& gradient)
    {
        return mModel.OnBatch(mLastLoss, arma::norm(gradient), optimizer.BatchSize());
    }

private:
    Model& mModel;
    double mLastLoss = 0.0;
};

Model::Model(std::string mnistDataPath)
    : mNetwork(std::make_unique<Network>()), mDataPath(std::move(mnistDataPath))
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

void Model::CopyNewHistory(std::vector<float>& loss, std::vector<float>& gradientNorm) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    if (loss.size() < mLoss.size())
        loss.insert(loss.end(), mLoss.begin() + loss.size(), mLoss.end());
    if (gradientNorm.size() < mGradientNorm.size())
        gradientNorm.insert(gradientNorm.end(), mGradientNorm.begin() + gradientNorm.size(), mGradientNorm.end());
}

bool Model::OnBatch(double loss, double gradientNorm, size_t batchSize)
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mLoss.push_back(float(loss));
        mGradientNorm.push_back(float(gradientNorm));
    }
    mSamplesSeen += batchSize;
    return mStopRequested.load();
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
        if (trainData.n_rows != size_t(N * N) || testData.n_rows != size_t(N * N))
        {
            SetState(State::Failed, "Unexpected MNIST image size (expected 28x28).");
            return;
        }

        // LeNet-5 like architecture:
        // 28x28x1 --- conv (6 filters 5x5, stride 1) ---> 24x24x6 --- LeakyReLU
        //         --- max pooling (2x2, stride 2) ------> 12x12x6
        //         --- conv (16 filters 5x5, stride 1) --> 8x8x16  --- LeakyReLU
        //         --- max pooling (2x2, stride 2) ------> 4x4x16
        //         --- dense ----------------------------> 10      --- LogSoftMax
        auto& ffn = mNetwork->ffn;
        ffn.Add<mlpack::Convolution>(6, 5, 5, 1, 1, 0, 0);
        ffn.Add<mlpack::LeakyReLU>();
        ffn.Add<mlpack::MaxPooling>(2, 2, 2, 2, true);
        ffn.Add<mlpack::Convolution>(16, 5, 5, 1, 1, 0, 0);
        ffn.Add<mlpack::LeakyReLU>();
        ffn.Add<mlpack::MaxPooling>(2, 2, 2, 2, true);
        ffn.Add<mlpack::Linear>(NUM_CLASSES);
        ffn.Add<mlpack::LogSoftMax>();
        ffn.InputDimensions() = { size_t(N), size_t(N) };

        if (mShutdownRequested)
        {
            SetState(State::Cancelled, "Cancelled.");
            return;
        }

        mTotalSamples = MAX_ITERATIONS;
        SetState(State::Training, "Training ...");

        // Since ensmallen 3.10 SGD-like optimizers divide the step size by the
        // batch size. Adam is invariant to gradient scale, so multiply it back
        // to keep the effective learning rate at STEP_SIZE.
        ens::Adam optimizer(
            STEP_SIZE * BATCH_SIZE, // Step size of the optimizer.
            BATCH_SIZE,     // Batch size.
            0.9,            // Exponential decay rate for the first moment estimates.
            0.999,          // Exponential decay rate for the weighted infinity norm estimates.
            1e-8,           // Value used to initialise the mean squared gradient parameter.
            MAX_ITERATIONS, // Max number of iterations (samples visited).
            1e-6,           // Tolerance.
            true            // Shuffle.
        );

        TrainingMonitor monitor(*this);
        const double objective = ffn.Train(std::move(trainData), std::move(trainLabels), optimizer, monitor);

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

        SetState(State::Testing, mStopRequested ? "Training stopped early. Evaluating on the test set ..."
                                                : "Evaluating on the test set ...");

        size_t correct = 0;
        for (size_t first = 0; first < testData.n_cols; first += TEST_CHUNK)
        {
            if (mShutdownRequested)
            {
                SetState(State::Cancelled, "Cancelled.");
                return;
            }
            const size_t last = std::min(first + TEST_CHUNK, size_t(testData.n_cols)) - 1;
            arma::mat output;
            ffn.Predict(testData.cols(first, last), output);
            const arma::urowvec predicted = arma::index_max(output, 0);
            const arma::urowvec expected = arma::conv_to<arma::urowvec>::from(testLabels.cols(first, last));
            correct += arma::accu(predicted == expected);
        }

        const double accuracy = double(correct) / double(testData.n_cols);
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mTestAccuracy = accuracy;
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

    arma::mat output;
    mNetwork->ffn.Predict(input, output);

    prediction.digit = int(output.col(0).index_max());
    for (int i = 0; i < NUM_CLASSES; ++i)
        prediction.probabilities[i] = float(std::exp(output(i, 0)));
    return prediction;
}
