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
 *  - Training history and status are shared through a mutex/atomics, so the
 *    UI can read them at any time.
 *  - The network itself is only touched by the worker until the state becomes
 *    Ready; after that only the UI thread uses it (Predict()).
 */
class Model
{
public:
    static constexpr int IMAGE_SIZE = 28;
    static constexpr int NUM_CLASSES = 10;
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

    struct Prediction
    {
        int digit = -1;                                 //!< -1 if the input was empty.
        std::array<float, NUM_CLASSES> probabilities{};
        Image input{};                                  //!< Centered/scaled image fed to the network.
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

    //! Append the loss / gradient-norm values recorded since the vectors were last updated.
    void CopyNewHistory(std::vector<float>& loss, std::vector<float>& gradientNorm) const;

    bool CanPredict() const { return mState.load() == State::Ready; }

    //! Classify a hand-drawn digit (values in [0, 1], row 0 at the top). Requires CanPredict().
    Prediction Predict(const Image& drawing);

private:
    friend class TrainingMonitor;

    void Run();
    //! Called by the optimizer callback once per batch; returns true to stop training.
    bool OnBatch(double loss, double gradientNorm, size_t batchSize);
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

    mutable std::mutex mMutex;      //!< Guards the members below.
    std::string mMessage;
    std::vector<float> mLoss;
    std::vector<float> mGradientNorm;
    double mTestAccuracy = -1.0;
};

#endif // !_MODEL_H_
