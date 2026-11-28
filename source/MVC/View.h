#ifndef _VIEW_H_
#define _VIEW_H_

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <memory>
#include <vector>

#include "MVC/Model.h"

class View
{
public:
    View() = default;
    ~View();

    View(const View&) = delete;
    View& operator=(const View&) = delete;

    //! Create the window, OpenGL context, Dear ImGui and ImPlot. Returns false on failure.
    bool Create(unsigned int width, unsigned int height, const char* title);
    //! Tear everything down (safe to call more than once).
    void Destroy();

    bool WindowIsOpen() const { return mWindow != nullptr && !glfwWindowShouldClose(mWindow); }

    //! Process events and render one frame.
    void OnUpdate(Model& model);

private:
    void PullModelData(const Model& model);

    // Windows.
    void DrawTrainingWindow(Model& model, const Model::Status& status);
    void DrawDigitWindow(Model& model, const Model::Status& status);
    void DrawNetworkWindow(const Model::Status& status);
    void DrawEvaluationWindow(const Model::Status& status);
    void DrawDataWindow(const Model::Status& status);

    // Tabs / sections.
    void DrawTrainingPlots();
    void DrawGraph();
    void DrawSequence();
    void DrawFilters();
    void DrawFeatureMaps();
    void DrawParameterHistograms();
    void DrawConfusionMatrix(const Model::Evaluation& evaluation);
    void DrawClassAccuracy(const Model::Evaluation& evaluation);
    void DrawMisclassified(const Model::Evaluation& evaluation);
    void DrawConfidence(const Model::Evaluation& evaluation);
    void DrawDatasetOverview(const Model::DatasetInfo& info);
    void DrawEmbeddings(const Model::DatasetInfo& info);

    //! Position/size a window as fractions of the display (first use, or after "Reset layout").
    void PlaceWindow(float x0, float y0, float x1, float y1) const;

    // Canvas painting.
    void PaintStroke(double fromX, double fromY, double toX, double toY, bool erase);
    void Paint(double cx, double cy, bool erase);

    GLFWwindow* mWindow = nullptr;
    bool mImGuiInitialized = false;
    bool mShowDemoWindows = false;

    // Local copies of the data produced by the training thread.
    Model::History mHistory;
    std::vector<float> mSmoothedLoss;
    std::vector<Model::AccuracyPoint> mAccuracy;
    std::shared_ptr<const Model::Architecture> mArchitecture;
    std::shared_ptr<const Model::NetworkSnapshot> mSnapshot;
    std::shared_ptr<const Model::Evaluation> mEvaluation;
    std::shared_ptr<const Model::DatasetInfo> mDatasetInfo;
    std::vector<Model::EmbeddingFrame> mEmbeddings;

    // Display options.
    int mSmoothingWindow = 25;
    int mGraphEdgesPerDigit = 4;        //!< Strongest incoming connections drawn per dense-layer node.
    float mGraphZoom = 1.f;             //!< Graph view: scale (>= 1) and offset in pixels.
    float mGraphPanX = 0.f, mGraphPanY = 0.f;
    int mSequenceRow = -1;              //!< Sequence tab: hovered time step (image row), -1 if none.
    bool mHideConfusionDiagonal = false;
    bool mNormalizeClassCounts = false;
    int mEmbeddingSource = 2;           //!< 0: raw pixels, 1: pool2 features, 2: logits.
    bool mFollowTraining = true;        //!< Always show the newest embedding frame.
    int mEmbeddingFrame = 0;
    int mResetLayoutFrames = 0;         //!< > 0: force the default window layout.

    // Drawing canvas, in [0, 1], row 0 at the top.
    Model::Image mCanvas{};
    bool mCanvasDirty = false;
    bool mStrokeActive = false;
    double mLastStrokeX = 0.0, mLastStrokeY = 0.0;
    Model::Prediction mPrediction;
};

#endif
