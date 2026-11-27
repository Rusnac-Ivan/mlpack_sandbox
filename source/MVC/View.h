#ifndef _VIEW_H_
#define _VIEW_H_

#include <glad/glad.h>
#include <GLFW/glfw3.h>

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
    void DrawTrainingWindow(Model& model, const Model::Status& status);
    void DrawDigitWindow(Model& model, const Model::Status& status);
    void PaintStroke(double fromX, double fromY, double toX, double toY, bool erase);
    void Paint(double cx, double cy, bool erase);

    GLFWwindow* mWindow = nullptr;
    bool mImGuiInitialized = false;
    bool mShowDemoWindows = false;

    // Local copies of the training history (filled incrementally from the Model).
    std::vector<float> mLoss;
    std::vector<float> mGradientNorm;

    // Drawing canvas, in [0, 1], row 0 at the top.
    Model::Image mCanvas{};
    bool mCanvasDirty = false;
    bool mStrokeActive = false;
    double mLastStrokeX = 0.0, mLastStrokeY = 0.0;
    Model::Prediction mPrediction;
};

#endif
