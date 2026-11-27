#include "View.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <implot.h>

namespace
{
    constexpr int N = Model::IMAGE_SIZE;

    // Brush profile in canvas cells: fully painted inside BRUSH_INNER, fading to 0 at BRUSH_OUTER.
    constexpr double BRUSH_INNER = 1.0;
    constexpr double BRUSH_OUTER = 2.0;

    bool gGlfwInitialized = false;

    void GlfwErrorCallback(int error, const char* description)
    {
        std::fprintf(stderr, "GLFW error %d: %s\n", error, description);
    }

    const char* StateName(Model::State state)
    {
        switch (state)
        {
        case Model::State::Idle:      return "Idle";
        case Model::State::Loading:   return "Loading data";
        case Model::State::Training:  return "Training";
        case Model::State::Testing:   return "Testing";
        case Model::State::Ready:     return "Ready";
        case Model::State::Failed:    return "Failed";
        case Model::State::Cancelled: return "Cancelled";
        }
        return "?";
    }
}

View::~View()
{
    Destroy();
}

bool View::Create(unsigned int width, unsigned int height, const char* title)
{
    glfwSetErrorCallback(GlfwErrorCallback);
    if (!glfwInit())
    {
        std::fprintf(stderr, "Failed to initialize GLFW!\n");
        return false;
    }
    gGlfwInitialized = true;

    const char* glslVersion = "#version 330";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    mWindow = glfwCreateWindow(int(width), int(height), title, nullptr, nullptr);
    if (mWindow == nullptr)
    {
        std::fprintf(stderr, "Failed to create GLFW window!\n");
        Destroy();
        return false;
    }

    glfwMakeContextCurrent(mWindow);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
    {
        std::fprintf(stderr, "Failed to initialize OpenGL loader!\n");
        Destroy();
        return false;
    }
    glEnable(GL_MULTISAMPLE);

    // Dear ImGui + ImPlot. The GLFW backend installs its own input callbacks.
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    mImGuiInitialized = true;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.FrameRounding = 0.f;
    style.FramePadding = ImVec2(4.f, 3.f);
    style.FrameBorderSize = 1.f;
    style.WindowBorderSize = 1.f;
    style.GrabRounding = 20.f;
    style.GrabMinSize = 18.f;
    style.WindowRounding = 0.f;
    style.WindowPadding = ImVec2(6.f, 6.f);
    style.ItemInnerSpacing = ImVec2(4.f, 4.f);

    if (!ImGui_ImplGlfw_InitForOpenGL(mWindow, true) || !ImGui_ImplOpenGL3_Init(glslVersion))
    {
        std::fprintf(stderr, "Failed to initialize the Dear ImGui backends!\n");
        Destroy();
        return false;
    }

    glClearColor(0.45f, 0.55f, 0.60f, 1.00f);
    return true;
}

void View::Destroy()
{
    if (mImGuiInitialized)
    {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
        mImGuiInitialized = false;
    }
    if (mWindow != nullptr)
    {
        glfwDestroyWindow(mWindow);
        mWindow = nullptr;
    }
    if (gGlfwInitialized)
    {
        glfwTerminate();
        gGlfwInitialized = false;
    }
}

void View::OnUpdate(Model& model)
{
    glfwPollEvents();
    if (glfwGetWindowAttrib(mWindow, GLFW_ICONIFIED) != 0)
    {
        ImGui_ImplGlfw_Sleep(10);
        return;
    }

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    model.CopyNewHistory(mLoss, mGradientNorm);
    const Model::Status status = model.GetStatus();

    DrawTrainingWindow(model, status);
    DrawDigitWindow(model, status);

    if (mShowDemoWindows)
    {
        ImGui::ShowDemoWindow(&mShowDemoWindows);
        ImPlot::ShowDemoWindow(&mShowDemoWindows);
    }

    ImGui::Render();
    int fbWidth = 0, fbHeight = 0;
    glfwGetFramebufferSize(mWindow, &fbWidth, &fbHeight);
    glViewport(0, 0, fbWidth, fbHeight);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    glfwSwapBuffers(mWindow);
}

void View::DrawTrainingWindow(Model& model, const Model::Status& status)
{
    ImGui::SetNextWindowPos(ImVec2(10.f, 10.f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(620.f, 700.f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Training"))
    {
        ImGui::Text("State: %s", StateName(status.state));
        ImGui::TextWrapped("%s", status.message.c_str());

        const float fraction = status.totalSamples > 0
            ? std::min(1.f, float(status.samplesSeen) / float(status.totalSamples)) : 0.f;
        char overlay[64];
        std::snprintf(overlay, sizeof(overlay), "%zu / %zu samples", status.samplesSeen, status.totalSamples);
        ImGui::ProgressBar(fraction, ImVec2(-160.f, 0.f), overlay);
        ImGui::SameLine();
        ImGui::BeginDisabled(status.state != Model::State::Training);
        if (ImGui::Button("Stop training", ImVec2(-1.f, 0.f)))
            model.StopTraining();
        ImGui::EndDisabled();

        if (status.testAccuracy >= 0.0)
            ImGui::Text("Test accuracy: %.2f%%", status.testAccuracy * 100.0);
        ImGui::Checkbox("Show ImGui / ImPlot demo windows", &mShowDemoWindows);

        const float plotHeight = std::max(120.f, (ImGui::GetContentRegionAvail().y - ImGui::GetStyle().ItemSpacing.y) / 2.f);
        const ImPlotAxisFlags axisFlags = ImPlotAxisFlags_AutoFit;

        if (ImPlot::BeginPlot("Loss", ImVec2(-1.f, plotHeight)))
        {
            ImPlot::SetupAxes("batch", "NLL loss", axisFlags, axisFlags);
            ImPlot::PlotLine("loss", mLoss.data(), int(mLoss.size()));
            ImPlot::EndPlot();
        }
        if (ImPlot::BeginPlot("Gradient norm", ImVec2(-1.f, plotHeight)))
        {
            ImPlot::SetupAxes("batch", "||gradient||", axisFlags, axisFlags);
            ImPlot::PlotLine("gradient norm", mGradientNorm.data(), int(mGradientNorm.size()));
            ImPlot::EndPlot();
        }
    }
    ImGui::End();
}

void View::Paint(double cx, double cy, bool erase)
{
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
        {
            const double d = std::hypot(c + 0.5 - cx, r + 0.5 - cy);
            const float v = float(std::clamp((BRUSH_OUTER - d) / (BRUSH_OUTER - BRUSH_INNER), 0.0, 1.0));
            float& cell = mCanvas[r][c];
            cell = erase ? std::min(cell, 1.f - v) : std::max(cell, v);
        }
    mCanvasDirty = true;
}

void View::PaintStroke(double fromX, double fromY, double toX, double toY, bool erase)
{
    // Interpolate so fast mouse movement still produces a continuous line.
    const double distance = std::hypot(toX - fromX, toY - fromY);
    const int steps = std::max(1, int(std::ceil(distance / 0.25)));
    for (int i = 1; i <= steps; ++i)
    {
        const double t = double(i) / steps;
        Paint(fromX + (toX - fromX) * t, fromY + (toY - fromY) * t, erase);
    }
}

void View::DrawDigitWindow(Model& model, const Model::Status& status)
{
    ImGui::SetNextWindowPos(ImVec2(640.f, 10.f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(630.f, 700.f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Digit"))
    {
        ImGui::TextUnformatted("Draw a digit: left mouse paints, right mouse erases.");

        const float bottomHeight = 200.f;
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float side = std::max(100.f, std::min(avail.x, avail.y - bottomHeight));
        const ImPlotAxisFlags canvasAxes = ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoDecorations;

        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0.f, 0.f));
        if (ImPlot::BeginPlot("##canvas", ImVec2(side, side), ImPlotFlags_CanvasOnly))
        {
            ImPlot::SetupAxes(nullptr, nullptr, canvasAxes, canvasAxes);
            ImPlot::SetupAxesLimits(0.0, 1.0, 0.0, 1.0, ImPlotCond_Always);

            ImPlot::PushColormap(ImPlotColormap_Viridis);
            ImPlot::PlotHeatmap("##digit", &mCanvas[0][0], N, N, 0.0, 1.0, nullptr);
            ImPlot::PopColormap();

            const bool hovered = ImPlot::IsPlotHovered();
            const bool paint = hovered && ImGui::IsMouseDown(ImGuiMouseButton_Left);
            const bool erase = hovered && !paint && ImGui::IsMouseDown(ImGuiMouseButton_Right);
            if (paint || erase)
            {
                // Plot coordinates are [0,1] with y up; canvas cells have row 0 at the top.
                const ImPlotPoint mouse = ImPlot::GetPlotMousePos();
                const double x = mouse.x * N, y = (1.0 - mouse.y) * N;
                if (mStrokeActive)
                    PaintStroke(mLastStrokeX, mLastStrokeY, x, y, erase);
                else
                    Paint(x, y, erase);
                mLastStrokeX = x;
                mLastStrokeY = y;
                mStrokeActive = true;
            }
            else
            {
                mStrokeActive = false;
            }

            if (hovered)
            {
                const float radius = float(BRUSH_OUTER / N * ImPlot::GetPlotSize().x);
                ImPlot::PushPlotClipRect();
                ImPlot::GetPlotDrawList()->AddCircle(ImGui::GetMousePos(), radius, IM_COL32(255, 255, 0, 200), 0, 1.5f);
                ImPlot::PopPlotClipRect();
            }
            ImPlot::EndPlot();
        }
        ImPlot::PopStyleVar();

        if (ImGui::Button("Clear", ImVec2(80.f, 0.f)))
        {
            mCanvas = {};
            mPrediction = {};
            mCanvasDirty = false;
            mStrokeActive = false;
        }
        ImGui::SameLine();

        // Predict live whenever the drawing changes (and once the model becomes ready).
        if (mCanvasDirty && model.CanPredict())
        {
            mPrediction = model.Predict(mCanvas);
            mCanvasDirty = false;
        }

        if (!model.CanPredict())
            ImGui::Text("Model not ready yet (%s).", StateName(status.state));
        else if (mPrediction.digit < 0)
            ImGui::TextUnformatted("Prediction: -");
        else
            ImGui::Text("Prediction: %d  (%.1f%%)", mPrediction.digit,
                        mPrediction.probabilities[mPrediction.digit] * 100.f);

        const float rowHeight = std::max(80.f, ImGui::GetContentRegionAvail().y);
        if (ImPlot::BeginPlot("Probabilities", ImVec2(ImGui::GetContentRegionAvail().x - rowHeight - 8.f, rowHeight),
                              ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect))
        {
            static const double ticks[Model::NUM_CLASSES] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
            static const char* labels[Model::NUM_CLASSES] = { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9" };
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
            ImPlot::SetupAxesLimits(-0.5, 9.5, 0.0, 1.0, ImPlotCond_Always);
            ImPlot::SetupAxisTicks(ImAxis_X1, ticks, Model::NUM_CLASSES, labels);
            ImPlot::PlotBars("p", mPrediction.probabilities.data(), Model::NUM_CLASSES, 0.7);
            ImPlot::EndPlot();
        }
        ImGui::SameLine();
        // What the network actually sees after centering/scaling.
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0.f, 0.f));
        if (ImPlot::BeginPlot("##input", ImVec2(rowHeight, rowHeight), ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs))
        {
            ImPlot::SetupAxes(nullptr, nullptr, canvasAxes, canvasAxes);
            ImPlot::SetupAxesLimits(0.0, 1.0, 0.0, 1.0, ImPlotCond_Always);
            ImPlot::PushColormap(ImPlotColormap_Viridis);
            ImPlot::PlotHeatmap("##network_input", &mPrediction.input[0][0], N, N, 0.0, 1.0, nullptr);
            ImPlot::PopColormap();
            ImPlot::EndPlot();
        }
        ImPlot::PopStyleVar();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Network input (centered and scaled like MNIST)");
    }
    ImGui::End();
}
