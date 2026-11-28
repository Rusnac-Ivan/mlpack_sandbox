#include "View.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <implot.h>

namespace
{
    constexpr int N = Model::IMAGE_SIZE;
    constexpr int K = Model::NUM_CLASSES;

    // Brush profile in canvas cells: fully painted inside BRUSH_INNER, fading to 0 at BRUSH_OUTER.
    constexpr double BRUSH_INNER = 1.0;
    constexpr double BRUSH_OUTER = 2.0;

    constexpr ImPlotAxisFlags CANVAS_AXES = ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoDecorations;
    constexpr ImPlotFlags THUMBNAIL_FLAGS = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect |
                                            ImPlotFlags_NoMouseText | ImPlotFlags_NoInputs;

    const double DIGIT_TICKS[K] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const char* const DIGIT_LABELS[K] = { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9" };

    bool gGlfwInitialized = false;

    //! Auto-fits a plot's axes until the user zooms (mouse wheel, right-drag box) or pans (left-drag) it.
    //! A double-click fits the plot again and turns auto-fit back on. Plots tracked by the same PlotZoom
    //! (e.g. linked subplots) switch together. Construct it before BeginPlot, call Track() before EndPlot.
    class PlotZoom
    {
    public:
        explicit PlotZoom(const char* key) : mId(ImGui::GetID(key))
        {
            State& state = States()[mId];
            // Uses last frame's hover so auto-fit is already off when ImPlot applies the input.
            if (state.hovered && !ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
                (ImGui::GetIO().MouseWheel != 0.f || ImGui::IsMouseDragging(ImGuiMouseButton_Left) ||
                 ImGui::IsMouseDragging(ImGuiMouseButton_Right)))
                state.zoomed = true;
            state.hovered = false;
            mFlags = state.zoomed ? ImPlotAxisFlags_None : ImPlotAxisFlags_AutoFit;
        }

        ImPlotAxisFlags Flags() const { return mFlags; }

        void Track() const
        {
            if (ImPlot::IsPlotHovered() || ImPlot::IsAxisHovered(ImAxis_X1) || ImPlot::IsAxisHovered(ImAxis_Y1))
            {
                State& state = States()[mId];
                state.hovered = true;
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
                    state.zoomed = false;   // ImPlot fits this frame; auto-fit takes over from the next one.
            }
        }

    private:
        struct State
        {
            bool zoomed = false;
            bool hovered = false;
        };
        static std::unordered_map<ImGuiID, State>& States()
        {
            static std::unordered_map<ImGuiID, State> states;
            return states;
        }

        ImGuiID mId;
        ImPlotAxisFlags mFlags = ImPlotAxisFlags_AutoFit;
    };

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

    float MaxAbs(const float* values, size_t count)
    {
        float m = 0.f;
        for (size_t i = 0; i < count; ++i)
            m = std::max(m, std::abs(values[i]));
        return m;
    }

    float MaxValue(const std::vector<float>& values)
    {
        return values.empty() ? 0.f : *std::max_element(values.begin(), values.end());
    }

    /*!
     * Draw `count` row-major (rows x cols) images as a grid of small heatmaps.
     * `titles` (optional) gives one title per image.
     */
    void HeatmapGrid(const char* id, const float* data, int count, int rows, int cols, int gridCols,
                     float width, double scaleMin, double scaleMax, ImPlotColormap colormap,
                     const std::vector<std::string>* titles = nullptr)
    {
        if (count <= 0)
            return;
        const int gridRows = (count + gridCols - 1) / gridCols;
        const float titleHeight = titles ? ImGui::GetTextLineHeightWithSpacing() : 0.f;
        const float cellWidth = width / float(gridCols);
        const ImVec2 size(width, gridRows * (cellWidth * float(rows) / float(cols) + titleHeight));

        ImPlot::PushColormap(colormap);
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(1.f, 1.f));
        const ImPlotSubplotFlags subplotFlags = ImPlotSubplotFlags_NoTitle | ImPlotSubplotFlags_NoLegend |
                                                ImPlotSubplotFlags_NoMenus | ImPlotSubplotFlags_NoResize;
        if (ImPlot::BeginSubplots(id, gridRows, gridCols, size, subplotFlags))
        {
            for (int k = 0; k < count; ++k)
            {
                const std::string label = (titles ? (*titles)[k] : std::string()) + "##" + std::to_string(k);
                if (ImPlot::BeginPlot(label.c_str(), ImVec2(), THUMBNAIL_FLAGS | (titles ? 0 : ImPlotFlags_NoTitle)))
                {
                    ImPlot::SetupAxes(nullptr, nullptr, CANVAS_AXES, CANVAS_AXES);
                    ImPlot::SetupAxesLimits(0.0, 1.0, 0.0, 1.0, ImPlotCond_Always);
                    ImPlot::PlotHeatmap("##map", data + size_t(k) * rows * cols, rows, cols, scaleMin, scaleMax, nullptr);
                    ImPlot::EndPlot();
                }
            }
            ImPlot::EndSubplots();
        }
        ImPlot::PopStyleVar();
        ImPlot::PopColormap();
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

    // Don't open a window larger than the screen.
    int workX = 0, workY = 0, workWidth = 0, workHeight = 0;
    if (GLFWmonitor* monitor = glfwGetPrimaryMonitor())
    {
        glfwGetMonitorWorkarea(monitor, &workX, &workY, &workWidth, &workHeight);
        if (workWidth > 0 && workHeight > 0)
        {
            width = std::min(width, unsigned(workWidth * 0.95));
            height = std::min(height, unsigned(workHeight * 0.9));
        }
    }
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);   // Shown once it is centered.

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

    // Center the window (including its title bar and borders) in the work area.
    if (workWidth > 0 && workHeight > 0)
    {
        int left = 0, top = 0, right = 0, bottom = 0;
        glfwGetWindowFrameSize(mWindow, &left, &top, &right, &bottom);
        const int outerWidth = int(width) + left + right, outerHeight = int(height) + top + bottom;
        glfwSetWindowPos(mWindow, workX + std::max(0, (workWidth - outerWidth) / 2) + left,
                         workY + std::max(0, (workHeight - outerHeight) / 2) + top);
    }
    glfwShowWindow(mWindow);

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

void View::PullModelData(const Model& model)
{
    model.CopyNewHistory(mHistory);
    model.CopyNewAccuracy(mAccuracy);
    if (!mArchitecture)
        mArchitecture = model.GetArchitecture();
    mSnapshot = model.GetSnapshot();
    if (!mEvaluation)
        mEvaluation = model.GetEvaluation();
    if (!mDatasetInfo)
        mDatasetInfo = model.GetDatasetInfo();
    model.CopyNewEmbeddings(mEmbeddings);

    // Moving average of the loss, updated incrementally for the new batches.
    const size_t window = size_t(std::max(1, mSmoothingWindow));
    for (size_t i = mSmoothedLoss.size(); i < mHistory.loss.size(); ++i)
    {
        const size_t first = i + 1 >= window ? i + 1 - window : 0;
        double sum = 0.0;
        for (size_t j = first; j <= i; ++j)
            sum += mHistory.loss[j];
        mSmoothedLoss.push_back(float(sum / double(i + 1 - first)));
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

    PullModelData(model);
    const Model::Status status = model.GetStatus();

    DrawTrainingWindow(model, status);
    DrawDigitWindow(model, status);
    DrawNetworkWindow(status);
    DrawEvaluationWindow(status);
    DrawDataWindow(status);
    if (mResetLayoutFrames > 0)
        --mResetLayoutFrames;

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

// --- Window layout -----------------------------------------------------------
// Three columns: Training | Digit + Network | Evaluation + Data.

void View::PlaceWindow(float x0, float y0, float x1, float y1) const
{
    const ImVec2 display = ImGui::GetIO().DisplaySize;
    constexpr float GAP = 6.f;
    const ImGuiCond cond = mResetLayoutFrames > 0 ? ImGuiCond_Always : ImGuiCond_FirstUseEver;
    ImGui::SetNextWindowPos(ImVec2(display.x * x0 + GAP, display.y * y0 + GAP), cond);
    ImGui::SetNextWindowSize(ImVec2(display.x * (x1 - x0) - 2 * GAP, display.y * (y1 - y0) - 2 * GAP), cond);
}

// --- Training ----------------------------------------------------------------

void View::DrawTrainingWindow(Model& model, const Model::Status& status)
{
    PlaceWindow(0.f, 0.f, 0.34f, 1.f);
    if (ImGui::Begin("Training"))
    {
        ImGui::Text("State: %s", StateName(status.state));
        ImGui::TextWrapped("%s", status.message.c_str());

        const float fraction = status.totalSamples > 0
            ? std::min(1.f, float(status.samplesSeen) / float(status.totalSamples)) : 0.f;
        char overlay[64];
        std::snprintf(overlay, sizeof(overlay), "%zu / %zu samples", status.samplesSeen, status.totalSamples);
        ImGui::ProgressBar(fraction, ImVec2(-130.f, 0.f), overlay);
        ImGui::SameLine();
        ImGui::BeginDisabled(status.state != Model::State::Training);
        if (ImGui::Button("Stop training", ImVec2(-1.f, 0.f)))
            model.StopTraining();
        ImGui::EndDisabled();

        if (status.testAccuracy >= 0.0)
            ImGui::Text("Test accuracy: %.2f%%", status.testAccuracy * 100.0);
        if (!mAccuracy.empty())
        {
            const Model::AccuracyPoint& last = mAccuracy.back();
            ImGui::Text("Last check (batch %.0f): train %.2f%%, validation %.2f%%",
                        last.batch, last.train * 100.f, last.validation * 100.f);
        }

        ImGui::SetNextItemWidth(150.f);
        if (ImGui::SliderInt("Loss smoothing", &mSmoothingWindow, 1, 200))
            mSmoothedLoss.clear();      // Recomputed in PullModelData() next frame.
        ImGui::SameLine();
        ImGui::Checkbox("Demo windows", &mShowDemoWindows);
        ImGui::SameLine();
        if (ImGui::SmallButton("Reset layout"))
            mResetLayoutFrames = 2;     // This window is placed again on the next frame.

        DrawTrainingPlots();
    }
    ImGui::End();
}

void View::DrawTrainingPlots()
{
    // Four stacked plots sharing the x axis (batch index).
    static float rowRatios[] = { 3.f, 2.f, 1.5f, 1.2f };
    const PlotZoom zoom("##progress");     // The x axes are linked, so the four plots zoom together.
    const ImPlotAxisFlags autoFit = zoom.Flags();
    if (!ImPlot::BeginSubplots("##progress", 4, 1, ImVec2(-1.f, ImGui::GetContentRegionAvail().y),
                               ImPlotSubplotFlags_NoTitle | ImPlotSubplotFlags_LinkAllX, rowRatios))
        return;

    if (ImPlot::BeginPlot("Loss"))
    {
        ImPlot::SetupAxes(nullptr, "NLL loss", autoFit, autoFit);
        ImPlotSpec raw;
        raw.LineColor = ImVec4(0.45f, 0.65f, 1.f, 0.35f);
        ImPlot::PlotLine("per batch", mHistory.loss.data(), int(mHistory.loss.size()), 1.0, 0.0, raw);
        ImPlotSpec smooth;
        smooth.LineColor = ImVec4(1.f, 0.6f, 0.2f, 1.f);
        smooth.LineWeight = 2.f;
        ImPlot::PlotLine("moving average", mSmoothedLoss.data(), int(mSmoothedLoss.size()), 1.0, 0.0, smooth);
        zoom.Track();
        ImPlot::EndPlot();
    }

    if (ImPlot::BeginPlot("Accuracy"))
    {
        ImPlot::SetupAxes(nullptr, "accuracy", autoFit, autoFit);
        ImPlot::SetupAxisFormat(ImAxis_Y1, "%.2f");
        ImPlot::SetupLegend(ImPlotLocation_SouthEast);
        if (!mAccuracy.empty())
        {
            ImPlotSpec spec;
            spec.Marker = ImPlotMarker_Circle;
            spec.Stride = int(sizeof(Model::AccuracyPoint));
            const int count = int(mAccuracy.size());
            ImPlot::PlotLine("train", &mAccuracy[0].batch, &mAccuracy[0].train, count, spec);
            ImPlot::PlotLine("validation", &mAccuracy[0].batch, &mAccuracy[0].validation, count, spec);
        }
        zoom.Track();
        ImPlot::EndPlot();
    }

    if (ImPlot::BeginPlot("Gradient norm"))
    {
        ImPlot::SetupAxes(nullptr, "||gradient||", autoFit, autoFit);
        ImPlot::PlotLine("gradient norm", mHistory.gradientNorm.data(), int(mHistory.gradientNorm.size()));
        zoom.Track();
        ImPlot::EndPlot();
    }

    if (ImPlot::BeginPlot("Learning rate"))
    {
        ImPlot::SetupAxes("batch", "rate", autoFit, autoFit);
        ImPlot::SetupAxisFormat(ImAxis_Y1, "%.1e");
        ImPlot::PlotLine("learning rate", mHistory.learningRate.data(), int(mHistory.learningRate.size()));
        zoom.Track();
        ImPlot::EndPlot();
    }

    ImPlot::EndSubplots();
}

// --- Digit canvas ------------------------------------------------------------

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
    PlaceWindow(0.34f, 0.f, 0.65f, 0.58f);
    if (ImGui::Begin("Digit"))
    {
        ImGui::TextUnformatted("Draw a digit: left mouse paints, right mouse erases.");

        const float bottomHeight = 150.f;
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float side = std::max(100.f, std::min(avail.x, avail.y - bottomHeight));

        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0.f, 0.f));
        if (ImPlot::BeginPlot("##canvas", ImVec2(side, side), ImPlotFlags_CanvasOnly))
        {
            ImPlot::SetupAxes(nullptr, nullptr, CANVAS_AXES, CANVAS_AXES);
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
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
            ImPlot::SetupAxesLimits(-0.5, 9.5, 0.0, 1.0, ImPlotCond_Always);
            ImPlot::SetupAxisTicks(ImAxis_X1, DIGIT_TICKS, K, DIGIT_LABELS);
            ImPlot::PlotBars("p", mPrediction.probabilities.data(), K, 0.7);
            ImPlot::EndPlot();
        }
        ImGui::SameLine();
        // What the network actually sees after centering/scaling.
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0.f, 0.f));
        if (ImPlot::BeginPlot("##input", ImVec2(rowHeight, rowHeight), ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs))
        {
            ImPlot::SetupAxes(nullptr, nullptr, CANVAS_AXES, CANVAS_AXES);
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

// --- Inside the network ------------------------------------------------------

void View::DrawNetworkWindow(const Model::Status& status)
{
    PlaceWindow(0.34f, 0.58f, 0.65f, 1.f);
    if (ImGui::Begin("Network"))
    {
        if (ImGui::BeginTabBar("##network_tabs"))
        {
            if (ImGui::BeginTabItem("Graph"))
            {
                DrawGraph();
                ImGui::EndTabItem();
            }
            if (mArchitecture && mArchitecture->recurrent && ImGui::BeginTabItem("Sequence"))
            {
                DrawSequence();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Filters"))
            {
                DrawFilters();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Feature maps"))
            {
                if (status.state != Model::State::Ready)
                    ImGui::TextUnformatted("Available once training has finished.");
                DrawFeatureMaps();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Weights & gradients"))
            {
                DrawParameterHistograms();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
}

namespace
{
    using Kind = Model::LayerInfo::Kind;

    const ImVec4 POSITIVE_COLOR(0.25f, 0.55f, 0.95f, 1.f);   // Same convention as the RdBu colormap.
    const ImVec4 NEGATIVE_COLOR(0.92f, 0.32f, 0.25f, 1.f);

    //! Mean activation of each map (clamped at 0), scaled so the strongest map of the layer is 1.
    std::vector<float> NormalizedMapMeans(const std::vector<float>& maps, int count)
    {
        std::vector<float> means;
        if (maps.empty() || count <= 0 || maps.size() % size_t(count) != 0)
            return means;
        const size_t perMap = maps.size() / size_t(count);
        means.resize(size_t(count));
        float largest = 1e-6f;
        for (int i = 0; i < count; ++i)
        {
            double sum = 0.0;
            for (size_t k = 0; k < perMap; ++k)
                sum += maps[size_t(i) * perMap + k];
            means[i] = std::max(0.f, float(sum / double(perMap)));
            largest = std::max(largest, means[i]);
        }
        for (float& v : means)
            v /= largest;
        return means;
    }

    float L2Norm(const float* values, size_t count)
    {
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i)
            sum += double(values[i]) * values[i];
        return float(std::sqrt(sum));
    }

    ImU32 WithAlpha(ImVec4 color, float alpha)
    {
        color.w *= alpha;
        return ImGui::GetColorU32(color);
    }

    //! Name of the stage (conv/pool/dense layer) whose displayed output is layer `layer`.
    std::string StageName(const Model::Architecture& arch, int layer)
    {
        for (int s : arch.stages)
            if (s <= layer && layer <= arch.layers[s].displayLayer)
                return arch.layers[s].name;
        return layer >= 0 && layer < int(arch.layers.size()) ? arch.layers[layer].name : std::string("input");
    }

    //! "conv1 + LeakyReLU" for a stage whose display layer is an activation function.
    std::string StageTitle(const Model::Architecture& arch, int stage)
    {
        const Model::LayerInfo& info = arch.layers[stage];
        std::string title = info.name;
        for (int i = stage + 1; i <= info.displayLayer; ++i)
            title += " + " + arch.layers[i].type;
        return title;
    }

    //! Columns that fit `count` cells of the given aspect ratio (width / height) into `area`.
    int FitColumns(int count, float cellAspect, ImVec2 area)
    {
        int best = 1;
        float bestCell = 0.f;
        for (int cols = 1; cols <= count; ++cols)
        {
            const int rows = (count + cols - 1) / cols;
            const float cell = std::min(area.x / float(cols), area.y / float(rows) * cellAspect);
            if (cell > bestCell)
            {
                bestCell = cell;
                best = cols;
            }
        }
        return best;
    }

    /*!
     * Connections into a stage, one value per (target node, source node), from the
     * stage's parameters and (optionally) the activations of its input:
     *  - convolution: L2 norm of the kernel, times the source map's relative activation;
     *  - pooling: 1-to-1, no weights;
     *  - dense: with activations, the exact contribution of the source map's values to the
     *    target (sum of weight x input); otherwise the L2 norm of the connecting weights;
     *  - recurrent: the L2 norm of the input weights of all four gates (the gates are
     *    non-linear, so there is no exact per-source contribution).
     * The first stage's only source is the input image.
     */
    struct Connections
    {
        std::vector<float> values;      //!< [target * sources + source]; empty: draw nothing.
        float maxAbs = 1e-9f;
        bool isSigned = false;          //!< Values are signed contributions.
        bool oneToOne = false;
        bool limited = false;           //!< Draw only the strongest per target.
    };

    Connections ComputeConnections(const Model::LayerInfo& info, const Model::NetworkSnapshot::Layer* params,
                                   int sources, const std::vector<float>* input, const std::vector<float>& sourceValues)
    {
        Connections result;
        const int targets = info.output.maps;
        if (info.kind == Kind::Pooling)
        {
            result.oneToOne = sources == targets;
            return result;
        }
        if (!params || (info.input.maps != sources && sources != 1))
            return result;
        const std::vector<float>& w = params->weights;
        result.values.assign(size_t(targets) * sources, 0.f);

        if (info.kind == Kind::Convolution)
        {
            const size_t kernel = size_t(info.kernelWidth) * info.kernelHeight;
            if (w.size() < kernel * targets * sources)
                return Connections();
            for (int o = 0; o < targets; ++o)
                for (int i = 0; i < sources; ++i)
                {
                    const float scale = sourceValues.empty() ? 1.f : sourceValues[i];
                    result.values[size_t(o) * sources + i] = L2Norm(w.data() + (size_t(o) * sources + i) * kernel, kernel) * scale;
                }
        }
        else if (info.kind == Kind::Dense)
        {
            const size_t in = size_t(info.input.Size()), out = size_t(targets), group = size_t(info.input.MapSize());
            if (w.size() < in * out)
                return Connections();
            const bool withInput = input && input->size() == in;
            result.isSigned = withInput;
            result.limited = true;
            for (int o = 0; o < targets; ++o)
                for (int i = 0; i < sources; ++i)
                {
                    double sum = 0.0;
                    for (size_t k = 0; k < group; ++k)
                    {
                        const size_t f = size_t(i) * group + k;
                        const double weight = w[f * out + size_t(o)];
                        sum += withInput ? weight * (*input)[f] : weight * weight;
                    }
                    result.values[size_t(o) * sources + i] = withInput ? float(sum) : float(std::sqrt(sum));
                }
        }
        else if (info.kind == Kind::Recurrent)
        {
            // Four (out x in) column-major input weight matrices: block input, input/forget/output gates.
            const size_t in = size_t(info.input.Size()), out = size_t(targets), group = in / size_t(sources);
            if (w.size() < 4 * in * out)
                return Connections();
            result.limited = true;
            for (int o = 0; o < targets; ++o)
                for (int i = 0; i < sources; ++i)
                {
                    double sum = 0.0;
                    for (size_t gate = 0; gate < 4; ++gate)
                        for (size_t k = 0; k < group; ++k)
                        {
                            const double weight = w[gate * in * out + (size_t(i) * group + k) * out + size_t(o)];
                            sum += weight * weight;
                        }
                    result.values[size_t(o) * sources + i] = float(std::sqrt(sum));
                }
        }
        result.maxAbs = std::max(1e-9f, MaxAbs(result.values.data(), result.values.size()));
        return result;
    }
}

/*
 * The network as nodes and connections, built from Model::Architecture. A
 * convolutional layer has thousands of neurons that share their weights, so the
 * graph uses one node per feature map (one per neuron for dense layers) and one
 * edge per kernel (input map -> output map). Edges into a dense layer show how
 * much each source map adds to the target (or, without a prediction, how large
 * the connecting weights are).
 */
void View::DrawGraph()
{
    if (!mArchitecture)
    {
        ImGui::TextUnformatted("Waiting for the network to be built ...");
        return;
    }
    const Model::Architecture& arch = *mArchitecture;
    const Model::Prediction& p = mPrediction;
    const bool hasPrediction = p.digit >= 0 && p.activations.size() == arch.layers.size();
    const bool hasWeights = mSnapshot != nullptr;
    const int stageCount = int(arch.stages.size());

    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.f);
    ImGui::SliderInt("Dense edges per node", &mGraphEdgesPerDigit, 1, 32);
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip())
    {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.f);
        ImGui::TextUnformatted(
            "One node per feature map (convolution/pooling) or per neuron (dense). Edge thickness is the "
            "strength of the kernel connecting two maps; with a drawn digit it is also scaled by how "
            "active the source map is.\n\nEdges into a dense layer show how much each source adds to "
            "the target's value: blue pushes it up, red down. Only the strongest ones per node are "
            "drawn; hover over a node to see all of its connections.\n\nA recurrent layer (marked with a "
            "loop) reads the image one row per time step and feeds its output back into itself; its edges "
            "show the strength of its input weights.\n\nMouse wheel: zoom, drag: pan, "
            "double-click: reset the view.");
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
    ImGui::SameLine();
    if (!hasWeights)
        ImGui::TextDisabled("Waiting for training to start ...");
    else if (!hasPrediction)
        ImGui::TextDisabled("Draw a digit to see the activations.");
    else
        ImGui::TextDisabled("Prediction: %d (%.0f%%)", p.digit, 100.f * p.probabilities[p.digit]);
    if (stageCount == 0)
        return;

    // --- Columns ----------------------------------------------------------------
    struct Column
    {
        int layer = -1;             //!< Architecture layer (a stage).
        int nodes = 0;
        float x = 0.f, radius = 0.f;
        std::vector<float> values;  //!< Node intensity in [0, 1]; empty without a prediction.
        Connections in;             //!< Edges from the previous column (or the input image).
    };
    std::vector<Column> columns(static_cast<size_t>(stageCount));
    for (int c = 0; c < stageCount; ++c)
    {
        Column& column = columns[c];
        column.layer = arch.stages[c];
        const Model::LayerInfo& info = arch.layers[column.layer];
        column.nodes = info.output.maps;
        if (hasPrediction)
        {
            if (column.layer == arch.logitsLayer)
                column.values.assign(p.probabilities.begin(), p.probabilities.end());
            else
                column.values = NormalizedMapMeans(p.activations[info.displayLayer], column.nodes);
        }
        const int sources = c == 0 ? 1 : columns[c - 1].nodes;
        const std::vector<float>* input = hasPrediction && column.layer > 0 ? &p.activations[column.layer - 1] : nullptr;
        static const std::vector<float> none;
        column.in = ComputeConnections(info, hasWeights ? mSnapshot->Find(column.layer) : nullptr, sources, input,
                                       c > 0 ? columns[c - 1].values : none);
    }

    // --- Layout -----------------------------------------------------------------
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 size(std::max(avail.x, 320.f), std::max(avail.y, 220.f));
    const ImVec2 p1(p0.x + size.x, p0.y + size.y);
    ImGui::InvisibleButton("##graph", size);
    ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);     // The wheel zooms the graph instead of scrolling the window.
    const bool canvasHovered = ImGui::IsItemHovered();
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mouse = io.MousePos;

    // Zoom (wheel, around the mouse) and pan (left-drag); double-click resets. The layout below is computed
    // for a virtual canvas of size * zoom placed at p0 + pan, and clipped to the real one.
    if (canvasHovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
    {
        mGraphZoom = 1.f;
        mGraphPanX = mGraphPanY = 0.f;
    }
    else
    {
        if (canvasHovered && io.MouseWheel != 0.f)
        {
            const float zoom = std::clamp(mGraphZoom * std::pow(1.2f, io.MouseWheel), 1.f, 30.f);
            const float k = zoom / mGraphZoom;      // Keep the point under the mouse in place.
            mGraphPanX = (mouse.x - p0.x) - ((mouse.x - p0.x) - mGraphPanX) * k;
            mGraphPanY = (mouse.y - p0.y) - ((mouse.y - p0.y) - mGraphPanY) * k;
            mGraphZoom = zoom;
        }
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.f))
        {
            mGraphPanX += io.MouseDelta.x;
            mGraphPanY += io.MouseDelta.y;
        }
    }
    mGraphPanX = std::clamp(mGraphPanX, size.x * (1.f - mGraphZoom), 0.f);
    mGraphPanY = std::clamp(mGraphPanY, size.y * (1.f - mGraphZoom), 0.f);
    const ImVec2 v0(p0.x + mGraphPanX, p0.y + mGraphPanY);
    const ImVec2 vsize(size.x * mGraphZoom, size.y * mGraphZoom);

    const float lineHeight = ImGui::GetTextLineHeight();
    const float top = v0.y + 4.f;
    const float height = std::max(50.f, vsize.y - 2.f * lineHeight - 12.f);  // Column titles below.
    const float labelWidth = ImGui::CalcTextSize("9 100%").x + 10.f;
    const float left = v0.x + 4.f;
    const float right = v0.x + vsize.x - labelWidth;
    const float imageSize = std::min(height * 0.3f, (right - left) / float(stageCount + 1) * 0.8f);
    const float gap = (right - left - imageSize) / float(stageCount);
    for (int c = 0; c < stageCount; ++c)
    {
        Column& column = columns[c];
        column.x = left + imageSize + gap * (float(c) + 0.5f);
        column.radius = std::clamp(0.36f * height / float(column.nodes), 1.5f,
                                   std::max(1.5f, std::min(12.f * mGraphZoom, gap * 0.2f)));
    }
    const auto center = [&](int c, int i) {
        return ImVec2(columns[c].x, top + (float(i) + 0.5f) * height / float(columns[c].nodes));
    };
    const ImVec2 imageMin(left, top + 0.5f * (height - imageSize));
    const ImVec2 imageMax(left + imageSize, imageMin.y + imageSize);

    // --- Hit test -----------------------------------------------------------------
    int hoveredColumn = -1, hoveredNode = -1;   // hoveredColumn -2: the input image.
    if (canvasHovered)
    {
        if (mouse.x >= imageMin.x && mouse.x <= imageMax.x && mouse.y >= imageMin.y && mouse.y <= imageMax.y)
            hoveredColumn = -2;
        for (int c = 0; c < stageCount && hoveredColumn == -1; ++c)
        {
            if (std::abs(mouse.x - columns[c].x) > columns[c].radius + 3.f)
                continue;
            // Nearest node of the column.
            const float spacing = height / float(columns[c].nodes);
            const int i = std::clamp(int((mouse.y - top) / spacing), 0, columns[c].nodes - 1);
            const ImVec2 at = center(c, i);
            const float reach = std::max(columns[c].radius, 0.5f * spacing) + 1.f;
            if (std::abs(mouse.y - at.y) <= reach)
            {
                hoveredColumn = c;
                hoveredNode = i;
            }
        }
    }
    const auto touches = [&](int column, int node) { return hoveredColumn == column && hoveredNode == node; };

    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(p0, p1, true);
    const ImVec4 textColor = ImGui::GetStyleColorVec4(ImGuiCol_Text);

    // strength in [-1, 1]; the sign only matters when `isSigned` is true.
    const auto drawEdge = [&](ImVec2 a, ImVec2 b, float strength, bool isSigned, bool highlighted) {
        const float s = std::min(1.f, std::abs(strength));
        float alpha = 0.04f + 0.7f * s * s * s;     // Fade weak edges out so the strong ones stand out.
        if (highlighted)
            alpha = std::max(alpha, 0.45f);
        else if (hoveredColumn != -1)
            alpha *= 0.15f;
        const ImVec4 color = !isSigned ? textColor : (strength >= 0.f ? POSITIVE_COLOR : NEGATIVE_COLOR);
        const float bend = (b.x - a.x) * 0.5f;
        draw->AddBezierCubic(a, ImVec2(a.x + bend, a.y), ImVec2(b.x - bend, b.y), b,
                             WithAlpha(color, alpha), 0.5f + 2.5f * s * s);
    };

    // --- Edges --------------------------------------------------------------------
    std::vector<int> order;
    for (int c = 0; c < stageCount; ++c)
    {
        const Column& column = columns[c];
        const int sources = c == 0 ? 1 : columns[c - 1].nodes;
        const auto source = [&](int i) {
            if (c == 0)
                return ImVec2(imageMax.x, top + 0.5f * height);
            const ImVec2 at = center(c - 1, i);
            return ImVec2(at.x + columns[c - 1].radius, at.y);
        };
        const auto sourceHovered = [&](int i) { return c == 0 ? hoveredColumn == -2 : touches(c - 1, i); };

        if (column.in.oneToOne)
        {
            for (int m = 0; m < column.nodes; ++m)
            {
                const ImVec2 target = center(c, m);
                drawEdge(source(m), ImVec2(target.x - column.radius, target.y), 0.6f, false,
                         sourceHovered(m) || touches(c, m));
            }
            continue;
        }
        if (column.in.values.empty())
            continue;

        order.resize(size_t(sources));
        const int keep = column.in.limited ? std::min(mGraphEdgesPerDigit, sources) : sources;
        for (int o = 0; o < column.nodes; ++o)
        {
            const float* row = column.in.values.data() + size_t(o) * sources;
            for (int i = 0; i < sources; ++i)
                order[i] = i;
            if (keep < sources)
                std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                                  [&](int a, int b) { return std::abs(row[a]) > std::abs(row[b]); });
            const ImVec2 target = center(c, o);
            for (int rank = 0; rank < sources; ++rank)
            {
                const int i = order[rank];
                const bool highlighted = sourceHovered(i) || touches(c, o);
                if (rank < keep || highlighted)
                    drawEdge(source(i), ImVec2(target.x - column.radius, target.y), row[i] / column.in.maxAbs,
                             column.in.isSigned, highlighted);
            }
        }
    }

    // --- Nodes ----------------------------------------------------------------------
    if (hasPrediction)
    {
        const float cell = imageSize / float(N);
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c)
                if (p.input[r][c] > 0.02f)
                {
                    const ImVec2 a(imageMin.x + c * cell, imageMin.y + r * cell);
                    draw->AddRectFilled(a, ImVec2(a.x + cell, a.y + cell), WithAlpha(textColor, p.input[r][c]));
                }
    }
    draw->AddRect(imageMin, imageMax, ImGui::GetColorU32(ImGuiCol_Border), 0.f, 0, hoveredColumn == -2 ? 2.f : 1.f);

    const ImU32 emptyFill = ImGui::GetColorU32(ImGuiCol_FrameBg);
    const ImU32 border = ImGui::GetColorU32(ImGuiCol_Border);
    const ImU32 accent = ImGui::GetColorU32(ImGuiCol_PlotHistogram);
    for (int c = 0; c < stageCount; ++c)
    {
        const Column& column = columns[c];
        const bool isOutput = column.layer == arch.logitsLayer && column.nodes == K;
        for (int i = 0; i < column.nodes; ++i)
        {
            const ImVec2 at = center(c, i);
            const ImU32 fill = column.values.empty()
                ? emptyFill
                : ImGui::GetColorU32(ImPlot::SampleColormap(column.values[i], ImPlotColormap_Viridis));
            draw->AddCircleFilled(at, column.radius, fill);
            if (column.radius >= 3.f || touches(c, i))
                draw->AddCircle(at, column.radius, touches(c, i) ? ImGui::GetColorU32(ImGuiCol_Text) : border,
                                0, touches(c, i) ? 2.f : 1.f);
            if (isOutput)
            {
                const bool predicted = hasPrediction && i == p.digit;
                if (predicted)
                    draw->AddCircle(at, column.radius + 3.f, accent, 0, 2.f);
                char label[16];
                if (hasPrediction)
                    std::snprintf(label, sizeof(label), "%d %3.0f%%", i, 100.f * p.probabilities[i]);
                else
                    std::snprintf(label, sizeof(label), "%d", i);
                draw->AddText(ImVec2(at.x + column.radius + 6.f, at.y - 0.5f * lineHeight),
                              predicted ? accent : ImGui::GetColorU32(ImGuiCol_Text), label);
            }
        }
    }

    // Column titles.
    const auto drawTitle = [&](float x, const std::string& title, const std::string& shape) {
        const float y = top + height + 6.f;
        draw->AddText(ImVec2(x - 0.5f * ImGui::CalcTextSize(title.c_str()).x, y), ImGui::GetColorU32(ImGuiCol_Text),
                      title.c_str());
        draw->AddText(ImVec2(x - 0.5f * ImGui::CalcTextSize(shape.c_str()).x, y + lineHeight),
                      ImGui::GetColorU32(ImGuiCol_TextDisabled), shape.c_str());
    };
    drawTitle(0.5f * (imageMin.x + imageMax.x), "input",
              arch.recurrent ? std::to_string(N) + " rows" : std::to_string(N) + "x" + std::to_string(N));
    for (const Column& column : columns)
    {
        const Model::LayerInfo& info = arch.layers[column.layer];
        drawTitle(column.x, info.name, info.output.ToString());
        if (info.kind == Kind::Recurrent)
        {
            // A small circular arrow after the name: the output is fed back at the next step.
            const float r = 0.3f * lineHeight;
            const ImVec2 c(column.x + 0.5f * ImGui::CalcTextSize(info.name.c_str()).x + r + 5.f,
                           top + height + 6.f + 0.5f * lineHeight);
            const ImU32 color = ImGui::GetColorU32(ImGuiCol_Text);
            const float a0 = -0.6f, a1 = 4.4f;
            draw->PathArcTo(c, r, a0, a1, 16);
            draw->PathStroke(color, 0, 1.5f);
            const ImVec2 tip(c.x + r * std::cos(a1), c.y + r * std::sin(a1));
            draw->AddTriangleFilled(ImVec2(tip.x - 3.f, tip.y - 2.5f), ImVec2(tip.x + 3.f, tip.y - 2.5f),
                                    ImVec2(tip.x, tip.y + 2.5f), color);
        }
    }
    draw->PopClipRect();

    // --- Tooltip --------------------------------------------------------------------
    if (hoveredColumn == -1)
        return;
    ImGui::BeginTooltip();
    if (hoveredColumn == -2)
    {
        ImGui::TextUnformatted("Input: the drawing, centered and scaled like MNIST.");
        ImGui::EndTooltip();
        return;
    }

    const Column& column = columns[hoveredColumn];
    const Model::LayerInfo& info = arch.layers[column.layer];
    const int node = hoveredNode;
    const bool isOutput = column.layer == arch.logitsLayer && column.nodes == K;
    const std::string sourceName = hoveredColumn == 0 ? std::string("the input") : arch.layers[columns[hoveredColumn - 1].layer].name;
    const bool sourceIsMaps = info.input.MapSize() > 1;

    if (isOutput)
        ImGui::Text("Digit %d (%s)", node, StageTitle(arch, column.layer).c_str());
    else
        ImGui::Text("%s, %s %d", StageTitle(arch, column.layer).c_str(),
                    info.output.MapSize() > 1 ? "map" : info.kind == Kind::Recurrent ? "unit" : "neuron", node);

    if (hasPrediction)
    {
        const std::vector<float>& out = p.activations[info.displayLayer];
        const int mapSize = info.output.MapSize();
        if (isOutput)
            ImGui::Text("Probability %.1f%%, score (logit) %.2f", 100.f * p.probabilities[node], out[node]);
        else if (mapSize > 1)
        {
            ImGui::Text("Mean activation: %.3f (relative)", column.values[node]);
            const float range = std::max(1e-6f, MaxValue(out));
            HeatmapGrid("##tooltip_map", out.data() + size_t(node) * mapSize, 1, info.output.height, info.output.width,
                        1, ImGui::GetFontSize() * 8.f, 0.0, range, ImPlotColormap_Viridis);
        }
        else
            ImGui::Text("Value: %.3f", out[node]);

        // A recurrent unit's output after each image row.
        const int size = info.output.Size();
        if (info.kind == Kind::Recurrent && p.stepActivations.size() == arch.layers.size() &&
            p.stepActivations[info.displayLayer].size() == size_t(arch.steps) * size)
        {
            std::vector<float> values(static_cast<size_t>(arch.steps));
            for (int t = 0; t < arch.steps; ++t)
                values[t] = p.stepActivations[info.displayLayer][size_t(t) * size + node];
            ImGui::TextUnformatted("Output after each image row:");
            if (ImPlot::BeginPlot("##unit_steps", ImVec2(ImGui::GetFontSize() * 16.f, ImGui::GetFontSize() * 6.f),
                                  ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoInputs | ImPlotFlags_NoTitle))
            {
                ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
                ImPlot::SetupAxesLimits(1.0, double(arch.steps), -1.0, 1.0, ImPlotCond_Always);
                ImPlot::PlotLine("##unit", values.data(), arch.steps, 1.0, 1.0);
                ImPlot::EndPlot();
            }
        }
    }

    if (info.kind == Kind::Convolution && hasWeights)
    {
        // The kernels that produce this map, one per input map.
        if (const Model::NetworkSnapshot::Layer* params = mSnapshot->Find(column.layer))
        {
            const int kernel = info.kernelWidth * info.kernelHeight;
            const int count = info.input.maps;
            if (params->weights.size() >= size_t(kernel) * count * info.output.maps)
            {
                const float* kernels = params->weights.data() + size_t(node) * count * kernel;
                const float range = std::max(1e-6f, MaxAbs(kernels, size_t(count) * kernel));
                ImGui::Text("Kernel%s from %s (red < 0 < blue):", count > 1 ? "s" : "", sourceName.c_str());
                const int gridCols = std::min(count, 8);
                HeatmapGrid("##tooltip_kernels", kernels, count, info.kernelHeight, info.kernelWidth, gridCols,
                            ImGui::GetFontSize() * 2.6f * float(gridCols), -range, range, ImPlotColormap_RdBu);
            }
        }
    }

    if (info.kind == Kind::Dense && column.in.isSigned && hasPrediction)
    {
        // Split the value into the contributions of the sources.
        const int sources = hoveredColumn == 0 ? 1 : columns[hoveredColumn - 1].nodes;
        const float* row = column.in.values.data() + size_t(node) * sources;
        std::vector<int> ranked(static_cast<size_t>(sources));
        for (int i = 0; i < sources; ++i)
            ranked[i] = i;
        std::sort(ranked.begin(), ranked.end(), [&](int a, int b) { return std::abs(row[a]) > std::abs(row[b]); });
        if (const Model::NetworkSnapshot::Layer* params = mSnapshot->Find(column.layer))
        {
            const size_t biasIndex = size_t(info.input.Size()) * info.output.Size() + node;
            if (biasIndex < params->weights.size())
                ImGui::Text("= bias %+.2f", params->weights[biasIndex]);
        }
        const int shown = std::min(sources, 6);
        for (int rank = 0; rank < shown; ++rank)
            ImGui::Text("  %+.2f from %s %s %d", row[ranked[rank]], sourceName.c_str(),
                        sourceIsMaps ? "map" : "neuron", ranked[rank]);
        if (sources > shown)
            ImGui::TextDisabled("  ... and %d smaller terms", sources - shown);
    }

    // What this node feeds into the next dense layer.
    if (hasPrediction && hoveredColumn + 1 < stageCount)
    {
        const Column& next = columns[hoveredColumn + 1];
        if (next.in.isSigned && next.nodes <= K)
        {
            ImGui::Text("Adds to %s:", arch.layers[next.layer].name.c_str());
            for (int o = 0; o < next.nodes; ++o)
                ImGui::Text("  %d: %+.2f", o, next.in.values[size_t(o) * column.nodes + node]);
        }
    }
    ImGui::EndTooltip();
}

/*
 * How a recurrent network reads the image: one row per time step, top to bottom.
 * The image, the recurrent layer's output and the class probabilities are drawn
 * side by side with one row per step, so each image row lines up with the state
 * and the prediction right after the network has read it.
 */
void View::DrawSequence()
{
    if (!mArchitecture)
        return;
    const Model::Architecture& arch = *mArchitecture;
    const Model::Prediction& p = mPrediction;
    int layer = -1;     // The first recurrent layer.
    for (int s : arch.stages)
        if (arch.layers[s].kind == Kind::Recurrent)
        {
            layer = s;
            break;
        }
    if (layer < 0)
        return;
    const Model::LayerInfo& info = arch.layers[layer];
    const int steps = arch.steps, units = info.output.Size();

    if (p.digit < 0 || p.stepProbabilities.size() != size_t(steps) || p.stepActivations.size() != arch.layers.size() ||
        p.stepActivations[info.displayLayer].size() != size_t(steps) * units)
    {
        ImGui::TextWrapped("The network reads the image one row per time step, top to bottom, and carries its "
                           "%s state from one row to the next. Draw a digit to see its state and its prediction "
                           "after every row.", info.name.c_str());
        return;
    }
    const std::vector<float>& states = p.stepActivations[info.displayLayer];

    std::vector<float> probabilities(size_t(steps) * K), rowNumbers(static_cast<size_t>(steps));
    std::array<std::vector<float>, K> perDigit;
    std::vector<int> leader(static_cast<size_t>(steps));
    for (int t = 0; t < steps; ++t)
    {
        rowNumbers[t] = float(t + 1);
        const auto& step = p.stepProbabilities[t];
        leader[t] = int(std::max_element(step.begin(), step.end()) - step.begin());
        for (int d = 0; d < K; ++d)
        {
            probabilities[size_t(t) * K + d] = step[d];
            perDigit[d].push_back(step[d]);
        }
    }
    int settled = steps - 1;    // From this row on the final prediction stays the most likely digit.
    while (settled > 0 && leader[settled - 1] == p.digit)
        --settled;
    ImGui::TextWrapped("One image row per step, top to bottom. Prediction %d from row %d on (final %.0f%%).",
                       p.digit, settled + 1, 100.f * p.probabilities[p.digit]);

    // --- Image | recurrent state | probabilities, one row per step ----------------
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float lineHeight = ImGui::GetTextLineHeightWithSpacing();
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    // The probability columns are at least as wide as their digit labels; the image and the
    // state share the rest of the width with square cells.
    const float digitWidth = ImGui::CalcTextSize("0").x + 4.f;
    const float minProbabilityWidth = digitWidth * float(K);
    const float widthFactor = 1.f + float(units) / float(steps);
    const float plotHeight = std::max(60.f, std::min(avail.y * 0.55f - 2.f * lineHeight,
                                                     (avail.x - 2.f * spacing - minProbabilityWidth - 4.f) / widthFactor));
    const float cell = plotHeight / float(steps);
    const float probabilityWidth = std::max(minProbabilityWidth, cell * float(K));
    // Locked axes instead of ImPlotFlags_NoInputs, which would also disable IsPlotHovered().
    const ImPlotFlags flags = ImPlotFlags_CanvasOnly;
    int hoveredRow = -1;
    const auto trackRow = [&]() {
        if (ImPlot::IsPlotHovered())
            hoveredRow = std::clamp(int(double(steps) - ImPlot::GetPlotMousePos().y), 0, steps - 1);
        if (mSequenceRow >= 0)
        {
            // Outline the row of the hovered step.
            const ImVec2 a = ImPlot::PlotToPixels(ImPlot::GetPlotLimits().X.Min, double(steps - mSequenceRow));
            const ImVec2 b = ImPlot::PlotToPixels(ImPlot::GetPlotLimits().X.Max, double(steps - mSequenceRow - 1));
            ImPlot::PushPlotClipRect();
            ImPlot::GetPlotDrawList()->AddRect(a, b, IM_COL32(255, 255, 255, 220), 0.f, 0, 1.5f);
            ImPlot::PopPlotClipRect();
        }
    };
    std::array<float, K> digitX{};
    float digitY = 0.f;

    ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0.f, 0.f));
    ImGui::BeginGroup();
    ImGui::TextUnformatted("input rows");
    if (ImPlot::BeginPlot("##seq_input", ImVec2(plotHeight, plotHeight), flags))
    {
        ImPlot::SetupAxes(nullptr, nullptr, CANVAS_AXES, CANVAS_AXES);
        ImPlot::SetupAxesLimits(0.0, double(N), 0.0, double(steps), ImPlotCond_Always);
        ImPlot::PushColormap(ImPlotColormap_Viridis);
        ImPlot::PlotHeatmap("##rows", &p.input[0][0], N, N, 0.0, 1.0, nullptr, ImPlotPoint(0, 0),
                            ImPlotPoint(double(N), double(steps)));
        ImPlot::PopColormap();
        trackRow();
        ImPlot::EndPlot();
    }
    ImGui::EndGroup();
    ImGui::SameLine();

    ImGui::BeginGroup();
    ImGui::Text("%s output (%d units)", info.name.c_str(), units);
    if (ImPlot::BeginPlot("##seq_state", ImVec2(cell * float(units), plotHeight), flags))
    {
        ImPlot::SetupAxes(nullptr, nullptr, CANVAS_AXES, CANVAS_AXES);
        ImPlot::SetupAxesLimits(0.0, double(units), 0.0, double(steps), ImPlotCond_Always);
        ImPlot::PushColormap(ImPlotColormap_RdBu);
        ImPlot::PlotHeatmap("##state", states.data(), steps, units, -1.0, 1.0, nullptr, ImPlotPoint(0, 0),
                            ImPlotPoint(double(units), double(steps)));
        ImPlot::PopColormap();
        trackRow();
        ImPlot::EndPlot();
    }
    ImGui::EndGroup();
    ImGui::SameLine();

    ImGui::BeginGroup();
    ImGui::TextUnformatted("digit");
    if (ImPlot::BeginPlot("##seq_probabilities", ImVec2(probabilityWidth, plotHeight), flags))
    {
        ImPlot::SetupAxes(nullptr, nullptr, CANVAS_AXES, CANVAS_AXES);
        ImPlot::SetupAxesLimits(0.0, double(K), 0.0, double(steps), ImPlotCond_Always);
        ImPlot::PushColormap(ImPlotColormap_Viridis);
        ImPlot::PlotHeatmap("##probabilities", probabilities.data(), steps, K, 0.0, 1.0, nullptr, ImPlotPoint(0, 0),
                            ImPlotPoint(double(K), double(steps)));
        ImPlot::PopColormap();
        trackRow();
        for (int d = 0; d < K; ++d)
            digitX[d] = ImPlot::PlotToPixels(d + 0.5, 0.0).x;
        digitY = ImPlot::PlotToPixels(0.0, 0.0).y;
        ImPlot::EndPlot();
    }
    ImGui::EndGroup();
    ImPlot::PopStyleVar();

    // Digit labels under the probability columns.
    ImDrawList* draw = ImGui::GetWindowDrawList();
    for (int d = 0; d < K; ++d)
        draw->AddText(ImVec2(digitX[d] - 0.5f * ImGui::CalcTextSize(DIGIT_LABELS[d]).x, digitY + 2.f),
                      ImGui::GetColorU32(ImGuiCol_Text), DIGIT_LABELS[d]);
    ImGui::Dummy(ImVec2(1.f, lineHeight));

    // --- Probability of each digit after each row ---------------------------------
    if (ImPlot::BeginPlot("Probability after each row", ImVec2(-1.f, std::max(80.f, ImGui::GetContentRegionAvail().y)),
                          ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect))
    {
        ImPlot::SetupAxes("rows read", nullptr, ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
        ImPlot::SetupAxesLimits(1.0, double(steps), 0.0, 1.0, ImPlotCond_Always);
        ImPlot::SetupLegend(ImPlotLocation_East, ImPlotLegendFlags_Outside);
        ImPlot::PushColormap(ImPlotColormap_Deep);      // Same digit colors as the embeddings.
        for (int d = 0; d < K; ++d)
        {
            ImPlotSpec spec;
            spec.LineColor = ImPlot::GetColormapColor(d);
            spec.LineWeight = d == p.digit ? 3.f : 1.2f;
            ImPlot::PlotLine(DIGIT_LABELS[d], rowNumbers.data(), perDigit[d].data(), steps, spec);
        }
        ImPlot::PopColormap();
        if (ImPlot::IsPlotHovered())
            hoveredRow = std::clamp(int(std::lround(ImPlot::GetPlotMousePos().x)) - 1, 0, steps - 1);
        if (mSequenceRow >= 0)
        {
            const double x = double(mSequenceRow + 1);
            ImPlotSpec spec;
            spec.LineColor = ImVec4(1.f, 1.f, 1.f, 0.6f);
            ImPlot::PlotInfLines("##row", &x, 1, spec);
        }
        ImPlot::EndPlot();
    }

    mSequenceRow = hoveredRow;
    if (hoveredRow >= 0)
    {
        const auto& step = p.stepProbabilities[hoveredRow];
        std::array<int, K> order{};
        for (int d = 0; d < K; ++d)
            order[d] = d;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return step[a] > step[b]; });
        ImGui::BeginTooltip();
        ImGui::Text("After row %d of %d:", hoveredRow + 1, steps);
        for (int k = 0; k < 3; ++k)
            ImGui::Text("  %d: %.1f%%", order[k], 100.f * step[order[k]]);
        ImGui::EndTooltip();
    }
}

void View::DrawFilters()
{
    if (!mArchitecture || !mSnapshot)
    {
        ImGui::TextUnformatted("Waiting for training to start ...");
        return;
    }
    // Kernels of the first convolution layer.
    const Model::Architecture& arch = *mArchitecture;
    const Model::NetworkSnapshot::Layer* params = nullptr;
    const Model::LayerInfo* info = nullptr;
    for (int s : arch.stages)
        if (arch.layers[s].kind == Kind::Convolution)
        {
            info = &arch.layers[s];
            params = mSnapshot->Find(s);
            break;
        }
    if (!info)
    {
        ImGui::TextUnformatted("The network has no convolution layer.");
        return;
    }
    const int kernel = info->kernelWidth * info->kernelHeight;
    const int count = info->output.maps * info->input.maps;
    if (!params || params->weights.size() < size_t(kernel) * count)
        return;

    const float* kernels = params->weights.data();
    const float range = std::max(1e-6f, MaxAbs(kernels, size_t(kernel) * count));
    ImGui::Text("%s kernels (%dx%d) at batch %zu. Red = negative, blue = positive.", info->name.c_str(),
                info->kernelWidth, info->kernelHeight, mSnapshot->batch);

    // As large as the window allows.
    const float scaleWidth = 80.f;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 area(avail.x - scaleWidth - ImGui::GetStyle().ItemSpacing.x, avail.y);
    const float aspect = float(info->kernelWidth) / float(info->kernelHeight);
    const int gridCols = FitColumns(count, aspect, area);
    const int gridRows = (count + gridCols - 1) / gridCols;
    const float cell = std::max(12.f, std::min(area.x / float(gridCols), area.y / float(gridRows) * aspect));
    HeatmapGrid("##filters", kernels, count, info->kernelHeight, info->kernelWidth, gridCols, cell * float(gridCols),
                -range, range, ImPlotColormap_RdBu);
    ImGui::SameLine();
    ImPlot::ColormapScale("##filter_scale", -range, range, ImVec2(scaleWidth, cell / aspect * float(gridRows)), "%.2f",
                          0, ImPlotColormap_RdBu);
}

void View::DrawFeatureMaps()
{
    if (!mArchitecture || mPrediction.activations.size() != mArchitecture->layers.size())
    {
        ImGui::TextUnformatted("Draw a digit in the Digit window to see the activations it produces.");
        return;
    }
    const Model::Architecture& arch = *mArchitecture;
    constexpr int MAX_COLUMNS = 8;
    const float cellWidth = ImGui::GetContentRegionAvail().x / float(MAX_COLUMNS);

    if (std::none_of(arch.stages.begin(), arch.stages.end(), [&](int s) { return arch.layers[s].output.MapSize() > 1; }))
    {
        ImGui::TextUnformatted("The network has no convolution or pooling layers, so there are no feature maps.");
        ImGui::TextUnformatted("The Graph tab shows the neurons' values.");
        return;
    }

    // Every convolution / pooling output, at the same cell size.
    for (int s : arch.stages)
    {
        const Model::LayerInfo& info = arch.layers[s];
        if (info.output.MapSize() <= 1)
            continue;
        const std::vector<float>& maps = mPrediction.activations[info.displayLayer];
        if (maps.size() != size_t(info.output.Size()))
            continue;
        ImGui::Text("%s: %d maps of %dx%d", StageTitle(arch, s).c_str(), info.output.maps, info.output.width,
                    info.output.height);
        const int gridCols = std::min(info.output.maps, MAX_COLUMNS);
        const std::string id = "##maps" + std::to_string(s);
        HeatmapGrid(id.c_str(), maps.data(), info.output.maps, info.output.height, info.output.width, gridCols,
                    cellWidth * float(gridCols), 0.0, std::max(1e-6f, MaxValue(maps)), ImPlotColormap_Viridis);
    }
}

void View::DrawParameterHistograms()
{
    if (!mSnapshot || mSnapshot->layers.empty())
    {
        ImGui::TextUnformatted("Waiting for training to start ...");
        return;
    }
    ImGui::Text("Distribution of each layer's parameters and of their last gradient (batch %zu).", mSnapshot->batch);

    const int rows = int(mSnapshot->layers.size());
    if (ImPlot::BeginSubplots("##histograms", rows, 2, ImVec2(-1.f, ImGui::GetContentRegionAvail().y),
                              ImPlotSubplotFlags_NoTitle | ImPlotSubplotFlags_NoLegend))
    {
        for (const Model::NetworkSnapshot::Layer& layer : mSnapshot->layers)
        {
            const std::string weightsTitle = layer.name + " weights";
            const PlotZoom weightsZoom(weightsTitle.c_str());
            if (ImPlot::BeginPlot(weightsTitle.c_str(), ImVec2(), ImPlotFlags_NoLegend))
            {
                ImPlot::SetupAxes(nullptr, nullptr, weightsZoom.Flags(), weightsZoom.Flags());
                ImPlot::PlotHistogram("weights", layer.weights.data(), int(layer.weights.size()), 40);
                weightsZoom.Track();
                ImPlot::EndPlot();
            }
            const std::string gradientTitle = layer.name + " gradients";
            const PlotZoom gradientZoom(gradientTitle.c_str());
            if (ImPlot::BeginPlot(gradientTitle.c_str(), ImVec2(), ImPlotFlags_NoLegend))
            {
                ImPlot::SetupAxes(nullptr, nullptr, gradientZoom.Flags(), gradientZoom.Flags());
                ImPlotSpec spec;
                spec.FillColor = ImVec4(1.f, 0.55f, 0.2f, 1.f);
                ImPlot::PlotHistogram("gradients", layer.gradients.data(), int(layer.gradients.size()), 40, 1.0,
                                      ImPlotRange(), spec);
                gradientZoom.Track();
                ImPlot::EndPlot();
            }
        }
        ImPlot::EndSubplots();
    }
}

// --- Evaluating the model ----------------------------------------------------

void View::DrawEvaluationWindow(const Model::Status& status)
{
    PlaceWindow(0.65f, 0.f, 1.f, 0.56f);
    if (ImGui::Begin("Evaluation"))
    {
        if (!mEvaluation)
        {
            ImGui::Text("Test-set evaluation appears here when training finishes (%s).", StateName(status.state));
        }
        else if (ImGui::BeginTabBar("##evaluation_tabs"))
        {
            if (ImGui::BeginTabItem("Confusion matrix"))
            {
                DrawConfusionMatrix(*mEvaluation);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Per class"))
            {
                DrawClassAccuracy(*mEvaluation);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Confidence"))
            {
                DrawConfidence(*mEvaluation);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Misclassified"))
            {
                DrawMisclassified(*mEvaluation);
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
}

void View::DrawConfusionMatrix(const Model::Evaluation& evaluation)
{
    ImGui::Checkbox("Hide the diagonal (color only the errors)", &mHideConfusionDiagonal);

    float cells[K * K];
    float maxCell = 1.f;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
        {
            const float v = (mHideConfusionDiagonal && i == j) ? 0.f : float(evaluation.confusion[i][j]);
            cells[i * K + j] = v;
            maxCell = std::max(maxCell, v);
        }

    // Row i (true label) is drawn at the top for i = 0.
    double yTicks[K];
    for (int i = 0; i < K; ++i)
        yTicks[i] = K - 0.5 - i;
    double xTicks[K];
    for (int j = 0; j < K; ++j)
        xTicks[j] = j + 0.5;

    const float scaleWidth = 70.f;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float side = std::max(150.f, std::min(avail.x - scaleWidth - ImGui::GetStyle().ItemSpacing.x, avail.y));

    ImPlot::PushColormap(ImPlotColormap_Viridis);
    if (ImPlot::BeginPlot("##confusion", ImVec2(side, side), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus |
                          ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText))
    {
        ImPlot::SetupAxes("predicted", "true label", ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoGridLines,
                          ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoGridLines);
        ImPlot::SetupAxesLimits(0.0, K, 0.0, K, ImPlotCond_Always);
        ImPlot::SetupAxisTicks(ImAxis_X1, xTicks, K, DIGIT_LABELS);
        ImPlot::SetupAxisTicks(ImAxis_Y1, yTicks, K, DIGIT_LABELS);
        ImPlot::PlotHeatmap("##cells", cells, K, K, 0.0, maxCell, nullptr, ImPlotPoint(0, 0), ImPlotPoint(K, K));

        // Always show the real counts, even when the diagonal is hidden from the colors.
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j)
            {
                const int count = evaluation.confusion[i][j];
                if (count == 0)
                    continue;
                char text[16];
                std::snprintf(text, sizeof(text), "%d", count);
                ImPlot::PlotText(text, xTicks[j], yTicks[i]);
            }
        ImPlot::EndPlot();
    }
    ImGui::SameLine();
    ImPlot::ColormapScale("##confusion_scale", 0.0, maxCell, ImVec2(scaleWidth, side), "%.0f");
    ImPlot::PopColormap();
}

void View::DrawClassAccuracy(const Model::Evaluation& evaluation)
{
    float percent[K];
    float lowest = 100.f;
    for (int i = 0; i < K; ++i)
    {
        percent[i] = evaluation.classAccuracy[i] * 100.f;
        lowest = std::min(lowest, percent[i]);
    }
    const int worst = int(std::min_element(percent, percent + K) - percent);
    ImGui::Text("Hardest digit: %d (%.2f%% correct).", worst, percent[worst]);

    if (ImPlot::BeginPlot("Test accuracy per digit", ImVec2(-1.f, ImGui::GetContentRegionAvail().y),
                          ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect))
    {
        ImPlot::SetupAxes("digit", "accuracy (%)", ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
        ImPlot::SetupAxesLimits(-0.5, 9.5, std::max(0.0, std::floor(lowest) - 2.0), 100.0, ImPlotCond_Always);
        ImPlot::SetupAxisTicks(ImAxis_X1, DIGIT_TICKS, K, DIGIT_LABELS);
        ImPlot::PlotBars("accuracy", percent, K, 0.7);
        for (int i = 0; i < K; ++i)
        {
            char text[16];
            std::snprintf(text, sizeof(text), "%.1f", percent[i]);
            ImPlot::PlotText(text, i, percent[i], ImVec2(0.f, -10.f));
        }
        ImPlot::EndPlot();
    }
}

void View::DrawConfidence(const Model::Evaluation& evaluation)
{
    auto mean = [](const std::vector<float>& v) {
        double sum = 0.0;
        for (float x : v)
            sum += x;
        return v.empty() ? 0.0 : sum / double(v.size());
    };
    ImGui::Text("Top predicted probability. Correct: %zu samples (mean %.3f), wrong: %zu samples (mean %.3f).",
                evaluation.confidenceCorrect.size(), mean(evaluation.confidenceCorrect),
                evaluation.confidenceWrong.size(), mean(evaluation.confidenceWrong));
    ImGui::TextDisabled("Both histograms are normalized (density), since there are far fewer errors.");

    const PlotZoom zoom("Confidence");
    if (ImPlot::BeginPlot("Confidence", ImVec2(-1.f, ImGui::GetContentRegionAvail().y), ImPlotFlags_NoMenus))
    {
        ImPlot::SetupAxes("top probability", "density", zoom.Flags(), zoom.Flags());
        ImPlot::SetupLegend(ImPlotLocation_NorthWest);
        ImPlotSpec spec;
        spec.Flags = ImPlotHistogramFlags_Density;
        spec.FillAlpha = 0.6f;
        spec.FillColor = ImVec4(0.3f, 0.8f, 0.4f, 1.f);
        ImPlot::PlotHistogram("correct", evaluation.confidenceCorrect.data(), int(evaluation.confidenceCorrect.size()),
                              25, 1.0, ImPlotRange(0.0, 1.0), spec);
        spec.FillColor = ImVec4(0.95f, 0.3f, 0.3f, 1.f);
        ImPlot::PlotHistogram("wrong", evaluation.confidenceWrong.data(), int(evaluation.confidenceWrong.size()),
                              25, 1.0, ImPlotRange(0.0, 1.0), spec);
        zoom.Track();
        ImPlot::EndPlot();
    }
}

void View::DrawMisclassified(const Model::Evaluation& evaluation)
{
    const int count = int(evaluation.misclassified.size());
    ImGui::Text("First %d of %zu misclassified test images. Title: true label > prediction (confidence).",
                count, evaluation.totalWrong);
    if (count == 0)
        return;

    std::vector<float> images(size_t(count) * N * N);
    std::vector<std::string> titles;
    titles.reserve(count);
    for (int k = 0; k < count; ++k)
    {
        const Model::Evaluation::Sample& sample = evaluation.misclassified[k];
        std::copy(&sample.image[0][0], &sample.image[0][0] + N * N, images.begin() + size_t(k) * N * N);
        char title[32];
        std::snprintf(title, sizeof(title), "%d>%d (%.0f%%)", sample.label, sample.predicted, sample.confidence * 100.f);
        titles.emplace_back(title);
    }

    ImGui::BeginChild("##misclassified_scroll");
    HeatmapGrid("##misclassified", images.data(), count, N, N, 6, ImGui::GetContentRegionAvail().x,
                0.0, 1.0, ImPlotColormap_Viridis, &titles);
    ImGui::EndChild();
}

// --- Data and embeddings -----------------------------------------------------

void View::DrawDataWindow(const Model::Status& status)
{
    PlaceWindow(0.65f, 0.56f, 1.f, 1.f);
    if (ImGui::Begin("Data"))
    {
        if (!mDatasetInfo)
        {
            ImGui::Text("Waiting for the data to load (%s).", StateName(status.state));
        }
        else if (ImGui::BeginTabBar("##data_tabs"))
        {
            if (ImGui::BeginTabItem("Embeddings"))
            {
                DrawEmbeddings(*mDatasetInfo);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Dataset"))
            {
                DrawDatasetOverview(*mDatasetInfo);
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
}

void View::DrawDatasetOverview(const Model::DatasetInfo& info)
{
    using Split = Model::DatasetInfo::Split;
    static const char* const splitNames[Split::SPLIT_COUNT] = { "train", "validation", "test" };

    ImGui::Checkbox("Show as % of each split", &mNormalizeClassCounts);

    // PlotBarGroups layout: values[split * K + digit].
    float values[Split::SPLIT_COUNT * K];
    for (int s = 0; s < Split::SPLIT_COUNT; ++s)
    {
        int total = 0;
        for (int d = 0; d < K; ++d)
            total += info.classCounts[s][d];
        for (int d = 0; d < K; ++d)
        {
            const float count = float(info.classCounts[s][d]);
            values[s * K + d] = mNormalizeClassCounts ? (total > 0 ? 100.f * count / float(total) : 0.f) : count;
        }
    }

    const float availHeight = ImGui::GetContentRegionAvail().y;
    const PlotZoom zoom("Images per digit");
    if (ImPlot::BeginPlot("Images per digit", ImVec2(-1.f, availHeight * 0.45f), ImPlotFlags_NoMenus))
    {
        ImPlot::SetupAxes(nullptr, mNormalizeClassCounts ? "% of split" : "images", zoom.Flags(), zoom.Flags());
        ImPlot::SetupAxisTicks(ImAxis_X1, DIGIT_TICKS, K, DIGIT_LABELS);
        ImPlot::SetupLegend(ImPlotLocation_North, ImPlotLegendFlags_Horizontal | ImPlotLegendFlags_Outside);
        ImPlot::PlotBarGroups(splitNames, values, Split::SPLIT_COUNT, K, 0.8);
        zoom.Track();
        ImPlot::EndPlot();
    }

    ImGui::TextUnformatted("Average training image of each digit:");
    // 5 x 2 grid of square images with a title line each: fit it in the remaining space.
    const float titleHeight = ImGui::GetTextLineHeightWithSpacing();
    const float fitHeight = (ImGui::GetContentRegionAvail().y - 2.f * titleHeight - 4.f) / 2.f * 5.f;
    const float width = std::max(100.f, std::min(ImGui::GetContentRegionAvail().x, fitHeight));
    std::vector<std::string> titles(DIGIT_LABELS, DIGIT_LABELS + K);
    HeatmapGrid("##mean_images", info.meanImages.data(), K, N, N, 5, width, 0.0, 1.0, ImPlotColormap_Viridis, &titles);
}

void View::DrawEmbeddings(const Model::DatasetInfo& info)
{
    ImGui::TextWrapped("2-D PCA of %zu held-out validation images, colored by digit. The network "
                       "representations are recomputed during training; drag the slider to replay it.",
                       info.embeddingLabels.size());

    ImGui::RadioButton("Raw pixels (784)", &mEmbeddingSource, 0);
    ImGui::SameLine();
    std::string featureLabel = "Features";
    if (mArchitecture)
    {
        const Model::Architecture& arch = *mArchitecture;
        featureLabel = StageName(arch, arch.featureLayer) + " features (" +
                       std::to_string(arch.layers[arch.featureLayer].output.Size()) + ")";
    }
    ImGui::RadioButton(featureLabel.c_str(), &mEmbeddingSource, 1);
    ImGui::SameLine();
    ImGui::RadioButton("Logits (10)", &mEmbeddingSource, 2);

    const Model::Projection* frame = nullptr;
    if (mEmbeddingSource == 0)
    {
        frame = &info.pixelEmbedding;
    }
    else if (!mEmbeddings.empty())
    {
        const int last = int(mEmbeddings.size()) - 1;
        if (mFollowTraining)
            mEmbeddingFrame = last;
        mEmbeddingFrame = std::clamp(mEmbeddingFrame, 0, last);

        ImGui::SameLine();
        ImGui::Checkbox("Follow training", &mFollowTraining);
        char label[48];
        std::snprintf(label, sizeof(label), "batch %zu", mEmbeddings[mEmbeddingFrame].batch);
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::SliderInt("##frame", &mEmbeddingFrame, 0, last, label))
            mFollowTraining = (mEmbeddingFrame == last);
        const Model::EmbeddingFrame& current = mEmbeddings[mEmbeddingFrame];
        frame = mEmbeddingSource == 1 ? &current.features : &current.logits;
    }

    if (frame == nullptr || frame->x.size() != info.embeddingLabels.size())
    {
        ImGui::TextUnformatted("The first projection appears after the first training batch.");
        return;
    }
    ImGui::Text("Variance explained: PC1 %.1f%%, PC2 %.1f%%", frame->explained[0] * 100.f, frame->explained[1] * 100.f);

    const PlotZoom zoom("##embedding");
    if (ImPlot::BeginPlot("##embedding", ImVec2(-1.f, ImGui::GetContentRegionAvail().y),
                          ImPlotFlags_NoMenus | ImPlotFlags_NoTitle))
    {
        ImPlot::SetupAxes("PC1", "PC2", zoom.Flags(), zoom.Flags());
        ImPlot::SetupLegend(ImPlotLocation_East, ImPlotLegendFlags_Outside);
        ImPlot::PushColormap(ImPlotColormap_Deep);   // 10 qualitative colors, one per digit.
        for (int d = 0; d < K; ++d)
        {
            const int first = info.embeddingClassOffsets[d];
            const int count = info.embeddingClassOffsets[d + 1] - first;
            ImPlotSpec spec;
            spec.Marker = ImPlotMarker_Circle;
            spec.MarkerSize = 2.5f;
            spec.FillAlpha = 0.8f;
            ImPlot::PlotScatter(DIGIT_LABELS[d], frame->x.data() + first, frame->y.data() + first, count, spec);
        }
        ImPlot::PopColormap();
        zoom.Track();
        ImPlot::EndPlot();
    }
}
