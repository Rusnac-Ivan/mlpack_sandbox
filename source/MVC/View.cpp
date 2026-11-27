#include "View.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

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
    const ImPlotAxisFlags autoFit = ImPlotAxisFlags_AutoFit;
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
        ImPlot::EndPlot();
    }

    if (ImPlot::BeginPlot("Gradient norm"))
    {
        ImPlot::SetupAxes(nullptr, "||gradient||", autoFit, autoFit);
        ImPlot::PlotLine("gradient norm", mHistory.gradientNorm.data(), int(mHistory.gradientNorm.size()));
        ImPlot::EndPlot();
    }

    if (ImPlot::BeginPlot("Learning rate"))
    {
        ImPlot::SetupAxes("batch", "rate", autoFit, autoFit);
        ImPlot::SetupAxisFormat(ImAxis_Y1, "%.1e");
        ImPlot::PlotLine("learning rate", mHistory.learningRate.data(), int(mHistory.learningRate.size()));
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

void View::DrawFilters()
{
    if (!mSnapshot || mSnapshot->filters.empty())
    {
        ImGui::TextUnformatted("Waiting for training to start ...");
        return;
    }
    const std::vector<float>& filters = mSnapshot->filters;
    const float range = std::max(1e-6f, MaxAbs(filters.data(), filters.size()));
    ImGui::Text("First conv layer kernels (5x5) at batch %zu. Red = negative, blue = positive.", mSnapshot->batch);

    // 3 x 2 grid of square kernels, as large as the window allows.
    constexpr int GRID_COLS = 3, GRID_ROWS = (Model::CONV1_MAPS + GRID_COLS - 1) / GRID_COLS;
    const float scaleWidth = 80.f;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float cell = std::max(20.f, std::min((avail.x - scaleWidth - ImGui::GetStyle().ItemSpacing.x) / GRID_COLS,
                                               avail.y / GRID_ROWS));
    HeatmapGrid("##filters", filters.data(), Model::CONV1_MAPS, Model::FILTER_SIZE, Model::FILTER_SIZE,
                GRID_COLS, cell * GRID_COLS, -range, range, ImPlotColormap_RdBu);
    ImGui::SameLine();
    ImPlot::ColormapScale("##filter_scale", -range, range, ImVec2(scaleWidth, cell * GRID_ROWS), "%.2f", 0, ImPlotColormap_RdBu);
}

void View::DrawFeatureMaps()
{
    if (mPrediction.conv1Maps.empty() || mPrediction.conv2Maps.empty())
    {
        ImGui::TextUnformatted("Draw a digit in the Digit window to see the activations it produces.");
        return;
    }
    const float width = ImGui::GetContentRegionAvail().x;

    ImGui::Text("conv1 + LeakyReLU: %d maps of %dx%d", Model::CONV1_MAPS, Model::CONV1_SIZE, Model::CONV1_SIZE);
    HeatmapGrid("##conv1_maps", mPrediction.conv1Maps.data(), Model::CONV1_MAPS, Model::CONV1_SIZE, Model::CONV1_SIZE,
                Model::CONV1_MAPS, width, 0.0, std::max(1e-6f, MaxValue(mPrediction.conv1Maps)), ImPlotColormap_Viridis);

    ImGui::Text("conv2 + LeakyReLU: %d maps of %dx%d", Model::CONV2_MAPS, Model::CONV2_SIZE, Model::CONV2_SIZE);
    HeatmapGrid("##conv2_maps", mPrediction.conv2Maps.data(), Model::CONV2_MAPS, Model::CONV2_SIZE, Model::CONV2_SIZE,
                8, width, 0.0, std::max(1e-6f, MaxValue(mPrediction.conv2Maps)), ImPlotColormap_Viridis);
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
        const ImPlotAxisFlags autoFit = ImPlotAxisFlags_AutoFit;
        for (const Model::NetworkSnapshot::Layer& layer : mSnapshot->layers)
        {
            const std::string weightsTitle = layer.name + " weights";
            if (ImPlot::BeginPlot(weightsTitle.c_str(), ImVec2(), ImPlotFlags_NoLegend))
            {
                ImPlot::SetupAxes(nullptr, nullptr, autoFit, autoFit);
                ImPlot::PlotHistogram("weights", layer.weights.data(), int(layer.weights.size()), 40);
                ImPlot::EndPlot();
            }
            const std::string gradientTitle = layer.name + " gradients";
            if (ImPlot::BeginPlot(gradientTitle.c_str(), ImVec2(), ImPlotFlags_NoLegend))
            {
                ImPlot::SetupAxes(nullptr, nullptr, autoFit, autoFit);
                ImPlotSpec spec;
                spec.FillColor = ImVec4(1.f, 0.55f, 0.2f, 1.f);
                ImPlot::PlotHistogram("gradients", layer.gradients.data(), int(layer.gradients.size()), 40, 1.0,
                                      ImPlotRange(), spec);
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

    if (ImPlot::BeginPlot("Confidence", ImVec2(-1.f, ImGui::GetContentRegionAvail().y),
                          ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect))
    {
        ImPlot::SetupAxes("top probability", "density", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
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
    if (ImPlot::BeginPlot("Images per digit", ImVec2(-1.f, availHeight * 0.45f),
                          ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect))
    {
        ImPlot::SetupAxes(nullptr, mNormalizeClassCounts ? "% of split" : "images",
                          ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisTicks(ImAxis_X1, DIGIT_TICKS, K, DIGIT_LABELS);
        ImPlot::SetupLegend(ImPlotLocation_North, ImPlotLegendFlags_Horizontal | ImPlotLegendFlags_Outside);
        ImPlot::PlotBarGroups(splitNames, values, Split::SPLIT_COUNT, K, 0.8);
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
    ImGui::RadioButton("Pool2 features (256)", &mEmbeddingSource, 1);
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

    if (ImPlot::BeginPlot("##embedding", ImVec2(-1.f, ImGui::GetContentRegionAvail().y),
                          ImPlotFlags_NoMenus | ImPlotFlags_NoTitle))
    {
        ImPlot::SetupAxes("PC1", "PC2", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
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
        ImPlot::EndPlot();
    }
}
