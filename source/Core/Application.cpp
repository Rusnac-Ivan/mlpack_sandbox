#include "Application.h"

Application::Application(std::string mnistDataPath, Model::NetworkType networkType)
    : mModel(std::move(mnistDataPath), networkType)
{
}

int Application::Run(unsigned int width, unsigned int height, const char* title)
{
    if (!mView.Create(width, height, title))
        return 1;

    mModel.StartTraining();
    while (mView.WindowIsOpen())
        mView.OnUpdate(mModel);

    // Stop the training thread before the window and GL context go away.
    mModel.Shutdown();
    mView.Destroy();
    return 0;
}
