#ifndef _APPLICATION_H_
#define _APPLICATION_H_

#include <string>

#include "MVC/Model.h"
#include "MVC/View.h"

class Application
{
public:
    Application(std::string mnistDataPath, Model::NetworkType networkType);

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    //! Open the window, train in the background and run the UI loop. Returns the exit code.
    int Run(unsigned int width, unsigned int height, const char* title);

private:
    Model mModel;
    View mView;
};

#endif // !_APPLICATION_H_
