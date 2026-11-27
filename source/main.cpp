#include <mlpack_sandbox-version.h>

#include <iostream>
#include <string>

#include "Core/Application.h"

int main(int argc, char* argv[])
{
    std::cout << MLPACK_SANDBOX_NAME_VERSION << " - " << MLPACK_SANDBOX_PROJECT_DESCRIPTION << std::endl;

    // Optional first argument: directory containing training/ and testing/ MNIST files.
    const std::string dataPath = argc > 1 ? argv[1] : MLPACK_SANDBOX_MNIST_DATA_PATH;

    Application app(dataPath);
    return app.Run(1280, 720, "mlpack sandbox - MNIST CNN");
}
