#include <mlpack_sandbox-version.h>

#include <iostream>
#include <string>

#include "Core/Application.h"

int main(int argc, char* argv[])
{
    std::cout << MLPACK_SANDBOX_NAME_VERSION << " - " << MLPACK_SANDBOX_PROJECT_DESCRIPTION << std::endl;

    // Arguments (any order): the directory containing training/ and testing/ MNIST
    // files, and --rnn to train the recurrent (LSTM) network instead of the CNN.
    std::string dataPath = MLPACK_SANDBOX_MNIST_DATA_PATH;
    Model::NetworkType type = Model::NetworkType::FeedForward;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--rnn")
            type = Model::NetworkType::Recurrent;
        else
            dataPath = arg;
    }

    Application app(dataPath, type);
    return app.Run(1700, 960, type == Model::NetworkType::Recurrent ? "mlpack sandbox - MNIST LSTM"
                                                                     : "mlpack sandbox - MNIST CNN");
}
