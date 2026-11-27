#include "MNISTReader.h"

#include <cstdint>
#include <fstream>
#include <vector>

namespace
{
    constexpr uint32_t LABELS_MAGIC = 0x00000801; // 2049
    constexpr uint32_t IMAGES_MAGIC = 0x00000803; // 2051

    // IDX headers are stored as big-endian 32-bit integers.
    bool ReadBigEndianU32(std::ifstream& in, uint32_t& value)
    {
        unsigned char bytes[4];
        if (!in.read(reinterpret_cast<char*>(bytes), sizeof(bytes)))
            return false;
        value = (uint32_t(bytes[0]) << 24) | (uint32_t(bytes[1]) << 16) |
                (uint32_t(bytes[2]) << 8) | uint32_t(bytes[3]);
        return true;
    }
}

bool MNISTReader::Load(const std::string& labelsFileName,
                       const std::string& imagesFileName,
                       arma::mat& labels,
                       arma::mat& data,
                       std::string& error)
{
    std::ifstream labelsFile(labelsFileName, std::ios_base::binary);
    if (!labelsFile)
    {
        error = "Could not open labels file: " + labelsFileName;
        return false;
    }
    std::ifstream imagesFile(imagesFileName, std::ios_base::binary);
    if (!imagesFile)
    {
        error = "Could not open images file: " + imagesFileName;
        return false;
    }

    uint32_t labelsMagic = 0, labelsCount = 0;
    if (!ReadBigEndianU32(labelsFile, labelsMagic) || !ReadBigEndianU32(labelsFile, labelsCount) ||
        labelsMagic != LABELS_MAGIC)
    {
        error = "Not a valid MNIST labels file: " + labelsFileName;
        return false;
    }

    uint32_t imagesMagic = 0, imagesCount = 0, rows = 0, cols = 0;
    if (!ReadBigEndianU32(imagesFile, imagesMagic) || !ReadBigEndianU32(imagesFile, imagesCount) ||
        !ReadBigEndianU32(imagesFile, rows) || !ReadBigEndianU32(imagesFile, cols) ||
        imagesMagic != IMAGES_MAGIC || rows == 0 || cols == 0)
    {
        error = "Not a valid MNIST images file: " + imagesFileName;
        return false;
    }

    if (labelsCount != imagesCount)
    {
        error = "Mismatch between image count (" + std::to_string(imagesCount) +
                ") and label count (" + std::to_string(labelsCount) + ")";
        return false;
    }

    const size_t pixels = size_t(rows) * cols;

    std::vector<unsigned char> labelBytes(labelsCount);
    std::vector<unsigned char> imageBytes(pixels * imagesCount);
    if (!labelsFile.read(reinterpret_cast<char*>(labelBytes.data()), labelBytes.size()) ||
        !imagesFile.read(reinterpret_cast<char*>(imageBytes.data()), imageBytes.size()))
    {
        error = "MNIST files are truncated: " + labelsFileName + ", " + imagesFileName;
        return false;
    }

    labels.set_size(1, labelsCount);
    data.set_size(pixels, imagesCount);
    for (size_t i = 0; i < labelsCount; ++i)
    {
        if (labelBytes[i] > 9)
        {
            error = "Invalid label " + std::to_string(labelBytes[i]) + " in " + labelsFileName;
            return false;
        }
        labels(0, i) = labelBytes[i];

        const unsigned char* image = imageBytes.data() + i * pixels;
        double* column = data.colptr(i);
        for (size_t p = 0; p < pixels; ++p)
            column[p] = image[p] / 255.0;
    }

    return true;
}
