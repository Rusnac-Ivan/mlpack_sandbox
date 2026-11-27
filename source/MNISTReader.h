#ifndef _MNIST_READER_H_
#define _MNIST_READER_H_

#include <armadillo>
#include <string>

/*!
 * Reads the MNIST IDX files (http://yann.lecun.com/exdb/mnist/).
 *
 * Each image becomes one column of `data` (row-major pixel order, values
 * scaled to [0, 1]); `labels` is a 1 x N row with the digit 0..9, which is the
 * 0-based class index mlpack 4 expects.
 */
class MNISTReader
{
public:
    //! Returns false and fills `error` if the files are missing or malformed.
    static bool Load(const std::string& labelsFileName,
                     const std::string& imagesFileName,
                     arma::mat& labels,
                     arma::mat& data,
                     std::string& error);
};

#endif
