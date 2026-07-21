#include "GFDF.h"
#include <iostream>
#include <algorithm>

// GFDF Class Implementation
GFDF::GFDF(int r, double eps, int w, double ratio)
    : r_(r), eps_(eps), w_(w), ratio_(ratio) {
}

cv::Mat GFDF::boxFilter(const cv::Mat& src, int radius) {
    cv::Mat integral;
    cv::integral(src, integral, CV_64F);

    int rows = src.rows;
    int cols = src.cols;
    cv::Mat result = cv::Mat::zeros(rows, cols, CV_64F);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int y1 = std::max(0, i - radius);
            int y2 = std::min(rows - 1, i + radius);
            int x1 = std::max(0, j - radius);
            int x2 = std::min(cols - 1, j + radius);

            double sum = integral.at<double>(y2 + 1, x2 + 1);
            if (y1 > 0) sum -= integral.at<double>(y1, x2 + 1);
            if (x1 > 0) sum -= integral.at<double>(y2 + 1, x1);
            if (y1 > 0 && x1 > 0) sum += integral.at<double>(y1, x1);

            result.at<double>(i, j) = sum;
        }
    }

    return result;
}

cv::Mat GFDF::guidedFilter(const cv::Mat& guide, const cv::Mat& input, int radius, double eps) {
    cv::Mat I, p;
    guide.convertTo(I, CV_64F);
    input.convertTo(p, CV_64F);

    cv::Mat ones = cv::Mat::ones(I.size(), CV_64F);
    cv::Mat N = boxFilter(ones, radius);

    cv::Mat mean_I = boxFilter(I, radius);
    cv::divide(mean_I, N, mean_I);

    cv::Mat mean_p = boxFilter(p, radius);
    cv::divide(mean_p, N, mean_p);

    cv::Mat mean_Ip = boxFilter(I.mul(p), radius);
    cv::divide(mean_Ip, N, mean_Ip);

    cv::Mat cov_Ip = mean_Ip - mean_I.mul(mean_p);

    cv::Mat mean_II = boxFilter(I.mul(I), radius);
    cv::divide(mean_II, N, mean_II);
    cv::Mat var_I = mean_II - mean_I.mul(mean_I);

    cv::Mat a, b;
    cv::divide(cov_Ip, var_I + eps, a);
    b = mean_p - a.mul(mean_I);

    cv::Mat mean_a = boxFilter(a, radius);
    cv::divide(mean_a, N, mean_a);

    cv::Mat mean_b = boxFilter(b, radius);
    cv::divide(mean_b, N, mean_b);

    cv::Mat result = mean_a.mul(I) + mean_b;
    return result;
}

cv::Mat GFDF::morphologyAreaOpen(const cv::Mat& binary, int area) {
    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);

    cv::Mat result = cv::Mat::zeros(binary.size(), CV_8UC1);

    for (int i = 1; i < num_labels; i++) {
        int component_area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (component_area >= area) {
            cv::Mat mask = (labels == i);
            result.setTo(255, mask);
        }
    }

    return result;
}

cv::Mat GFDF::calculateFocusMeasure(const cv::Mat& gray) {
    cv::Mat gray_f;
    gray.convertTo(gray_f, CV_64F);

    cv::Mat kernel = cv::Mat::ones(w_, w_, CV_64F) / (w_ * w_);

    cv::Mat average;
    cv::filter2D(gray_f, average, CV_64F, kernel, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);

    cv::Mat focus_measure;
    cv::absdiff(gray_f, average, focus_measure);

    return focus_measure;
}

cv::Mat GFDF::fusionImages(const cv::Mat& imgA, const cv::Mat& imgB) {
    if (imgA.size() != imgB.size()) {
        throw std::runtime_error("Image sizes do not match");
    }

    cv::Mat A, B;
    imgA.convertTo(A, CV_32F, 1.0 / 255.0);
    imgB.convertTo(B, CV_32F, 1.0 / 255.0);

    cv::Mat A_gray, B_gray;
    if (A.channels() > 1) {
        cv::cvtColor(A, A_gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(B, B_gray, cv::COLOR_BGR2GRAY);
    }
    else {
        A_gray = A.clone();
        B_gray = B.clone();
    }

    // Convert to CV_64F for processing
    A_gray.convertTo(A_gray, CV_64F);
    B_gray.convertTo(B_gray, CV_64F);
    A.convertTo(A, CV_64F);
    B.convertTo(B, CV_64F);

    cv::Mat smA = calculateFocusMeasure(A_gray);
    cv::Mat smB = calculateFocusMeasure(B_gray);

    cv::Mat gsmA = guidedFilter(A_gray, smA, r_, eps_);
    cv::Mat gsmB = guidedFilter(B_gray, smB, r_, eps_);

    cv::Mat wmap;
    cv::compare(gsmA, gsmB, wmap, cv::CMP_GT);
    wmap.convertTo(wmap, CV_64F, 1.0 / 255.0);

    int area_threshold = static_cast<int>(std::ceil(ratio_ * A_gray.rows * A_gray.cols));

    cv::Mat wmap_uint8;
    wmap.convertTo(wmap_uint8, CV_8UC1, 255);

    cv::Mat tempMap1 = morphologyAreaOpen(wmap_uint8, area_threshold);
    cv::Mat tempMap2;
    cv::bitwise_not(tempMap1, tempMap2);
    cv::Mat tempMap3 = morphologyAreaOpen(tempMap2, area_threshold);
    cv::bitwise_not(tempMap3, wmap_uint8);

    wmap_uint8.convertTo(wmap, CV_64F, 1.0 / 255.0);
    initial_wmap_ = wmap.clone();

    cv::Mat mmap = wmap.mul(A_gray) + (1.0 - wmap).mul(B_gray);

    cv::Mat gmap = guidedFilter(mmap, wmap, r_, eps_);
    final_gmap_ = gmap.clone();

    cv::Mat result;
    if (A.channels() > 1) {
        std::vector<cv::Mat> gmap_channels(3);
        gmap_channels[0] = gmap;
        gmap_channels[1] = gmap;
        gmap_channels[2] = gmap;
        cv::Mat gmap_3ch;
        cv::merge(gmap_channels, gmap_3ch);

        result = A.mul(gmap_3ch) + B.mul(1.0 - gmap_3ch);
    }
    else {
        result = A.mul(gmap) + B.mul(1.0 - gmap);
    }

    cv::Mat final_result;
    result.convertTo(final_result, imgA.type(), 255.0);

    return final_result;
}

// MultiGFDF Class Implementation - COMPLETELY FIXED VERSION
MultiGFDF::MultiGFDF(int r, double eps, int w, double ratio)
    : r_(r), eps_(eps), w_(w), ratio_(ratio) {
}

cv::Mat MultiGFDF::boxFilter(const cv::Mat& src, int radius) {
    cv::Mat integral;
    cv::integral(src, integral, CV_64F);

    int rows = src.rows;
    int cols = src.cols;
    cv::Mat result = cv::Mat::zeros(rows, cols, CV_64F);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int y1 = std::max(0, i - radius);
            int y2 = std::min(rows - 1, i + radius);
            int x1 = std::max(0, j - radius);
            int x2 = std::min(cols - 1, j + radius);

            double sum = integral.at<double>(y2 + 1, x2 + 1);
            if (y1 > 0) sum -= integral.at<double>(y1, x2 + 1);
            if (x1 > 0) sum -= integral.at<double>(y2 + 1, x1);
            if (y1 > 0 && x1 > 0) sum += integral.at<double>(y1, x1);

            result.at<double>(i, j) = sum;
        }
    }

    return result;
}

cv::Mat MultiGFDF::guidedFilter(const cv::Mat& guide, const cv::Mat& input, int radius, double eps) {
    cv::Mat I, p;
    guide.convertTo(I, CV_64F);
    input.convertTo(p, CV_64F);

    cv::Mat ones = cv::Mat::ones(I.size(), CV_64F);
    cv::Mat N = boxFilter(ones, radius);

    cv::Mat mean_I = boxFilter(I, radius);
    cv::divide(mean_I, N, mean_I);

    cv::Mat mean_p = boxFilter(p, radius);
    cv::divide(mean_p, N, mean_p);

    cv::Mat mean_Ip = boxFilter(I.mul(p), radius);
    cv::divide(mean_Ip, N, mean_Ip);

    cv::Mat cov_Ip = mean_Ip - mean_I.mul(mean_p);

    cv::Mat mean_II = boxFilter(I.mul(I), radius);
    cv::divide(mean_II, N, mean_II);
    cv::Mat var_I = mean_II - mean_I.mul(mean_I);

    cv::Mat a, b;
    cv::divide(cov_Ip, var_I + eps, a);
    b = mean_p - a.mul(mean_I);

    cv::Mat mean_a = boxFilter(a, radius);
    cv::divide(mean_a, N, mean_a);

    cv::Mat mean_b = boxFilter(b, radius);
    cv::divide(mean_b, N, mean_b);

    cv::Mat result = mean_a.mul(I) + mean_b;
    return result;
}

cv::Mat MultiGFDF::morphologyAreaOpen(const cv::Mat& binary, int area) {
    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);

    cv::Mat result = cv::Mat::zeros(binary.size(), CV_8UC1);

    for (int i = 1; i < num_labels; i++) {
        int component_area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (component_area >= area) {
            cv::Mat mask = (labels == i);
            result.setTo(255, mask);
        }
    }

    return result;
}

cv::Mat MultiGFDF::calculateFocusMeasure(const cv::Mat& gray) {
    cv::Mat gray_f;
    gray.convertTo(gray_f, CV_64F);

    cv::Mat kernel = cv::Mat::ones(w_, w_, CV_64F) / (w_ * w_);

    cv::Mat average;
    cv::filter2D(gray_f, average, CV_64F, kernel, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);

    cv::Mat focus_measure;
    cv::absdiff(gray_f, average, focus_measure);

    return focus_measure;
}

std::vector<cv::Mat> MultiGFDF::calculateAllFocusMeasures(const std::vector<cv::Mat>& grayImages) {
    std::vector<cv::Mat> focusMeasures;

    for (const auto& gray : grayImages) {
        cv::Mat focusMeasure = calculateFocusMeasure(gray);
        cv::Mat guidedFocus = guidedFilter(gray, focusMeasure, r_, eps_);
        focusMeasures.push_back(guidedFocus);
    }

    return focusMeasures;
}

std::vector<cv::Mat> MultiGFDF::generateMultiWeightMaps(const std::vector<cv::Mat>& focusMeasures) {
    int numImages = focusMeasures.size();
    int rows = focusMeasures[0].rows;
    int cols = focusMeasures[0].cols;

    std::vector<cv::Mat> weightMaps(numImages);

    // Initialize all weight maps to zero
    for (int i = 0; i < numImages; i++) {
        weightMaps[i] = cv::Mat::zeros(rows, cols, CV_64F);
    }

    // For each pixel, find the image with maximum focus measure
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double maxFocus = -1;
            int maxIndex = 0;

            // Find the image with maximum focus at this pixel
            for (int k = 0; k < numImages; k++) {
                double focus = focusMeasures[k].at<double>(i, j);
                if (focus > maxFocus) {
                    maxFocus = focus;
                    maxIndex = k;
                }
            }

            // Assign weight to the best image
            weightMaps[maxIndex].at<double>(i, j) = 1.0;
        }
    }

    // Apply morphological operations to each weight map
    int areaThreshold = static_cast<int>(std::ceil(ratio_ * rows * cols));

    for (auto& weightMap : weightMaps) {
        cv::Mat weightUint8;
        weightMap.convertTo(weightUint8, CV_8UC1, 255);

        cv::Mat tempMap1 = morphologyAreaOpen(weightUint8, areaThreshold);
        cv::Mat tempMap2;
        cv::bitwise_not(tempMap1, tempMap2);
        cv::Mat tempMap3 = morphologyAreaOpen(tempMap2, areaThreshold);
        cv::bitwise_not(tempMap3, weightUint8);

        weightUint8.convertTo(weightMap, CV_64F, 1.0 / 255.0);
    }

    // Ensure every pixel has at least one non-zero weight
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double totalWeight = 0.0;
            for (int k = 0; k < numImages; k++) {
                totalWeight += weightMaps[k].at<double>(i, j);
            }

            // If no image has weight at this pixel, assign to first image
            if (totalWeight < 1e-10) {
                weightMaps[0].at<double>(i, j) = 1.0;
            }
        }
    }

    return weightMaps;
}

cv::Mat MultiGFDF::optimizeWeightMaps(const std::vector<cv::Mat>& images,
    const std::vector<cv::Mat>& weightMaps) {
    int numImages = images.size();
    int rows = images[0].rows;
    int cols = images[0].cols;
    int channels = images[0].channels();

    // Verify all images have the same dimensions
    for (int i = 1; i < numImages; i++) {
        if (images[i].rows != rows || images[i].cols != cols || images[i].channels() != channels) {
            throw std::runtime_error("All input images must have the same dimensions and channels");
        }
    }

    // Create intermediate fusion image for guided filtering (grayscale, CV_64F)
    cv::Mat intermediateFusion = cv::Mat::zeros(rows, cols, CV_64F);

    for (int i = 0; i < numImages; i++) {
        cv::Mat grayImage;

        // Convert image to CV_32F first, then to grayscale if needed, then to CV_64F
        cv::Mat temp32f;
        images[i].convertTo(temp32f, CV_32F);

        if (temp32f.channels() > 1) {
            cv::cvtColor(temp32f, grayImage, cv::COLOR_BGR2GRAY);
        }
        else {
            grayImage = temp32f.clone();
        }

        grayImage.convertTo(grayImage, CV_64F);

        // Add weighted contribution
        intermediateFusion += weightMaps[i].mul(grayImage);
    }

    // Apply guided filter to optimize each weight map
    std::vector<cv::Mat> optimizedWeights(numImages);

    for (int i = 0; i < numImages; i++) {
        optimizedWeights[i] = guidedFilter(intermediateFusion, weightMaps[i], r_, eps_);

        // Ensure weights are in valid range [0, 1]
        cv::Mat mask_negative = optimizedWeights[i] < 0;
        optimizedWeights[i].setTo(0, mask_negative);

        cv::Mat mask_positive = optimizedWeights[i] > 1;
        optimizedWeights[i].setTo(1, mask_positive);
    }

    // Normalize weights to sum to 1 at each pixel
    cv::Mat weightSum = cv::Mat::zeros(rows, cols, CV_64F);
    for (const auto& weight : optimizedWeights) {
        weightSum += weight;
    }

    // Check for and fix zero weight sums
    for (int i = 0; i < weightSum.rows; i++) {
        for (int j = 0; j < weightSum.cols; j++) {
            if (weightSum.at<double>(i, j) < 1e-10) {
                weightSum.at<double>(i, j) = 1.0;
                optimizedWeights[0].at<double>(i, j) = 1.0;
                for (int k = 1; k < numImages; k++) {
                    optimizedWeights[k].at<double>(i, j) = 0.0;
                }
            }
        }
    }

    // Normalize all weights
    for (auto& weight : optimizedWeights) {
        cv::divide(weight, weightSum, weight);
    }

    weight_maps_ = optimizedWeights;

    // Generate final fusion result with proper size and type
    cv::Mat result = cv::Mat::zeros(rows, cols, CV_64F);
    if (channels > 1) {
        result = cv::Mat::zeros(rows, cols, CV_MAKETYPE(CV_64F, channels));
    }

    for (int i = 0; i < numImages; i++) {
        cv::Mat imageDouble;
        images[i].convertTo(imageDouble, CV_64F);

        cv::Mat weightedImage;
        if (channels > 1) {
            // For color images, replicate weight to all channels
            std::vector<cv::Mat> weightChannels(channels, optimizedWeights[i]);
            cv::Mat weight_multichannel;
            cv::merge(weightChannels, weight_multichannel);

            // Ensure dimensions match before multiplication
            if (weight_multichannel.size() != imageDouble.size() ||
                weight_multichannel.channels() != imageDouble.channels()) {
                std::cout << "Size mismatch: weight " << weight_multichannel.size()
                    << " vs image " << imageDouble.size() << std::endl;
                throw std::runtime_error("Weight and image dimension mismatch");
            }

            weightedImage = imageDouble.mul(weight_multichannel);
        }
        else {
            // For grayscale images
            if (optimizedWeights[i].size() != imageDouble.size()) {
                std::cout << "Size mismatch: weight " << optimizedWeights[i].size()
                    << " vs image " << imageDouble.size() << std::endl;
                throw std::runtime_error("Weight and image dimension mismatch");
            }

            weightedImage = imageDouble.mul(optimizedWeights[i]);
        }

        result += weightedImage;
    }

    return result;
}

cv::Mat MultiGFDF::fusionMultipleImages(const std::vector<cv::Mat>& images) {
    if (images.size() < 2) {
        throw std::runtime_error("At least two images are required for fusion");
    }

    // Verify all images have the same size and channels
    cv::Size refSize = images[0].size();
    int refChannels = images[0].channels();

    for (size_t i = 1; i < images.size(); i++) {
        if (images[i].size() != refSize || images[i].channels() != refChannels) {
            std::cout << "Image " << i << ": " << images[i].size()
                << " channels=" << images[i].channels() << std::endl;
            std::cout << "Reference: " << refSize
                << " channels=" << refChannels << std::endl;
            throw std::runtime_error("All images must have the same dimensions and channels");
        }
    }

    // For two images, use the original GFDF algorithm
    if (images.size() == 2) {
        GFDF originalGFDF(r_, eps_, w_, ratio_);
        return originalGFDF.fusionImages(images[0], images[1]);
    }

    std::cout << "Processing " << images.size() << " images for fusion" << std::endl;
    std::cout << "Image dimensions: " << refSize << " channels=" << refChannels << std::endl;

    // Prepare normalized images and grayscale versions
    std::vector<cv::Mat> normalizedImages;
    std::vector<cv::Mat> grayImages;

    for (size_t idx = 0; idx < images.size(); idx++) {
        const auto& img = images[idx];

        // Normalize to [0,1] range as CV_32F
        cv::Mat normalized;
        img.convertTo(normalized, CV_32F, 1.0 / 255.0);
        normalizedImages.push_back(normalized);

        // Convert to grayscale using CV_32F, then convert to CV_64F for processing
        cv::Mat gray;
        if (normalized.channels() > 1) {
            cv::cvtColor(normalized, gray, cv::COLOR_BGR2GRAY);
        }
        else {
            gray = normalized.clone();
        }
        gray.convertTo(gray, CV_64F);
        grayImages.push_back(gray);
    }

    // Calculate focus measures for all images
    std::vector<cv::Mat> focusMeasures = calculateAllFocusMeasures(grayImages);
    std::cout << "Focus measures calculated" << std::endl;

    // Generate weight maps
    std::vector<cv::Mat> weightMaps = generateMultiWeightMaps(focusMeasures);
    std::cout << "Weight maps generated" << std::endl;

    // Optimize weight maps and create final fusion
    cv::Mat result = optimizeWeightMaps(normalizedImages, weightMaps);
    std::cout << "Weight maps optimized and fusion completed" << std::endl;

    // Convert back to original image type
    cv::Mat finalResult;
    result.convertTo(finalResult, images[0].type(), 255.0);

    return finalResult;
}