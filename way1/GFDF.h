#ifndef GFDF_H
#define GFDF_H

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

class GFDF {
public:
    GFDF(int r = 5, double eps = 0.3, int w = 7, double ratio = 0.01);

    cv::Mat fusionImages(const cv::Mat& imgA, const cv::Mat& imgB);

    cv::Mat getInitialDecisionMap() const { return initial_wmap_; }
    cv::Mat getFinalDecisionMap() const { return final_gmap_; }

private:
    cv::Mat boxFilter(const cv::Mat& src, int radius);
    cv::Mat guidedFilter(const cv::Mat& guide, const cv::Mat& input, int radius, double eps);
    cv::Mat morphologyAreaOpen(const cv::Mat& binary, int area);
    cv::Mat calculateFocusMeasure(const cv::Mat& gray);

    int r_;
    double eps_;
    int w_;
    double ratio_;

    cv::Mat initial_wmap_;
    cv::Mat final_gmap_;
};

class MultiGFDF {
public:
    MultiGFDF(int r = 5, double eps = 0.3, int w = 7, double ratio = 0.01);

    cv::Mat fusionMultipleImages(const std::vector<cv::Mat>& images);

    std::vector<cv::Mat> getWeightMaps() const { return weight_maps_; }

private:
    cv::Mat boxFilter(const cv::Mat& src, int radius);
    cv::Mat guidedFilter(const cv::Mat& guide, const cv::Mat& input, int radius, double eps);
    cv::Mat morphologyAreaOpen(const cv::Mat& binary, int area);
    cv::Mat calculateFocusMeasure(const cv::Mat& gray);

    std::vector<cv::Mat> calculateAllFocusMeasures(const std::vector<cv::Mat>& grayImages);
    std::vector<cv::Mat> generateMultiWeightMaps(const std::vector<cv::Mat>& focusMeasures);
    cv::Mat optimizeWeightMaps(const std::vector<cv::Mat>& images, const std::vector<cv::Mat>& weightMaps);

    int r_, w_;
    double eps_, ratio_;

    std::vector<cv::Mat> weight_maps_;
};

#endif // GFDF_H