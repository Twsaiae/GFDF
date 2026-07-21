#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>

/*
Guided filter implementation - supports different output types
*/
void guidedFilter(cv::Mat& guidiance, cv::Mat& src, cv::Mat& dst, const int r, float eps, bool keepFloat = false)
{
    // Convert to float
    cv::Mat p, I;
    src.convertTo(p, CV_32F);
    guidiance.convertTo(I, CV_32F);

    // Guided Filtering 
    const cv::Size wsz(r, r);
    cv::Mat pm, Im, Ipm, IIm;
    cv::blur(p, pm, wsz);
    cv::blur(I, Im, wsz);
    cv::blur(p.mul(I), Ipm, wsz);
    cv::blur(I.mul(I), IIm, wsz);

    cv::Mat a, b, am, bm;
    a = (Ipm- pm.mul(Im)) / (IIm - Im.mul(Im) + eps);
    b = pm- a.mul(Im);
    cv::blur(a, am, wsz);
    cv::blur(b, bm, wsz);

    dst = am.mul(I) + bm;
    
    // Convert to 8-bit if needed
    if (!keepFloat) {
        dst.convertTo(dst, CV_8U);
    }
}

/*
Parameters of GFDF
*/
struct GfdfParam
{
    double ar = 0.01;   // Area smaller than (ar * image size) will be removed
    int msz = 7;    // Mean filter size
    int gsz = 5;    // Guided filter size
    float eps = 0.3f;   // Guided filter regularization
};

/*
Focus region detection.
@param src: Source single-channel image
@param dst: Detected focus region
@param msz: Kernel size for mean filter
@param gsz: Kernel size for guided filter
@param eps: Regularization parameter
*/
void frd(cv::Mat& src, cv::Mat& dst, const int msz, const int gsz, const float eps)
{
    cv::Mat src_blur, src_diff;
    cv::blur(src, src_blur, { msz, msz });
    cv::absdiff(src, src_blur, src_diff);
    guidedFilter(src, src_diff, dst, gsz, eps, true); // Keep float precision
}

/*
Filter small regions and return them.
@param src: Mask with many regions
@param dst: Mask without small regions
@param area_thresh: Min area allowed
@return: Regions be filtered
*/
cv::Mat filterSmallRegions(cv::Mat& src, cv::Mat& dst, const double area_thresh)
{
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(src, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    std::vector<std::vector<cv::Point>> filtered_contours;
    for (int i = 0; i < contours.size(); i++)
    {
        const double area = cv::moments(contours[i]).m00;
        if (area < area_thresh)
            filtered_contours.push_back(contours[i]);
    }

    cv::Mat filtered_mask = cv::Mat::zeros(src.size(), CV_8UC1);
    cv::fillPoly(filtered_mask, filtered_contours, 255);
    
    src.copyTo(dst);
    dst.setTo(0, filtered_mask);
    return filtered_mask;
}

/*
GFDF for bgr-channels image.
@param srcs: The pointer of source images
@param dst: Fused image
@param num: Number of source images
@param GP: GFDF parameters
*/
void gfdf3(cv::Mat* srcs, cv::Mat& dst, const int num, GfdfParam& GP)
{
    const double factor = 1.0 / 255;
    const int h = srcs[0].rows;
    const int w = srcs[0].cols;
    const double min_area = GP.ar * h * w;

    cv::Mat* _srcs = new cv::Mat[num];
    cv::Mat* _grays = new cv::Mat[num];
    cv::Mat* afms = new cv::Mat[num];
    cv::Mat maxfm = cv::Mat::zeros(h, w, CV_32FC1);
    cv::Mat idm = cv::Mat::zeros(h, w, CV_32SC1);
    
    for (int i = 0; i < num; i++)
    {
        // Preprocessing
        srcs[i].convertTo(_srcs[i], CV_32FC3, factor);
        cv::cvtColor(_srcs[i], _grays[i], cv::COLOR_BGR2GRAY);

        // Focus region detection
        frd(_grays[i], afms[i], GP.msz, GP.gsz, GP.eps);

        // Initial decision <-----> Maximum
        cv::Mat larger_mask;
        cv::compare(afms[i], maxfm, larger_mask, cv::CMP_GT);
        afms[i].copyTo(maxfm, larger_mask);
        idm.setTo(i, larger_mask);
    }

    // Filter small decision regions
    cv::Mat* idms = new cv::Mat[num];
    cv::Mat undecided_mask = cv::Mat::zeros(h, w, CV_8UC1);
    for (int i = 0; i < num; i++)
    {
        cv::compare(idm, i, idms[i], cv::CMP_EQ);
        cv::Mat one_undecide = filterSmallRegions(idms[i], idms[i], min_area);
        undecided_mask.setTo(255, one_undecide);
    }

    // Decide undecided regions by nearest decided region
    cv::Mat min_dist(h, w, CV_32FC1, cv::Scalar::all(h));
    for (int i = 0; i < num; i++)
    {
        cv::Mat inv_mask, dist, smaller_mask;
        cv::subtract(255, idms[i], inv_mask);
        cv::distanceTransform(inv_mask, dist, cv::DIST_L1, 3, CV_32FC1);
        
        cv::compare(dist, min_dist, smaller_mask, cv::CMP_LT);
        dist.copyTo(min_dist, smaller_mask);
        cv::bitwise_and(smaller_mask, undecided_mask, smaller_mask);
        idm.setTo(i, smaller_mask);
    }

    // Finally decide and Directly fusion
    cv::Mat imdfu(h, w, CV_32FC1);
    for (int i = 0; i < num; i++)
    {
        cv::compare(idm, i, idms[i], cv::CMP_EQ);
        _grays[i].copyTo(imdfu, idms[i]);
    }

    // Get fusion decision map
    cv::Mat* fdms = new cv::Mat[num];
    cv::Mat sum_fdms = cv::Mat::zeros(h, w, CV_32FC1);
    for (int i = 0; i < num; i++)
    {
        guidedFilter(imdfu, idms[i], fdms[i], GP.gsz, GP.eps, true); // Keep float precision
        cv::add(fdms[i], sum_fdms, sum_fdms);
    }

    // Fusion
    cv::Mat imfu = cv::Mat::zeros(h, w, CV_32FC3);
    for (int i = 0; i < num; i++)
    {
        cv::divide(fdms[i], sum_fdms, fdms[i]);
        cv::Mat m3[3] = { fdms[i], fdms[i], fdms[i] };
        cv::merge(m3, 3, fdms[i]);

        cv::add(imfu, _srcs[i].mul(fdms[i]), imfu);
    }
    imfu.convertTo(dst, CV_8UC3, 255);

    delete[] _srcs;
    delete[] _grays;
    delete[] afms; 
    delete[] idms; 
    delete[] fdms;
}

/*
Load all images from a folder
*/
std::vector<cv::Mat> loadImagesFromFolder(const std::string& folderPath)
{
    std::vector<cv::Mat> images;
    std::vector<std::string> validExtensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"};
    
    try {
        for (const auto& entry : std::filesystem::directory_iterator(folderPath))
        {
            if (entry.is_regular_file())
            {
                std::string extension = entry.path().extension().string();
                std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
                
                // Check if it's a valid image format
                if (std::find(validExtensions.begin(), validExtensions.end(), extension) != validExtensions.end())
                {
                    cv::Mat img = cv::imread(entry.path().string(), cv::IMREAD_COLOR);
                    if (!img.empty())
                    {
                        images.push_back(img);
                        std::cout << "Loaded image: " << entry.path().filename().string() << std::endl;
                    }
                }
            }
        }
    }
    catch (const std::filesystem::filesystem_error& ex)
    {
        std::cerr << "Error reading folder: " << ex.what() << std::endl;
    }
    
    return images;
}

int main() {
    // Set input folder path (modify to your image folder path)
    std::string inputFolder = R"(G:\hetu\guangxun_AOI\dian_crops)";  // Modify to your image folder path
    std::string outputPath = "fused_result.jpg";
    
    std::cout << "Loading images from folder: " << inputFolder << std::endl;
    
    // Load all images from folder
    std::vector<cv::Mat> images = loadImagesFromFolder(inputFolder);
    
    if (images.empty())
    {
        std::cerr << "Error: No valid image files found in folder!" << std::endl;
        std::cerr << "Please ensure the folder path is correct and contains jpg/png/bmp format images." << std::endl;
        return -1;
    }
    
    std::cout << "Successfully loaded " << images.size() << " images" << std::endl;
    
    // Check if all images have the same size
    cv::Size firstSize = images[0].size();
    for (size_t i = 1; i < images.size(); i++)
    {
        if (images[i].size() != firstSize)
        {
            std::cerr << "Error: Image sizes are inconsistent! All images must have the same dimensions." << std::endl;
            return -1;
        }
    }
    
    // Set GFDF parameters
    GfdfParam gp;
    gp.ar = 0.01;    // Small region threshold
    gp.msz = 7;      // Mean filter size
    gp.gsz = 5;      // Guided filter size
    gp.eps = 0.3f;   // Regularization parameter
    
    std::cout << "Starting GFDF fusion..." << std::endl;
    
    // Convert to array format
    cv::Mat* imageArray = new cv::Mat[images.size()];
    for (size_t i = 0; i < images.size(); i++)
    {
        imageArray[i] = images[i];
    }
    
    // Execute GFDF fusion
    cv::Mat fusedImage;
    gfdf3(imageArray, fusedImage, static_cast<int>(images.size()), gp);
    
    // Save result
    if (cv::imwrite(outputPath, fusedImage))
    {
        std::cout << "Fusion completed! Result saved to: " << outputPath << std::endl;
    }
    else
    {
        std::cerr << "Error: Unable to save fusion result!" << std::endl;
    }
    
    // Display result (optional)
    cv::namedWindow("Fusion Result", cv::WINDOW_AUTOSIZE);
    cv::imshow("Fusion Result", fusedImage);
    std::cout << "Press any key to exit..." << std::endl;
    cv::waitKey(0);
    cv::destroyAllWindows();
    
    delete[] imageArray;
    
    return 0;
}