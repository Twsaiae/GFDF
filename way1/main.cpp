#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <vector>
#include <string>
#include <algorithm>
#include "GFDF.h"

// Helper function to check if file is an image
bool isImageFile(const std::string& filename) {
    std::string ext = filename.substr(filename.find_last_of(".") + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp" || 
           ext == "tiff" || ext == "tif" || ext == "webp";
}

// Function to load images from folder
std::vector<cv::Mat> loadImagesFromFolder(const std::string& folderPath) {
    std::vector<cv::Mat> images;
    std::vector<std::string> filenames;
    
    try {
        // Get all image files from folder
        for (const auto& entry : std::filesystem::directory_iterator(folderPath)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().string();
                if (isImageFile(filename)) {
                    filenames.push_back(filename);
                }
            }
        }
        
        // Sort filenames for consistent order
        std::sort(filenames.begin(), filenames.end());
        
        // Load images
        for (const std::string& filename : filenames) {
            cv::Mat img = cv::imread(filename);
            if (!img.empty()) {
                images.push_back(img);
                std::cout << "Loaded: " << std::filesystem::path(filename).filename().string() << 
                             " (" << img.rows << "x" << img.cols << ")" << std::endl;
            } else {
                std::cerr << "Warning: Could not load " << filename << std::endl;
            }
        }
    }
    catch (const std::filesystem::filesystem_error& ex) {
        std::cerr << "Filesystem error: " << ex.what() << std::endl;
    }
    
    return images;
}

int main() {
    try {
        // Set folder path here
        std::string folderPath = R"(G:\hetu\guangxun_AOI\dian_crops)";  // Modify this path to your images folder
        
        std::cout << "Loading images from folder: " << folderPath << std::endl;
        
        // Check if folder exists
        if (!std::filesystem::exists(folderPath) || !std::filesystem::is_directory(folderPath)) {
            std::cerr << "Error: Folder does not exist or is not a directory: " << folderPath << std::endl;
            std::cerr << "Please modify the folderPath variable in main.cpp to point to your images folder" << std::endl;
            return -1;
        }
        
        // Load all images from folder
        std::vector<cv::Mat> images = loadImagesFromFolder(folderPath);
        
        if (images.empty()) {
            std::cerr << "Error: No valid images found in the folder!" << std::endl;
            return -1;
        }
        
        if (images.size() < 2) {
            std::cerr << "Error: At least 2 images are required for fusion!" << std::endl;
            return -1;
        }
        
        std::cout << "Successfully loaded " << images.size() << " images" << std::endl;
        
        // Check if all images have the same size
        cv::Size referenceSize = images[0].size();
        for (size_t i = 1; i < images.size(); i++) {
            if (images[i].size() != referenceSize) {
                std::cerr << "Error: All images must have the same dimensions!" << std::endl;
                std::cerr << "Image 0: " << referenceSize.width << "x" << referenceSize.height << std::endl;
                std::cerr << "Image " << i << ": " << images[i].size().width << "x" << images[i].size().height << std::endl;
                return -1;
            }
        }
        
        std::cout << "All images have consistent size: " << referenceSize.width << "x" << referenceSize.height << std::endl;
        
        // Create MultiGFDF object
        MultiGFDF multiGfdf(5, 0.3, 7, 0.01);  // Use the same parameters as before
        
        std::cout << "Starting image fusion process..." << std::endl;
        
        // Start timing - only measure fusion process
        auto fusionStart = cv::getTickCount();
        
        // Execute image fusion
        cv::Mat fusedImage = multiGfdf.fusionMultipleImages(images);
        
        // End timing
        auto fusionEnd = cv::getTickCount();
        
        // Calculate fusion time in seconds
        double fusionTime = (fusionEnd - fusionStart) / cv::getTickFrequency();
        
        std::cout << "=== FUSION TIMING RESULTS ===" << std::endl;
        std::cout << "Pure fusion time: " << fusionTime << " seconds" << std::endl;
        std::cout << "Fusion time per image: " << fusionTime / images.size() << " seconds" << std::endl;
        std::cout << "=============================" << std::endl;
        
        // Check fusion result
        if (fusedImage.empty()) {
            std::cerr << "Error: Fusion result is empty!" << std::endl;
            return -1;
        }
        
        std::cout << "Fusion completed successfully!" << std::endl;
        std::cout << "Fused image size: " << fusedImage.rows << "x" << fusedImage.cols 
                  << ", channels: " << fusedImage.channels() << std::endl;
        
        // Save result (save time not included in fusion timing)
        std::string outputPath = "multi_fused_result.jpg";
        auto saveStart = cv::getTickCount();
        bool saveSuccess = cv::imwrite(outputPath, fusedImage);
        auto saveEnd = cv::getTickCount();
        
        if (saveSuccess) {
            double saveTime = (saveEnd - saveStart) / cv::getTickFrequency();
            std::cout << "Fusion result saved as " << outputPath << std::endl;
            std::cout << "Save time: " << saveTime << " seconds" << std::endl;
        } else {
            std::cerr << "Failed to save fusion result!" << std::endl;
            return -1;
        }
        
        // All display related code commented out
        /*
        // Display results
        std::cout << "Displaying results... Press any key to close windows." << std::endl;
        
        // Show first few input images (max 4 to avoid too many windows)
        int maxDisplay = std::min(4, static_cast<int>(images.size()));
        for (int i = 0; i < maxDisplay; i++) {
            std::string windowName = "Input Image " + std::to_string(i + 1);
            cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);
            cv::imshow(windowName, images[i]);
        }
        
        // Show fused result
        cv::namedWindow("Multi-Image Fused Result", cv::WINDOW_AUTOSIZE);
        cv::imshow("Multi-Image Fused Result", fusedImage);
        
        // Display weight maps if available
        std::vector<cv::Mat> weightMaps = multiGfdf.getWeightMaps();
        if (!weightMaps.empty()) {
            int maxWeightDisplay = std::min(4, static_cast<int>(weightMaps.size()));
            for (int i = 0; i < maxWeightDisplay; i++) {
                cv::Mat weightDisplay;
                weightMaps[i].convertTo(weightDisplay, CV_8UC1, 255);
                std::string windowName = "Weight Map " + std::to_string(i + 1);
                cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);
                cv::imshow(windowName, weightDisplay);
            }
        }
        
        cv::waitKey(0);
        cv::destroyAllWindows();
        */
        
        std::cout << "Program completed successfully!" << std::endl;
        
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    
    return 0;
}