# 4-Camera RTSP Stitching System

A Python-based real-time image stitching application designed for multi-camera setups (specifically Raspberry Pi RTSP streams). This system uses **SIFT feature matching**, **Affine transformations**, and **Multi-band blending** to create a panoramic view from 4 overlapping camera feeds.

## Features

- **Robust Stream Handling:** Threaded RTSP reading with auto-reconnection logic and queue management to prevent lag.
- **Affine Stitching Mode:** Uses 2D Affine estimators with RANSAC for geometric alignment (lighter and often more stable than full homography for planar arrays).
- **Manual Cropping Tool:** Built-in runtime UI to manually define regions of interest (ROI) for each camera to remove edge noise or black bars.
- **Feather Blending:** Smooths seams between overlapping images using distance-transform weighted masks.
- **Runtime Calibration:** Dynamic calibration sequence to lock in camera positions.

## Prerequisites

- Python 3.8+
- Network access to the RTSP streams defined in the code.

## Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/saravanaspar/camera-stitching.git](https://github.com/saravanaspar/camera-stitching.git)
   cd camera-stitching