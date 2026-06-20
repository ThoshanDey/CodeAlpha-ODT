# Object Detection and Tracking System

An Object Detection and Tracking System developed using YOLOv8 and OpenCV. The project detects multiple objects in real-time from a webcam or video source and tracks them across frames using unique IDs.

##Features

* Real-time object detection using YOLOv8
* Multi-object tracking
* Supports webcam and video file input
* Displays bounding boxes and object IDs
* Saves processed output video automatically
* Easy to customize and extend


## Technologies Used

* Python 3
* YOLOv8 (Ultralytics)
* OpenCV
* NumPy
* ByteTrack / SORT (depending on implementation)

---

## Project Structure

```text
CodeAlpha-ODT/
│
├── object_detection_tracking/
│   ├── main.py
│   ├── videos/
│   │   └── sample.mp4
│   └── outputs/
│       └── result.mp4
│
├── sort/              # Optional (for SORT implementation)
├── README.md
└── requirements.txt
```



## Author

**Thoshan Dey**

GitHub: https://github.com/ThoshanDey

---

## Acknowledgements

* Ultralytics YOLOv8
* OpenCV
* CodeAlpha Internship Program
