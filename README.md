# 课程设计

- **课程名称**：机器视觉应用技术
- **题　　目**：人脸检测与识别课堂考勤系统
- **专　　业**：人工智能技术应用
- **学生姓名**：木兰
- **学　　号**：GJ2024010211

---

# 人脸检测与人脸识别课堂考勤系统

基于 OpenCV + LBPH 算法的人脸识别考勤系统，支持桌面端实时识别与 Web 端实时考勤，自动记录签到信息并导出 CSV。
## 一、项目简介

本项目为《机器视觉应用技术》课程设计选题五的实现。系统完成从样本采集、预处理、模型训练、实时识别、考勤记录到 Web 展示的完整闭环，支持 9 名学生的课堂考勤。

- 人脸检测：使用 Haar Cascade 检测器定位人脸区域
- 人脸识别：使用 LBPH（局部二值模式直方图）识别身份
- 光照预处理：灰度化 + CLAHE + 尺度归一化 + 高斯滤波
- 实时考勤：时间窗口去重，同一学生 60 秒内不重复签到
- CSV 记录：按日期保存考勤结果
- Web 界面：基于 Streamlit + WebRTC 的浏览器实时考勤
- 效果评估：4 种光照条件下的准确率对比

## 二、运行环境

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10 / 11（64 位） |
| Python | 3.9 及以上 |
| OpenCV | opencv-contrib-python 4.10.0.84 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |
| 浏览器 | Edge / Chrome |
| 摄像头 | USB 摄像头或内置摄像头 |

## 三、安装依赖

在项目根目录打开终端，执行：

    pip install opencv-contrib-python==4.10.0.84
    pip install numpy==1.26.4
    pip install pandas==2.2.3
    pip install streamlit streamlit-webrtc av
    pip install pyarrow==23.2.1

版本说明：

- 必须使用 opencv-contrib-python，普通版不包含 LBPH 模块
- NumPy 需保持在 1.26.x，2.x 会导致预测返回 inf
- pyarrow 需低于 26 版本

## 四、项目结构

    face_attendance/
    ├── dataset/
    │   └── face/
    │       ├── alpin/
    │       ├── andra/
    │       ├── angel/
    │       ├── el/
    │       ├── fatul/
    │       ├── gapong/
    │       ├── idat/
    │       ├── salman/
    │       └── yogi/
    ├── models/
    │   └── lbph_model.yml
    ├── output/
    │   ├── attendance_YYYY-MM-DD.csv
    │   └── evaluation_report.csv
    ├── src/
    │   ├── dataset_loader.py
    │   ├── train_model.py
    │   ├── recognize.py
    │   ├── evaluate_conditions.py
    │   └── app.py
    ├── students.csv
    └── README.md

## 五、运行步骤

### 1. 准备数据

确保 dataset/face/ 下包含 9 个学生文件夹，每个至少 20 张照片，students.csv 中的 name 与文件夹名一致（小写）。

### 2. 训练模型

    python src/train_model.py

模型保存至 models/lbph_model.yml。

### 3. 桌面端实时识别

    python src/recognize.py

- 自动检测并识别人脸
- 识别成功显示绿框、姓名、学号、置信度
- 自动写入 output/attendance_YYYY-MM-DD.csv
- 按 s 保存截图，按 q 退出

### 4. 光照条件评估

    python src/evaluate_conditions.py

输入学生姓名（如 idat），依次在 4 种光照下测试：normal、side_light、backlight、glasses。结果保存至 output/evaluation_report.csv。

### 5. Web 端实时考勤

    python -m streamlit run src/app.py

浏览器打开：

    http://localhost:8501

点击 START 按钮并允许摄像头权限即可开始实时考勤。

## 六、参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| RECOGNITION_THRESHOLD | 70.0 | LBPH 距离阈值 |
| TARGET_SIZE | (200, 200) | 预处理统一尺寸 |
| CLAHE_CLIP | 2.0 | CLAHE 对比度限制 |
| CLAHE_TILE | (8, 8) | CLAHE 网格大小 |
| DEDUP_WINDOW_SECONDS | 60 | 签到去重时间窗口 |
| HAAR_SCALE_FACTOR | 1.2 | Haar 缩放系数 |
| HAAR_MIN_NEIGHBORS | 6 | Haar 最小邻居数 |

## 七、输出文件说明

考勤记录 output/attendance_YYYY-MM-DD.csv：

| 字段 | 说明 |
|---|---|
| name | 学生姓名 |
| student_id | 学号 |
| time | 签到时间 |
| confidence | LBPH 距离值（越小越相似） |

评估报告 output/evaluation_report.csv：

| 字段 | 说明 |
|---|---|
| condition | 光照条件 |
| clahe | 是否启用 CLAHE |
| accuracy | 识别准确率（%） |
| avg_confidence | 平均置信度 |
| frames_with_face | 有效帧数 |

## 八、常见问题

1. 问题：OpenCV 5.1 环境下 LBPH 模型预测返回 1.79e+308（float 溢出）。
解决：降级至 opencv-contrib-python 4.10.0.84，并固定 NumPy 1.26.4，问题解决。
2. 问题：Streamlit 启动时提示 pyarrow 需要 NumPy 2.0。
解决：安装兼容版本 pyarrow<26。



## 九、核心算法说明

预处理流程：

1. 灰度化：cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
2. 光照均衡：CLAHE
3. 尺度归一化：cv2.resize(gray, (200, 200))
4. 去噪：cv2.GaussianBlur(gray, (3, 3), 0)

LBPH 识别原理：

LBPH 将人脸划分为 8×8 网格，对每个单元格计算 LBP 特征直方图，拼接成特征向量。预测时计算待识别人脸与训练样本之间的卡方距离，距离越小越相似。

时间窗口去重：

同一学生在 60 秒内只记录一次签到，防止连续帧重复写入 CSV。

## 十、参考资料

- OpenCV 4.x 官方文档：https://docs.opencv.org/4.x/
- Streamlit 官方文档：https://docs.streamlit.io/
- streamlit-webrtc 文档：https://github.com/whitphx/streamlit-webrtc