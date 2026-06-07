# 🎓 Xây Dựng Công Cụ Tìm Kiếm Sản Phẩm Thời Trang Kết Hợp Ngữ Nghĩa Hình Ảnh Và Văn Bản

## 👤 Thông Tin Đề Tài
*   **Sinh viên thực hiện:** Ngô Văn An (MSV: 22T1020006)
*   **Giảng viên hướng dẫn:** Ths. Nguyễn Thị Bích Lộc
*   **Lĩnh vực:** Truy xuất hình ảnh đa phương thức (Composed Image Retrieval - CIR), sử dụng kiến trúc Hợp nhất Cổng động (Attention Gated Combiner) kết hợp Tinh chỉnh LoRA (Low-Rank Adaptation).

---

## 📖 1. Mô tả bài toán (Introduction)

*   **Bối cảnh:** Mua sắm thời trang trực tuyến đang bùng nổ, nhưng người dùng thường gặp khó khăn khi muốn tìm một sản phẩm kết hợp giữa hình ảnh tham chiếu và các ý định tinh chỉnh trong đầu. Các công cụ truyền thống chỉ hỗ trợ tìm bằng văn bản hoặc ảnh tĩnh, không xử lý được các nhu cầu linh hoạt (ví dụ: *"thích kiểu áo này nhưng đổi sang màu đỏ"*).
*   **Mục tiêu đề tài:** Xây dựng hệ thống truy xuất hình ảnh đa phương thức (Composed Image Retrieval - CIR) chuyên biệt cho ngành thương mại điện tử thời trang hỗ trợ tiếng Việt. Hệ thống tối ưu hóa việc căn chỉnh đa phương thức (ảnh - văn bản) thông qua kiến trúc **Attention Gated Combiner**, đồng thời áp dụng phương pháp tinh chỉnh hiệu quả tham số **LoRA (Low-Rank Adaptation)** kết hợp các hàm lỗi liên kết **InfoNCE, Triplet và L2 Loss**.
*   **Đầu vào (Input):**
    *   **Candidate Image (Ảnh gốc):** Hình ảnh sản phẩm tham chiếu ban đầu, được mã hóa qua *Fashion-CLIP Encoder + LoRA*.
    *   **Vietnamese Modifier (Văn bản chỉnh sửa):** Ý định thay đổi bằng tiếng Việt (ví dụ: *"đổi sang màu đỏ"*), được mã hóa qua *PhoBERT Encoder + LoRA + Attention Pooling*.
    *   **Target Fashion Image (Ảnh mục tiêu / Ground Truth):** Hình ảnh thực tế khớp với mô tả chỉnh sửa chỉnh sửa, được mã hóa qua *Fashion-CLIP Encoder* để làm nhãn giám sát phục vụ quá trình huấn luyện mô hình.
*   **Đầu ra (Output):** 
    *   **Composed Embedding:** Vector biểu diễn không gian kết hợp giữa ảnh gốc và văn bản chỉnh sửa.
    *   **Retrieved Top-K Images:** Danh sách $K$ hình ảnh thời trang phù hợp nhất được truy xuất từ Gallery thông qua tính toán độ tương đồng Cosine (Cosine Similarity).

---

## 🗂️ 2. Dữ liệu (Dataset)
*   **Bộ dữ liệu:** FACap (*A Large-scale Fashion Dataset for Fine-grained Composed Image Retrieval*). Văn bản mô tả gốc tiếng Anh đã được chuyển ngữ sang tiếng Việt.
*   **Quy mô:** 185.136 mẫu dữ liệu thuộc 5 danh mục cốt lõi (Váy liền, Chân váy, Áo thun/Áo kiểu, Quần, Áo khoác).
*   **Cấu trúc đánh giá:** Tập kiểm thử (Test set) gồm 5.000 mẫu dưới dạng bộ ba: `Ảnh gốc` + `Văn bản chỉnh sửa` -> `Ảnh mục tiêu`.
*   🔗 **Link tải Dataset:** [Tải bộ dữ liệu tại đây](https://drive.google.com/drive/folders/1yDuY6fIUXcAz-h2Pbc3DxQuVgcXCFg7z?usp=sharing)

---

## 🧠 3. Kiến trúc Mô hình (Model Architecture)

Hệ thống áp dụng kiến trúc truy xuất đa phương thức thế hệ mới, kết hợp tinh chỉnh tham số hiệu quả (PEFT - LoRA) và cơ chế kết hợp có cổng kiểm soát (Gated Combination) để dung hợp ngữ nghĩa ảnh-văn bản.

![model_architecture.png](image/model_architecture.png)


### 🧩 Các thành phần cốt lõi trong mạng (Core Components):

*   **Candidate Image Encoder (Nhánh xử lý ảnh gốc):** Sử dụng **Fashion-CLIP Encoder** kết hợp với kiến trúc **LoRA** để trích xuất đặc trưng ảnh tham chiếu tạo thành `Image Embedding`.
*   **Vietnamese Text Modifier Encoder (Nhánh xử lý văn bản tiếng Việt):** Sử dụng **PhoBERT Encoder** kết hợp với **LoRA + Attention Pooling** nhằm tối ưu hóa việc thấu hiểu các câu lệnh chỉnh sửa đặc thù bằng tiếng Việt (ví dụ: *"đổi sang màu đỏ"*), xuất ra `Text Embedding`.
*   **Bi-modal Fusion Module (Khối dung hợp đa phương thức):** 
    *   Sử dụng bộ tổ hợp cổng chú ý **Attention Gated Combiner**.
    *   Công thức tính toán Composed Embedding dựa trên cơ chế nội suy có trọng số:
        $$\text{Composed Embedding} = \text{Gate} \times \text{Fused} + (1 - \text{Gate}) \times \text{Residual Image}$$
*   **Target Image Encoder (Nhánh xử lý ảnh mục tiêu):** Sử dụng **Fashion-CLIP Encoder** nguyên bản để trích xuất `Target Embedding` từ ảnh Ground Truth, phục vụ riêng cho quá trình huấn luyện.

### 📉 Hàm mất mát & Quá trình Huấn luyện (Loss Functions & Training):
Mô hình được tối ưu hóa đồng thời thông qua cơ chế học liên kết đa mục tiêu (Multi-objective Learning) bao gồm 3 hàm mất mát chính:
$$\mathcal{L}_{\text{total}} = \text{InfoNCE} + \text{Triplet Loss} + \text{L2 Loss}$$
*Các hàm mất mát này trực tiếp điều hướng việc cập nhật trọng số cho cả khối Fusion và các module LoRA tích hợp bên trong bộ mã hóa ảnh/văn bản.*

### 🔍 Quá trình Suy luận & Truy xuất (Inference / Retrieval):
1. Tính toán `Composed Embedding` từ ảnh gốc và câu lệnh tiếng Việt đầu vào.
2. Đo lường độ tương đồng ngữ nghĩa bằng phép tính **Cosine Similarity** giữa `Composed Embedding` và tập hợp cơ sở dữ liệu ảnh thời trang có sẵn (`Gallery Embeddings`).
3. Sắp xếp kết quả và truy xuất ra danh sách **Retrieved Top-K Images** phù hợp nhất.


---

## ⚙️ 4. Cấu hình huấn luyện (Hyperparameters)

Quá trình cấu hình hệ thống được tối ưu hóa đồng bộ qua 3 khối chức năng chuyên biệt:

### 📥 Khối 1: Kiến trúc & Đầu vào (Architecture & Input)
Cấu hình kích thước dữ liệu đầu vào và các backbone trích xuất đặc trưng mạng cơ sở:


| Thành phần | Đặc tả kỹ thuật / Cấu hình |
| :--- | :--- |
| **Kích thước hình ảnh (Image Size)** | $224 \times 224$ pixels |
| **Độ dài văn bản tối đa (Max Text Length)** | $128$ tokens |
| **Trích xuất đặc trưng văn bản (Text Encoder)** | `PhoBERT-v2` (Kích thước vector ẩn: $768\text{-dim}$) |
| **Trích xuất đặc trưng hình ảnh (Image Encoder)**| `Fashion-CLIP` (Kích thước vector ẩn: $512\text{-dim}$) |

### 🛠️ Khối 2: Tối ưu LoRA & Combiner (Fine-tuning & Fusion)
Các tham số phục vụ cho kỹ thuật tinh chỉnh hiệu quả tham số (PEFT) và khối dung hợp đa phương thức:


| Tham số cấu hình | Giá trị thiết lập |
| :--- | :--- |
| **Rank LoRA (Image / Text)** | $32$ (Fashion-CLIP) / $32$ (PhoBERT) |
| **Alpha LoRA (Image / Text)** | $64$ (Fashion-CLIP) / $64$ (PhoBERT) |
| **Kích thước khối tổ hợp (Combiner Dim)** | $1024$ |
| **Tỷ lệ loại bỏ (Dropout)** | Từ $0.1$ đến $0.3$ |

### 🎯 Khối 3: Chiến lược Huấn luyện (Training Strategy)
Chiến lược tối ưu hóa trọng số mô hình và trọng số hàm mất mát đa mục tiêu:


| Tham số huấn luyện | Giá trị thiết lập |
| :--- | :--- |
| **Tổng số chu kỳ (Total Epochs)** | $20$ epochs |
| **Giai đoạn làm nóng (Warmup Combiner)**| $5$ epochs ban đầu (chỉ cập nhật khối dung hợp) |
| **Kích thước lô dữ liệu (Batch Size)** | $128$ |
| **Trọng số hàm mất mát ($\Lambda$)** | `InfoNCE` (1.0), `Triplet Loss` (0.3), `L2 Loss` (0.1) |


---

## 📂 5. Cấu trúc mã nguồn (Repository Structure)

Dự án được tích hợp toàn bộ trong một file Notebook duy nhất chạy theo mô hình tuyến tính (End-to-End Pipeline). Bản thiết kế luồng xử lý bao gồm 8 phân đoạn cốt lõi sau:

```text
└── CIR_Fashion_Search.ipynb       # File Notebook chính chứa toàn bộ Pipeline dự án
    ├── 1. Configuration          # Quản lý cấu hình, Hyperparameters & khởi tạo hệ thống
    ├── 2. Data Pipeline          # Tiền xử lý dữ liệu (FACap tiếng Việt) & chia tập Train/Val/Test
    ├── 3. Text Encoder           # Cấu hình PhoBERT-v2 + LoRA + Attention Pooling
    ├── 4. Image Encoder          # Cấu hình Fashion-CLIP + LoRA trích xuất đặc trưng ảnh gốc
    ├── 5. Gated Combiner         # Khối hợp nhất đa phương thức Attention Gated Combiner
    ├── 6. Loss & Metrics         # Cài đặt hàm mất mát (InfoNCE + Triplet + L2) & Recall@K
    ├── 7. Training Strategy      # Thực thi vòng lặp huấn luyện, cơ chế Warmup Combiner
    └── 8. Evaluation             # Đánh giá toàn diện hệ thống trên tập kiểm thử (5.000 mẫu)
```


---

## 🚀 6. Trọng số mô hình đã huấn luyện (Fine-tuned Models)
Các trọng số (weights) của mô hình sau quá trình fine-tune được lưu trữ trực tuyến. Bạn có thể tải xuống để chạy thử nghiệm hoặc đánh giá:

*   🔗 **Link tải Mô hình:** [Tải các mô hình đã fine-tune tại đây](https://drive.google.com/drive/folders/1vz2mprEgN8tmm6uJKB-6GZzAPC7lWTEm?usp=sharing)

---
