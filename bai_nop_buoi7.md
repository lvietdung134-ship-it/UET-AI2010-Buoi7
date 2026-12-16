# Bài tập Buổi 7: Hệ chuyên gia, Học máy và Học sâu

**Học phần:** Giới thiệu Trí tuệ nhân tạo (UET.AI2010)  
**Chủ đề:** Demo mô hình phân loại hoa Iris bằng Scikit-learn & Trả lời câu hỏi thảo luận

---

## Phần 1. Thực hành phân loại hoa Iris bằng Scikit-learn

### 1.1. Lệnh chạy chương trình (PowerShell / CMD)

```bat
cd /d "c:\UET\btap buoi7"
.venv\Scripts\python.exe "Ví dụ\iris_classification (1).py"
```

### 1.2. Kết quả chạy chương trình

```text
Train / test: 112 38
Accuracy: 0.9210526315789473
Confusion matrix (rows=true, columns=predicted):
[[12  0  0]
 [ 0 12  1]
 [ 0  2 11]]
Classes: ['setosa' 'versicolor' 'virginica']
A single split is an illustration, not a general performance guarantee.
```

### 1.3. Giải thích vai trò từng bước trong `iris_classification (1).py`

1. **`load_iris()`**: Nạp bộ dữ liệu Iris có sẵn trong `sklearn.datasets` gồm 150 mẫu hoa thuộc 3 loài (`setosa`, `versicolor`, `virginica`), mỗi mẫu có 4 đặc trưng hình thái (chiều dài, chiều rộng đài hoa và cánh hoa).
2. **`train_test_split(..., test_size=0.25, random_state=42, stratify=iris.target)`**:
   - Chia dữ liệu thành 75% tập huấn luyện (112 mẫu) và 25% tập kiểm tra (38 mẫu).
   - `stratify=iris.target` bảo đảm tỉ lệ 3 loài hoa trong tập train và tập test giống nhau (phân tầng).
   - `random_state=42` cố định hạt giống ngẫu nhiên để kết quả có thể lặp lại.
3. **`make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))`**:
   - `StandardScaler()` chuẩn hóa các đặc trưng về cùng thang đo (trung bình 0, độ lệch chuẩn 1).
   - Đóng gói trong `Pipeline` để khi gọi `model.fit(x_train, y_train)`, bộ chuẩn hóa **chỉ học tham số (mean, std) từ tập huấn luyện**, tuyệt đối không nhìn thấy tập kiểm tra, tránh **rò rỉ dữ liệu (data leakage)**.
   - `LogisticRegression(max_iter=300)` huấn luyện mô hình phân loại tuyến tính đa lớp.
4. **Đánh giá trên tập kiểm tra (`accuracy_score`, `confusion_matrix`)**:
   - `accuracy_score` cho biết tỉ lệ dự đoán đúng chung trên 38 mẫu kiểm tra chưa từng thấy khi huấn luyện.
   - `confusion_matrix` cho biết chi tiết lớp nào bị phân loại nhầm sang lớp nào (hàng = nhãn thật, cột = nhãn dự đoán).

### 1.4. Giới hạn của một lần chia dữ liệu (Single Split)

- Bộ dữ liệu Iris chỉ có 150 mẫu, nên tập kiểm tra 25% chỉ có 38 mẫu. Chỉ cần thay đổi hạt giống chia (`random_state`) hoặc lệch 1–2 mẫu ranh giới giữa `versicolor` và `virginica`, độ chính xác có thể thay đổi đáng kể.
- Vì vậy, một lần chia train/test chỉ mang tính **minh họa** cho một trường hợp cụ thể, chưa đủ để kết luận chắc chắn hiệu năng tổng quát của mô hình. Để đánh giá ổn định hơn, cần dùng **kiểm tra chéo (k-fold cross-validation)** như `cross_val_score(..., cv=5)` (tính trung bình và độ lệch chuẩn qua nhiều lần chia).

### 1.5. Hoạt động trong Slide (Trang 83): So sánh k-NN và MLP trên tập Iris

Thực hiện chạy so sánh hai mô hình `k-NN (k=5)` và `MLP (16, 8)` bằng `scikit-learn` (kết hợp `StandardScaler` trong `Pipeline`, chia 70% train = 105 mẫu / 30% test = 45 mẫu, `random_state=42`, `stratify=y`) trong tệp [`iris_knn_mlp.py`](iris_knn_mlp.py):

```bat
.venv\Scripts\python.exe iris_knn_mlp.py
```

**Kết quả thực nghiệm:**

| Mô hình | Train accuracy | Test accuracy (45 mẫu) | 5-fold Cross-Validation | Lỗi trên tập kiểm tra |
|---|---|---|---|---|
| **k-NN (k=5)** *(có `StandardScaler`)* | `0.981` | `0.911` | `0.960 ± 0.025` | 4 mẫu `virginica` bị nhầm sang `versicolor` |
| **MLP (16, 8)** *(có `StandardScaler`)* | `0.990` | `0.956` | `0.967 ± 0.030` | 2 mẫu `virginica` bị nhầm sang `versicolor` |

*(Tham khảo thêm: khi chạy `code\04_knn_scratch.py` với k-NN viết bằng NumPy không chuẩn hóa đặc trưng trên cùng tỉ lệ chia 70/30, độ chính xác đạt `0.978` do các đặc trưng của Iris vốn cùng đơn vị cm và nhạy với phép chia đơn lẻ).*

**Nhận xét & So sánh:**
- Cả hai mô hình đều phân loại chính xác 100% lớp `setosa` (do tách biệt tuyến tính rõ rệt), các lỗi chỉ xảy ra ở vùng giao thoa giữa `versicolor` và `virginica`.
- Trên lần chia 70/30 này, **MLP (16, 8)** đạt độ chính xác kiểm tra cao hơn (**95.6%** so với **91.1%** của k-NN có chuẩn hóa). Tuy nhiên, khi đánh giá bằng **5-fold cross-validation**, hiệu năng trung bình của hai mô hình rất gần nhau (`0.967 ± 0.030` vs `0.960 ± 0.025`), cho thấy trên bộ dữ liệu nhỏ như Iris (150 mẫu), chênh lệch ở một lần chia đơn lẻ phần lớn do biến động mẫu ngẫu nhiên.
- **Khác biệt về cơ chế:** `k-NN` là thuật toán học lười (không huấn luyện, dự đoán chậm khi dữ liệu lớn vì phải tính khoảng cách tới toàn bộ tập train và nhạy với thang đo), còn `MLP` học trọng số qua lan truyền ngược để tạo ranh giới quyết định phi tuyến mượt hơn (huấn luyện lâu hơn nhưng suy luận nhanh).

---

## Phần 2. Trả lời câu hỏi Thảo luận & Đánh giá

### Câu 1. Phân biệt ba khái niệm: Hệ chuyên gia, Học máy và Học sâu (LLO15)

| Tiêu chí | Hệ chuyên gia | Học máy (Machine Learning) | Học sâu (Deep Learning) |
|---|---|---|---|
| **Bản chất & nguồn tri thức** | Con người (chuyên gia + kỹ sư tri thức) viết tri thức dưới dạng luật `NẾU–THÌ`; máy suy luận (tiến/lùi) từ sự kiện | Máy tự rút quy luật (tối ưu tham số hàm) từ dữ liệu thay vì viết luật tay | Là **một nhánh của học máy** dùng mạng nơ-ron nhiều lớp ẩn, tự học biểu diễn đặc trưng từ dữ liệu thô |
| **Dữ liệu cần** | Ít | Vừa phải (thường là dữ liệu bảng có cấu trúc) | Rất nhiều |
| **Khả năng giải thích** | Rõ ràng (chỉ ra được luật nào dẫn tới kết luận) | Trung bình (tùy mô hình: cây quyết định dễ giải thích hơn) | Khó ("hộp đen") |
| **Chi phí cập nhật** | Sửa luật thủ công; dễ mâu thuẫn khi nhiều luật | Huấn luyện lại trên dữ liệu mới | Huấn luyện lại, tốn nhiều chi phí và cần GPU/TPU |
| **Phù hợp với** | Luật ổn định, phạm vi hẹp, cần giải thích | Dữ liệu bảng có nhãn đủ (hoặc phân cụm/tăng cường) | Dữ liệu phi cấu trúc: ảnh, tiếng nói, ngôn ngữ tự nhiên |

*(Lưu ý: Học sâu là một nhánh con của Học máy, không đồng nghĩa với toàn bộ Trí tuệ nhân tạo).*

---

### Câu 2. Khi nào nên sử dụng Hệ chuyên gia thay vì Học máy?

Nên ưu tiên **Hệ chuyên gia** khi:
1. **Tri thức và quy luật đã rõ ràng, ổn định, phạm vi hẹp**: Có thể mô tả chính xác bằng tập luật `NẾU–THÌ` (ví dụ: quy trình kiểm tra lỗi thiết bị, quy định thuế/nghiệp vụ cố định).
2. **Ít hoặc chưa có dữ liệu gán nhãn**: Không đủ mẫu để huấn luyện mô hình học máy.
3. **Yêu cầu giải thích minh bạch và kiểm soát chặt hành vi**: Cần biết chính xác luật nào tạo ra kết luận, đặc biệt khi hậu quả sai sót lớn.

Ngược lại, khi quy luật phức tạp khó viết thành luật tay và đã có dữ liệu gán nhãn đủ lớn thì nên dùng **Học máy** (không mặc định phương pháp phức tạp hơn luôn tốt hơn).

---

### Câu 3. Vì sao Học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?

1. **Rất nhiều tham số cần học**: Mạng học sâu có hàng triệu đến hàng tỷ trọng số. Nếu dữ liệu ít, mô hình dễ rơi vào **quá khớp (overfitting)** — học thuộc lòng tập huấn luyện nhưng dự đoán kém trên dữ liệu mới.
2. **Tự học biểu diễn đặc trưng từ dữ liệu thô**: Khác với học máy truyền thống dùng đặc trưng có sẵn, học sâu tự học đặc trưng qua nhiều tầng (ví dụ ở ảnh: cạnh → nét → bộ phận → đối tượng), nên đòi hỏi số lượng lớn ví dụ đa dạng.
3. **Khối lượng tính toán ma trận khổng lồ**: Quá trình lan truyền tới, lan truyền ngược và cập nhật trọng số lặp qua nhiều epoch trên tập dữ liệu lớn đòi hỏi phần cứng xử lý song song như **GPU hoặc TPU** để rút ngắn thời gian huấn luyện và suy luận.

---

### Câu 4. Kiến trúc cơ bản của một mạng nơ-ron nhân tạo (LLO16)

- **Nơ-ron nhân tạo**: Kết hợp các đầu vào $x_1, x_2, \dots, x_n$ với trọng số $w_1, w_2, \dots, w_n$ và độ lệch $b$ để tính tổng có trọng số $z = \sum w_i x_i + b$, sau đó đưa qua **hàm kích hoạt phi tuyến** $f(z)$ (như ReLU, Sigmoid, Tanh) để tạo đầu ra $y = f(z)$. Nếu không có hàm kích hoạt phi tuyến, mạng nhiều lớp chỉ tương đương một phép biến đổi tuyến tính.
- **Cấu trúc các lớp**: Gồm **lớp đầu vào** → **các lớp ẩn** (biến đổi biểu diễn dữ liệu qua nhiều bước) → **lớp đầu ra**.
- **Quy trình huấn luyện**: Lặp qua nhiều epoch gồm: *Lan truyền tới* (tính dự đoán) → *Tính hàm mất mát* (MSE cho hồi quy, Cross-entropy cho phân loại) → *Lan truyền ngược* (dùng quy tắc chuỗi tính gradient của mất mát theo từng trọng số) → *Hạ gradient* ($w \leftarrow w - \eta \nabla L$).
