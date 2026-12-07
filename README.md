# 🏥 Medical Insurance Cost Prediction (Dự Đoán Chi Phí Bảo Hiểm Y Tế)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)

## 📌 Giới thiệu dự án
Dự án ứng dụng các thuật toán Học máy (Machine Learning) để phân tích và dự đoán chi phí bảo hiểm y tế cá nhân dựa trên các đặc điểm nhân khẩu học và tình trạng sức khỏe. Mục tiêu của dự án là xây dựng một công cụ dự đoán nhanh chóng, hỗ trợ các công ty bảo hiểm đưa ra báo giá tự động và giúp người dùng ước tính được khoản chi phí y tế tiềm năng của mình để có kế hoạch tài chính phù hợp.

## 🗃️ Mô tả bộ dữ liệu (Dataset Description)
Bộ dữ liệu `medical_insurance.csv` chứa thông tin nhân khẩu học và chỉ số sức khỏe cá nhân được sử dụng để huấn luyện mô hình bao gồm các thuộc tính sau:

| Tên thuộc tính | Kiểu dữ liệu | Ý nghĩa | Chi tiết dữ liệu |
| :--- | :--- | :--- | :--- |
| `age` | Số nguyên (Numeric) | Tuổi tác | Tuổi của người tham gia bảo hiểm |
| `sex` | Phân loại (Categorical) | Giới tính | Giới tính của đối tượng (`male` / `female`) |
| `bmi` | Số thực (Numeric) | Chỉ số khối cơ thể | Chỉ số BMI ($kg/m^2$), đánh giá mức độ gầy, béo hoặc lý tưởng |
| `children` | Số nguyên (Numeric) | Số lượng con cái | Số lượng con hoặc người phụ thuộc được bảo hiểm bảo vệ |
| `smoker` | Phân loại (Categorical) | Tình trạng hút thuốc | Xác định đối tượng có hút thuốc hay không (`yes` / `no`) |
| `region` | Phân loại (Categorical) | Khu vực địa lý | Vùng sinh sống tại Mỹ (`northeast`, `northwest`, `southeast`, `southwest`) |
| `charges` | Số thực (Numeric) | Chi phí bảo hiểm | Khoản chi phí y tế cá nhân thực tế được chi trả (**Biến mục tiêu - Target**) |

## 🛠️ Quy trình thực hiện (Workflow)
![Workflow](assets/WorkFlow.png)

1. **Thu thập & Tiền xử lý dữ liệu:** Làm sạch dữ liệu, xử lý các giá trị thiếu (missing values) và loại bỏ dữ liệu trùng lặp.
2. **Khám phá dữ liệu (EDA):** Phân tích sự tương quan giữa các biến số (Tuổi, Giới tính, BMI, Số con, Tình trạng hút thuốc, Khu vực) ảnh hưởng đến chi phí bảo hiểm thông qua biểu đồ trực quan (Heatmap, Scatter plot).
3. **Mã hóa & Chuẩn hóa (Feature Engineering):** Chuyển đổi các biến phân loại (Categorical) sang dạng số và chuẩn hóa (Scaling) dữ liệu bằng thư viện Scikit-Learn.
4. **Huấn luyện mô hình (Model Training):** Xây dựng và so sánh hiệu suất của 4 thuật toán hồi quy:
   * Linear Regression
   * Random Forest Regressor
   * XGBoost
   * Gradient Boosting Regressor
5. **Triển khai (Deployment):** Đóng gói mô hình tốt nhất bằng thư viện `pickle` và xây dựng giao diện ứng dụng web tương tác bằng **Streamlit**.

## 🧠 Đánh giá mô hình & Insights
Dựa trên các chỉ số đánh giá hiệu suất (MAE, MSE, RMSE, R-squared), các mô hình đã cho ra kết quả như sau:

![DanhGia1](assets/DanhGia1.png)
![DanhGia2](assets/DanhGia2.png)

* **🏆 Random Forest Regressor:** Là mô hình **hoạt động xuất sắc nhất**, ghi nhận các chỉ số sai số (MAE, RMSE) thấp nhất và chỉ số tương quan (R-squared) cao nhất, đạt **0.90**.
* **Gradient Boosting & XGBoost:** Đạt hiệu suất ở mức khá, bám sát đường chéo dự đoán thực tế nhưng chưa tối ưu bằng Random Forest đối với riêng bộ dữ liệu này.
* **Linear Regression:** Có hiệu suất thấp nhất do dữ liệu y tế thực tế mang nhiều tính phi tuyến tính (non-linear).

**📌 Data Insights quan trọng thu được:**
* **Hút thuốc (Smoker):** Là yếu tố có trọng số ảnh hưởng lớn nhất đến chi phí bảo hiểm. Nhóm người hút thuốc có mức phí y tế cao vọt và tạo thành một cụm biệt lập hoàn toàn so với nhóm không hút thuốc trên biểu đồ phân tán.
* **Chỉ số BMI & Tuổi tác:** Có sự tương quan thuận với chi phí bảo hiểm. Đặc biệt, những người có BMI cao (>30) kết hợp với thói quen hút thuốc sẽ đẩy nguy cơ bệnh lý tăng mạnh, khiến chi phí bảo hiểm bị lũy tiến tăng theo cấp số nhân.
## 📊 Trực quan hóa dữ liệu & Phân tích chuyên sâu (Interactive BI Dashboard)

Bên cạnh việc huấn luyện các mô hình học máy, dự án còn xây dựng một hệ thống Dashboard tương tác gồm **5 trang phân tích chuyên sâu** (*Overview, Correlation, Models, Modellix, Purpose*). Hệ thống cho phép các nhà quản lý rủi ro bảo hiểm và chuyên viên định phí (Actuary) khám phá toàn diện cấu trúc khách hàng, phát hiện các điểm bất thường (outliers), kiểm định tương quan đa biến và mô phỏng kịch bản chi phí theo thời gian thực.

---

### 1. Tổng quan nhân khẩu học & Phát hiện ngoại lai (Overview)
![Overview Dashboard](assets/Overview.PNG)

Trang **Overview** đóng vai trò là bức tranh tổng thể về tập khách hàng tham gia bảo hiểm y tế, kết hợp giữa phân tích phân phối (Distribution) và biểu đồ hộp (Box Plot) để nhận diện rủi ro:

* **Tính cân bằng và đại diện của mẫu dữ liệu:**
  * **Giới tính (`Sex`):** Tỷ lệ khách hàng Nam (`50.52%` – 676 người) và Nữ (`49.48%` – 662 người) gần như ngang bằng, giúp loại bỏ nguy cơ thiên lệch giới tính trong quá trình phân tích và huấn luyện mô hình.
  * **Khu vực địa lý (`Region`):** Khách hàng phân bổ tương đối đồng đều trên 4 vùng tại Mỹ gồm `Southeast` (`27.20%` – 364 người), `Southwest` (`24.29%` – 325 người), `Northwest` (`24.29%` – 325 người) và `Northeast` (`24.22%` – 324 người).
  * **Tình trạng hút thuốc (`Smoker Status`):** Nhóm không hút thuốc chiếm áp đảo với `79.52%` (1,064 người), trong khi nhóm hút thuốc chỉ chiếm `20.48%` (274 người). Tuy chiếm tỷ trọng nhỏ nhưng đây lại là nhóm tạo ra biến động chi phí lớn nhất cho quỹ bảo hiểm.
* **Đặc điểm phân phối các biến định lượng (`Density`):**
  * **Độ tuổi (`Age`):** Trải đều từ 18 đến 64 tuổi, tập trung đông nhất ở nhóm thanh niên mới tham gia thị trường lao động (18–22 tuổi) và duy trì mật độ ổn định ở nhóm trung niên (40–55 tuổi).
  * **Chỉ số khối cơ thể (`BMI`):** Có hình dạng gần giống phân phối chuẩn nhưng đỉnh tập trung ở vùng **25 – 35 kg/m²**, cho thấy phần lớn khách hàng trong tập dữ liệu đang ở ngưỡng thừa cân hoặc béo phì cấp độ 1.
  * **Số người phụ thuộc (`Children`):** Phần lớn hợp đồng bảo hiểm thuộc về người độc thân hoặc gia đình nhỏ có từ 0 đến 2 con; số gia đình có từ 4–5 con chiếm tỷ lệ rất thấp.
* **Phát hiện điểm ngoại lai (`Outliers Detection`):**
  * Biểu đồ Box Plot chỉ ra biến `Age` và `Children` có cấu trúc ổn định, hầu như không có ngoại lai nghiêm trọng.
  * Ngược lại, biến `BMI` xuất hiện nhiều điểm ngoại lai vượt ngưỡng `47` (béo phì nghiêm trọng), và biến mục tiêu `Charges` bị **lệch phải (right-skewed) cực mạnh** với hàng loạt điểm ngoại lai trải dài từ `35,000 USD` lên tới mức trần `63,770 USD`. Điều này trực tiếp lý giải vì sao cần áp dụng phép biến đổi **Box-Cox Transformation** ở bước tiền xử lý trước khi đưa vào mô hình hồi quy.
* **Khả năng tương tác:** Thanh điều hướng bên trái tích hợp 7 bộ lọc động (`Age`, `Charges`, `Children`, `BMI` dạng thanh trượt khoảng giá trị và `Region`, `Sex`, `Smoker` dạng danh sách thả xuống), cho phép khoanh vùng nhanh từng nhóm khách hàng mục tiêu.

---

### 2. Ma trận tương quan đa biến & Phân tầng rủi ro (Correlation Matrix)
![Correlation Matrix](assets/correlation.png)

Trang **Correlation** sử dụng biểu đồ phân tán đa biến (Scatter Plot Matrix) kết hợp phân mã màu theo 4 khu vực địa lý để bóc tách mối quan hệ phi tuyến tính giữa các đặc trưng:

* **Hiện tượng phân tầng 3 dải chi phí theo độ tuổi (`Age vs Charges`):**
  * Thay vì phân bố ngẫu nhiên, dữ liệu tách thành **3 dải xu hướng tuyến tính song song rõ rệt** đi lên theo độ tuổi:
    1. **Dải dưới cùng (`~1,100 – 15,000 USD`):** Nhóm khách hàng không hút thuốc và có chỉ số BMI bình thường. Chi phí tăng nhẹ và ổn định theo tuổi tác.
    2. **Dải giữa (`~15,000 – 30,000 USD`):** Nhóm khách hàng không hút thuốc nhưng có vấn đề về cân nặng/bệnh lý nền, hoặc nhóm hút thuốc trẻ tuổi có chỉ số BMI thấp.
    3. **Dải trên cùng (`~32,000 – 63,770 USD`):** Nhóm rủi ro kép — vừa hút thuốc lá vừa có chỉ số BMI cao. Mức phí của nhóm này cao gấp **3 đến 4 lần** so với nhóm khỏe mạnh ở cùng độ tuổi.
* **Hiệu ứng cộng hưởng giữa `BMI` và `Smoker` (`BMI vs Charges`):**
  * Khi chỉ số `BMI < 30`, chi phí bảo hiểm phần lớn giữ ở mức thấp (`< 15,000 USD`) ngay cả khi chỉ số BMI nhích tăng.
  * Tuy nhiên, ngay khi vượt qua ngưỡng **BMI = 30 (ngưỡng béo phì)**, biểu đồ xuất hiện một "bước nhảy vọt" thẳng đứng lên vùng `35,000 – 60,000+ USD`. Điều này chứng minh sự tương tác phi tuyến tính mạnh mẽ giữa béo phì và thói quen hút thuốc lên chi phí y tế.
* **Tác động mờ nhạt của yếu tố địa lý và số con:**
  * Các chấm màu đại diện cho 4 khu vực (`Northeast`, `Northwest`, `Southeast`, `Southwest`) đan xen đồng đều trên cả 3 dải chi phí, cho thấy vị trí địa lý không phải là nguyên nhân cốt lõi tạo ra sự chênh lệch giá bảo hiểm mà chủ yếu phụ thuộc vào hồ sơ sức khỏe cá nhân.

---

### 3. Phân tích hồi quy tuyến tính đơn biến (Trend Lines Models)
![Trend Lines Models](assets/models.PNG)

Trang **Models** thiết lập các đường hồi quy tuyến tính (Linear Trend Lines) kèm bảng thông số kiểm định thống kê chi tiết để định lượng mức độ ảnh hưởng độc lập của hai biến số quan trọng nhất:

* **Mô hình 1: Tác động của Độ tuổi lên Chi phí (`Medical Charges vs Policyholder Age`):**
  * **Phương trình xu hướng:** $\text{Charges} = 257.72 \times \text{Age} + 3,165.89$
  * **Ý nghĩa thống kê:** Với `p-value < 0.0001` (`t-value = 11.4531`), mối quan hệ giữa tuổi tác và chi phí bảo hiểm có ý nghĩa thống kê rất cao. Trung bình mỗi năm tuổi tăng thêm làm chi phí bảo hiểm cơ sở tăng khoảng **257.72 USD**.
  * **Hạn chế của hồi quy đơn biến:** Chỉ số `R-Squared = 0.0894` (giải thích được `8.94%` phương sai) cho thấy nếu chỉ dựa vào độ tuổi mà bỏ qua tình trạng hút thuốc và BMI thì sai số dự đoán (`Standard Error = 11,560.3`) sẽ rất lớn.
* **Mô hình 2: Tác động của Chỉ số BMI lên Chi phí (`Medical Charges vs Policyholder BMI`):**
  * **Phương trình xu hướng:** $\text{Charges} = 393.87 \times \text{BMI} + 1,192.94$
  * **Ý nghĩa thống kê:** Hệ số góc đạt `393.87` (`p-value < 0.0001`, `t-value = 7.3966`), nghĩa là mỗi đơn vị BMI tăng thêm kéo theo mức tăng trung bình **393.87 USD** chi phí y tế.
  * **Hàm ý cho việc xây dựng mô hình ML:** Giá trị `R-Squared = 0.0393` khi xét đơn lẻ tiếp tục khẳng định rằng bài toán định phí bảo hiểm không thể giải quyết bằng các quy tắc tuyến tính đơn giản, mà đòi hỏi các thuật toán phi tuyến tính đa biến như **Random Forest** hoặc **Gradient Boosting** (đã nâng độ chính xác $R^2$ lên mức **0.90** ở bước huấn luyện).

---

### 4. Mô hình phân tích tùy chỉnh động (Custom Model - Modellix)
![Custom Model](assets/modellix.PNG)

Trang **Modellix** được thiết kế như một không gian phân tích khám phá mở (Self-Service Analytics) dành cho người dùng cuối:

* **Tùy biến chiều dữ liệu (`X Axis` & `Color of Category`):** Cho phép người dùng tự do thay đổi biến độc lập trên trục hoành (`Age`, `BMI`, `Children`) và tiêu chí phân nhóm màu sắc (`Region`, `Smoker`, `Sex`) ngay trên giao diện mà không cần chỉnh sửa biểu đồ gốc.
* **Ứng dụng thực tiễn:** Hỗ trợ chuyên viên thẩm định nhanh chóng kiểm tra các giả thuyết cụ thể (ví dụ: *so sánh mức độ phân tán chi phí theo độ tuổi giữa nhóm hút thuốc tại khu vực Southeast so với các vùng khác*) chỉ bằng hai thao tác chọn bộ lọc.

---

### 5. Bối cảnh dự án & Bảng tra cứu dữ liệu chi tiết (Purpose & Dataset Details)
![Project Purpose](assets/goal.PNG)

Trang **Purpose** đóng vai trò là tài liệu hướng dẫn (Data Dictionary) và công cụ tra cứu dữ liệu thô trực tiếp trên Dashboard:

* **Chuẩn hóa định nghĩa nghiệp vụ:** Cung cấp đầy đủ mô tả về mục tiêu dự án và giải thích rõ ý nghĩa, đơn vị đo lường của 7 trường dữ liệu (`Age`, `Sex`, `BMI` kèm ngưỡng chuẩn `18.5 – 24.9`, `Smoker Status`, `Children`, `Region of Residence`, `Charges`) giúp người đọc không chuyên về kỹ thuật vẫn dễ dàng nắm bắt báo cáo.
* **Bảng tổng hợp phân cấp (Hierarchical Summary Table):** Tổ chức dữ liệu dạng cây phân nhóm theo trình tự `Region` → `Sex` → `Age` → `Smoker`, hiển thị tổng hợp các chỉ số `BMI`, `Charges` và `Children` cho từng phân khúc nhỏ. Bảng này giúp bộ phận nghiệp vụ đối chiếu số liệu thực tế của từng nhóm hồ sơ khách hàng cụ thể khi cần thẩm định hợp đồng.

## 🚀 Triển khai ứng dụng (Web App)
Mô hình Random Forest tốt nhất được dùng để tích hợp vào ứng dụng web.
* Ứng dụng cung cấp giao diện trực quan, cho phép người dùng nhập các thông số cá nhân (Tuổi, BMI, Giới tính, Tình trạng hút thuốc...).
* Hệ thống sẽ xử lý và hiển thị ngay lập tức con số ước tính về chi phí bảo hiểm dự kiến.

![Streamlit App Preview](assets/web.png)

## 📂 Cấu trúc thư mục (Repository Structure)
```text
├── Dataset/
│   └── medical_insurance.csv    
├── notebooks/
│   └── Preprocessing &EDA & Training Models.ipynb          # File source code chính (Data Processing & EDA & Training Models)
├── assets/                  # Hình ảnh minh họa 
└── README.md
