import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import cv2
import numpy as np
import time
from tensorflow import keras

# ==================== CẤU HÌNH KÝ TỰ ====================
# Danh sách 19 ký tự chuẩn của bạn
CHAR_LIST = ['blank', '2', '3', '4', '5', '6', '7', '8', 'b', 'c', 'd', 'e', 'f', 'g', 'm', 'n', 'p', 'w', 'x', 'y']

# ==================== ĐƯỜNG DẪN MÔ HÌNH ====================
MODEL_PATH = r"E:\CAPTCHA\captcha_ocr_prediction_model.keras"

# ==================== TẢI MÔ HÌNH ====================
print("Đang tải mô hình suy luận...")
try:
    prediction_model = keras.models.load_model(MODEL_PATH)
    print("Tải mô hình thành công!")
except Exception as e:
    print(f"Lỗi tải mô hình: {e}")

IMG_WIDTH = 200
IMG_HEIGHT = 50

# ==================== HÀM NHẬN DẠNG  ====================
def predict_captcha(image_path):
    start_time = time.time()

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Không đọc được ảnh")

    img = cv2.bilateralFilter(img, 5, 50, 50)

    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype(np.float32) / 255.0

    img = np.expand_dims(img, axis=-1)
    img = np.transpose(img, (1, 0, 2))  # (200, 50, 1)
    img = np.expand_dims(img, axis=0)

    pred = prediction_model.predict(img, verbose=0)[0]
    pred_argmax = np.argmax(pred, axis=1)

    # Giải mã Greedy chuẩn
    decoded_text = ""
    last_char_idx = -1
    for idx in pred_argmax:
        if idx != 0 and idx != last_char_idx:
            if idx < len(CHAR_LIST):
                decoded_text += CHAR_LIST[idx]
        last_char_idx = idx

    processing_time = time.time() - start_time
    return decoded_text, processing_time

# ==================== GIAO DIỆN GỐC (GIỮ NGUYÊN STYLE) ====================
class CaptchaApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CAPTCHA Recognition - UI Preview")
        self.root.geometry("1100x460")
        self.root.configure(bg="#f0f0f0")

        self.image_files = []
        self.current_idx = 0
        self.results = [] 
        self.wrong_indices = []
        self.current_wrong_ptr = 0

        self.setup_gui()

    def setup_gui(self):
        header_frame = tk.Frame(self.root, bg="#f0f0f0")
        header_frame.pack(fill="x", padx=25, pady=15)

        tk.Label(header_frame, text="NHẬN DẠNG CAPTCHA", font=("Arial", 26, "bold"),
                 fg="#1565c0", bg="#f0f0f0").pack(side="left")

        tk.Button(header_frame, text="Chọn thư mục ảnh", bg="#1565c0", fg="white",
                  font=("Arial", 11, "bold"), relief="flat", padx=15, pady=6,
                  command=self.load_folder).pack(side="right")

        main_container = tk.Frame(self.root, bg="#f0f0f0")
        main_container.pack(fill="both", expand=True, padx=25)

        left_col = tk.Frame(main_container, bg="#f0f0f0")
        left_col.pack(side="left", fill="both", expand=True)

        self.status_label = tk.Label(left_col, text="Ảnh .../...", bg="#f0f0f0", font=("Arial", 13))
        self.status_label.pack(anchor="e")

        self.canvas = tk.Canvas(left_col, bg="#eeeeee", height=280, highlightthickness=2,
                                highlightbackground="#bbbbbb")
        self.canvas.pack(fill="x", pady=(5, 0), padx=10)

        nav_frame = tk.Frame(left_col, bg="#f0f0f0")
        nav_frame.pack(fill="x", padx=10, pady=15)

        tk.Button(nav_frame, text="« Trước", font=("Arial", 10), width=10, command=self.prev_image).pack(side="left")

        go_frame = tk.Frame(nav_frame, bg="#f0f0f0")
        go_frame.pack(side="left", expand=True)
        tk.Label(go_frame, text="Đi đến ảnh số:", font=("Arial", 10), bg="#f0f0f0").pack(side="left")
        self.jump_entry = tk.Entry(go_frame, width=8, font=("Arial", 10), justify="center")
        self.jump_entry.pack(side="left", padx=5)
        tk.Button(go_frame, text="Đi", font=("Arial", 9), width=5, command=self.jump_to).pack(side="left")

        tk.Button(nav_frame, text="Sau »", font=("Arial", 10), width=10, command=self.next_image).pack(side="right")

        right_col = tk.Frame(main_container, bg="#f0f0f0", width=350)
        right_col.pack(side="right", fill="both", padx=(30, 0))
        right_col.pack_propagate(False)

        tk.Label(right_col, text="Kết quả nhận dạng hiện tại:", bg="#f0f0f0",
                 font=("Arial", 12, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 5))

        res_frame = tk.Frame(right_col, bg="#f0f0f0")
        res_frame.grid(row=1, column=0, sticky="ew", pady=(0, 20))

        self.result_entry = tk.Entry(res_frame, font=("Arial", 20), bd=2, relief="solid", state="readonly")
        self.result_entry.pack(side="left", fill="x", expand=True)

        self.correct_label = tk.Label(res_frame, text="(Đúng/Sai)", fg="#777777", bg="#f0f0f0",
                                      font=("Arial", 11, "bold"))
        self.correct_label.pack(side="left", padx=(10, 0))

        summary_box = tk.Frame(right_col, bg="#f1f8e9", highlightthickness=1, highlightbackground="#c8e6c9")
        summary_box.grid(row=2, column=0, sticky="ew", pady=(0, 20), ipady=10)

        tk.Label(summary_box, text="TỔNG KẾT SAU KHI XỬ LÝ", bg="#f1f8e9",
                 font=("Arial", 13, "bold")).pack(pady=(5, 10))

        self.stats_labels = {}
        for key in ["Đã xử lý xong", "Độ chính xác", "Tổng thời gian xử lý", "Thời gian trung bình"]:
            lbl = tk.Label(summary_box, text=f"{key}: ...", bg="#f1f8e9", font=("Arial", 11), anchor="w")
            lbl.pack(padx=15, fill="x", pady=2)
            self.stats_labels[key] = lbl

        tk.Button(right_col, text="Xử lý", bg="#4472c4", fg="white",
                  font=("Arial", 12, "bold"), height=1, width=20, relief="flat",
                  command=self.process_all).grid(row=3, column=0, sticky="ew", pady=4)

        self.wrong_btn = tk.Button(right_col, text="Xem ảnh sai", bg="#ff0000", fg="white",
                                   font=("Arial", 12, "bold"), height=1, width=20, relief="flat",
                                   command=self.view_next_wrong, state="disabled")
        self.wrong_btn.grid(row=4, column=0, sticky="ew", pady=4)

    def load_folder(self):
        folder = filedialog.askdirectory()
        if not folder: return
        self.image_files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.image_files.sort()
        if not self.image_files:
            messagebox.showwarning("Cảnh báo", "Không tìm thấy ảnh!")
            return
        self.current_idx = 0
        self.results = []
        self.wrong_indices = []
        self.current_wrong_ptr = 0
        self.update_status()
        self.show_image()

    def show_image(self):
        if not self.image_files: return
        path = self.image_files[self.current_idx]
        try:
            pil_img = Image.open(path)
            pil_img.thumbnail((600, 280), Image.Resampling.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil_img)
            self.canvas.delete("all")
            self.canvas.create_image(10, 10, anchor="nw", image=tk_img)
            self.canvas.image = tk_img
        except: pass

        self.update_status()

        if self.results and len(self.results) > self.current_idx:
            pred_text, is_correct = self.results[self.current_idx]
            self.result_entry.config(state="normal")
            self.result_entry.delete(0, tk.END)
            self.result_entry.insert(0, pred_text)
            self.result_entry.config(state="readonly")
            self.correct_label.config(text="(Đúng)" if is_correct else "(Sai)",
                                      fg="#2e8b57" if is_correct else "#d32f2f")
        else:
            self.result_entry.config(state="normal")
            self.result_entry.delete(0, tk.END)
            self.result_entry.config(state="readonly")
            self.correct_label.config(text="(Đúng/Sai)", fg="#777777")

    def update_status(self):
        if self.image_files:
            self.status_label.config(text=f"Ảnh {self.current_idx + 1}/{len(self.image_files)}")

    def prev_image(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.show_image()

    def next_image(self):
        if self.current_idx < len(self.image_files) - 1:
            self.current_idx += 1
            self.show_image()

    def jump_to(self):
        try:
            num = int(self.jump_entry.get())
            if 1 <= num <= len(self.image_files):
                self.current_idx = num - 1
                self.show_image()
        except: pass

    def view_next_wrong(self):
        if not self.wrong_indices: return
        target_idx = self.wrong_indices[self.current_wrong_ptr]
        self.current_idx = target_idx
        self.show_image()
        self.current_wrong_ptr = (self.current_wrong_ptr + 1) % len(self.wrong_indices)
        self.wrong_btn.config(text=f"Ảnh sai: {self.current_wrong_ptr + 1}/{len(self.wrong_indices)}")

    def process_all(self):
        if not self.image_files: return
        total = len(self.image_files)
        start_time = time.time()
        correct = 0
        self.results = []
        self.wrong_indices = []

        for i in range(total):
            path = self.image_files[i]
            try:
                pred_text, _ = predict_captcha(path)
                true_label = os.path.splitext(os.path.basename(path))[0]
                is_correct = (pred_text.lower() == true_label.lower())
                if is_correct: correct += 1
                else: self.wrong_indices.append(i)
                self.results.append((pred_text, is_correct))
            except:
                self.results.append(("ERROR", False))
                self.wrong_indices.append(i)

        total_time = time.time() - start_time
        avg_time = total_time / total if total > 0 else 0
        accuracy = (correct / total) * 100 if total > 0 else 0

        self.stats_labels["Đã xử lý xong"].config(text=f"Đã xử lý xong: {total} ảnh")
        self.stats_labels["Độ chính xác"].config(text=f"Độ chính xác: {accuracy:.2f}%")
        self.stats_labels["Tổng thời gian xử lý"].config(text=f"Tổng thời gian xử lý: {total_time:.2f} giây")
        self.stats_labels["Thời gian trung bình"].config(text=f"Thời gian trung bình: {avg_time:.3f} giây/ảnh")

        if self.wrong_indices:
            self.current_wrong_ptr = 0
            self.wrong_btn.config(state="normal", text=f"Xem ảnh sai ({len(self.wrong_indices)})")
        else:
            self.wrong_btn.config(state="disabled", text="Không có ảnh sai")

        self.current_idx = 0
        self.show_image()
        messagebox.showinfo("Hoàn tất", f"Độ chính xác: {accuracy:.2f}%")

if __name__ == "__main__":
    root = tk.Tk()
    app = CaptchaApp(root)
    root.mainloop()