"""Giao diện desktop Tkinter cho ứng dụng nhận dạng CAPTCHA."""

from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Optional

from PIL import Image, ImageTk

from src.predictor import CaptchaPredictor, DEFAULT_MODEL_PATH


class CaptchaApp:
    """Ứng dụng giao diện người dùng để kiểm thử và đánh giá nhận dạng CAPTCHA theo thư mục."""

    SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg")

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Nhận Dạng CAPTCHA - CRNN CTC")
        self.root.geometry("1100x480")
        self.root.configure(bg="#f0f0f0")

        self.image_files: list[Path] = []
        self.current_idx = 0
        self.results: list[tuple[str, bool]] = []
        self.wrong_indices: list[int] = []
        self.current_wrong_ptr = 0
        self.is_processing = False

        self.predictor: Optional[CaptchaPredictor] = None
        self.model_error: Optional[str] = None
        try:
            self.predictor = CaptchaPredictor(DEFAULT_MODEL_PATH)
        except Exception as exc:
            self.model_error = str(exc)

        self.setup_gui()

        if self.model_error:
            messagebox.showerror("Lỗi tải mô hình", self.model_error)

    def setup_gui(self) -> None:
        """Khởi tạo các thành phần giao diện."""
        header_frame = tk.Frame(self.root, bg="#f0f0f0")
        header_frame.pack(fill="x", padx=25, pady=15)

        tk.Label(
            header_frame,
            text="NHẬN DẠNG CAPTCHA",
            font=("Arial", 24, "bold"),
            fg="#1565c0",
            bg="#f0f0f0",
        ).pack(side="left")

        self.load_btn = tk.Button(
            header_frame,
            text="Chọn thư mục ảnh",
            bg="#1565c0",
            fg="white",
            font=("Arial", 11, "bold"),
            relief="flat",
            padx=15,
            pady=6,
            command=self.load_folder,
        )
        self.load_btn.pack(side="right")

        main_container = tk.Frame(self.root, bg="#f0f0f0")
        main_container.pack(fill="both", expand=True, padx=25)

        left_col = tk.Frame(main_container, bg="#f0f0f0")
        left_col.pack(side="left", fill="both", expand=True)

        self.status_label = tk.Label(
            left_col, text="Ảnh .../...", bg="#f0f0f0", font=("Arial", 13)
        )
        self.status_label.pack(anchor="e")

        self.canvas = tk.Canvas(
            left_col,
            bg="#eeeeee",
            height=280,
            highlightthickness=2,
            highlightbackground="#bbbbbb",
        )
        self.canvas.pack(fill="x", pady=(5, 0), padx=10)

        nav_frame = tk.Frame(left_col, bg="#f0f0f0")
        nav_frame.pack(fill="x", padx=10, pady=15)

        tk.Button(
            nav_frame, text="« Trước", font=("Arial", 10), width=10, command=self.prev_image
        ).pack(side="left")

        go_frame = tk.Frame(nav_frame, bg="#f0f0f0")
        go_frame.pack(side="left", expand=True)
        tk.Label(
            go_frame, text="Đi đến ảnh số:", font=("Arial", 10), bg="#f0f0f0"
        ).pack(side="left")
        self.jump_entry = tk.Entry(go_frame, width=8, font=("Arial", 10), justify="center")
        self.jump_entry.pack(side="left", padx=5)
        tk.Button(
            go_frame, text="Đi", font=("Arial", 9), width=5, command=self.jump_to
        ).pack(side="left")

        tk.Button(
            nav_frame, text="Sau »", font=("Arial", 10), width=10, command=self.next_image
        ).pack(side="right")

        right_col = tk.Frame(main_container, bg="#f0f0f0", width=350)
        right_col.pack(side="right", fill="both", padx=(30, 0))
        right_col.pack_propagate(False)

        tk.Label(
            right_col,
            text="Kết quả nhận dạng hiện tại:",
            bg="#f0f0f0",
            font=("Arial", 12, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 5))

        res_frame = tk.Frame(right_col, bg="#f0f0f0")
        res_frame.grid(row=1, column=0, sticky="ew", pady=(0, 20))

        self.result_entry = tk.Entry(
            res_frame, font=("Arial", 20), bd=2, relief="solid", state="readonly"
        )
        self.result_entry.pack(side="left", fill="x", expand=True)

        self.correct_label = tk.Label(
            res_frame,
            text="(Đúng/Sai)",
            fg="#777777",
            bg="#f0f0f0",
            font=("Arial", 11, "bold"),
        )
        self.correct_label.pack(side="left", padx=(10, 0))

        summary_box = tk.Frame(
            right_col, bg="#f1f8e9", highlightthickness=1, highlightbackground="#c8e6c9"
        )
        summary_box.grid(row=2, column=0, sticky="ew", pady=(0, 20), ipady=10)

        tk.Label(
            summary_box,
            text="TỔNG KẾT SAU KHI XỬ LÝ",
            bg="#f1f8e9",
            font=("Arial", 13, "bold"),
        ).pack(pady=(5, 10))

        self.stats_labels: dict[str, tk.Label] = {}
        for key in [
            "Đã xử lý xong",
            "Độ chính xác",
            "Tổng thời gian xử lý",
            "Thời gian trung bình",
        ]:
            lbl = tk.Label(
                summary_box, text=f"{key}: ...", bg="#f1f8e9", font=("Arial", 11), anchor="w"
            )
            lbl.pack(padx=15, fill="x", pady=2)
            self.stats_labels[key] = lbl

        self.process_btn = tk.Button(
            right_col,
            text="Xử lý",
            bg="#4472c4",
            fg="white",
            font=("Arial", 12, "bold"),
            height=1,
            width=20,
            relief="flat",
            command=self.process_all,
            state="normal" if self.predictor else "disabled",
        )
        self.process_btn.grid(row=3, column=0, sticky="ew", pady=4)

        self.wrong_btn = tk.Button(
            right_col,
            text="Xem ảnh sai",
            bg="#d32f2f",
            fg="white",
            font=("Arial", 12, "bold"),
            height=1,
            width=20,
            relief="flat",
            command=self.view_next_wrong,
            state="disabled",
        )
        self.wrong_btn.grid(row=4, column=0, sticky="ew", pady=4)

    def load_folder(self) -> None:
        """Chọn thư mục chứa ảnh CAPTCHA để nạp vào danh sách."""
        if self.is_processing:
            return
        default_dir = Path(__file__).resolve().parent.parent / "samples"
        folder = filedialog.askdirectory(
            initialdir=str(default_dir) if default_dir.exists() else None
        )
        if not folder:
            return

        folder_path = Path(folder)
        files = sorted(
            p
            for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
        if not files:
            messagebox.showwarning("Cảnh báo", "Không tìm thấy ảnh hợp lệ trong thư mục!")
            return

        self.image_files = files
        self.current_idx = 0
        self.results = []
        self.wrong_indices = []
        self.current_wrong_ptr = 0
        self.wrong_btn.config(state="disabled", text="Xem ảnh sai")
        self.update_status()
        self.show_image()

    def show_image(self) -> None:
        """Hiển thị ảnh hiện tại và kết quả dự đoán (nếu đã xử lý)."""
        if not self.image_files:
            return
        path = self.image_files[self.current_idx]
        try:
            with Image.open(path) as pil_img:
                preview = pil_img.copy()
            preview.thumbnail((600, 280), Image.Resampling.LANCZOS)
            tk_img = ImageTk.PhotoImage(preview)
            self.canvas.delete("all")
            self.canvas.create_image(10, 10, anchor="nw", image=tk_img)
            self.canvas.image = tk_img
        except OSError as exc:
            self.canvas.delete("all")
            messagebox.showerror("Lỗi đọc ảnh", f"Không thể mở ảnh {path.name}: {exc}")

        self.update_status()

        self.result_entry.config(state="normal")
        self.result_entry.delete(0, tk.END)
        if len(self.results) > self.current_idx:
            pred_text, is_correct = self.results[self.current_idx]
            self.result_entry.insert(0, pred_text)
            self.correct_label.config(
                text="(Đúng)" if is_correct else "(Sai)",
                fg="#2e8b57" if is_correct else "#d32f2f",
            )
        else:
            self.correct_label.config(text="(Đúng/Sai)", fg="#777777")
        self.result_entry.config(state="readonly")

    def update_status(self) -> None:
        """Cập nhật chỉ số ảnh đang xem."""
        if self.image_files:
            self.status_label.config(
                text=f"Ảnh {self.current_idx + 1}/{len(self.image_files)}"
            )

    def prev_image(self) -> None:
        if self.current_idx > 0:
            self.current_idx -= 1
            self.show_image()

    def next_image(self) -> None:
        if self.current_idx < len(self.image_files) - 1:
            self.current_idx += 1
            self.show_image()

    def jump_to(self) -> None:
        """Chuyển nhanh tới số thứ tự ảnh người dùng nhập."""
        if not self.image_files:
            return
        try:
            num = int(self.jump_entry.get().strip())
        except ValueError:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập số thứ tự hợp lệ.")
            return
        if 1 <= num <= len(self.image_files):
            self.current_idx = num - 1
            self.show_image()
        else:
            messagebox.showwarning(
                "Cảnh báo", f"Số thứ tự phải nằm trong khoảng 1 đến {len(self.image_files)}."
            )

    def view_next_wrong(self) -> None:
        """Chuyển lần lượt qua các ảnh mô hình dự đoán sai."""
        if not self.wrong_indices:
            return
        self.current_idx = self.wrong_indices[self.current_wrong_ptr]
        self.show_image()
        self.wrong_btn.config(
            text=f"Ảnh sai: {self.current_wrong_ptr + 1}/{len(self.wrong_indices)}"
        )
        self.current_wrong_ptr = (self.current_wrong_ptr + 1) % len(self.wrong_indices)

    def process_all(self) -> None:
        """Khởi chạy suy luận toàn bộ thư mục trên luồng nền để tránh treo giao diện."""
        if not self.image_files or not self.predictor or self.is_processing:
            return

        self.is_processing = True
        self.process_btn.config(state="disabled", text="Đang xử lý...")
        self.load_btn.config(state="disabled")
        self.wrong_btn.config(state="disabled")

        files_snapshot = list(self.image_files)
        worker = threading.Thread(
            target=self._run_batch_inference, args=(files_snapshot,), daemon=True
        )
        worker.start()

    def _run_batch_inference(self, files: list[Path]) -> None:
        """Chạy suy luận lần lượt trên luồng phụ và đẩy kết quả về luồng UI."""
        assert self.predictor is not None
        total = len(files)
        start_time = time.perf_counter()
        correct = 0
        results: list[tuple[str, bool]] = []
        wrong_indices: list[int] = []

        for idx, path in enumerate(files):
            try:
                pred_text, _ = self.predictor.predict(path)
                true_label = path.stem
                is_correct = pred_text.lower() == true_label.lower()
                if is_correct:
                    correct += 1
                else:
                    wrong_indices.append(idx)
                results.append((pred_text, is_correct))
            except Exception:
                results.append(("ERROR", False))
                wrong_indices.append(idx)

            if (idx + 1) % 10 == 0 or idx + 1 == total:
                self.root.after(
                    0,
                    lambda done=idx + 1, n=total: self.status_label.config(
                        text=f"Đang xử lý {done}/{n}..."
                    ),
                )

        total_time = time.perf_counter() - start_time
        self.root.after(
            0, lambda: self._finish_batch_inference(results, wrong_indices, correct, total_time)
        )

    def _finish_batch_inference(
        self,
        results: list[tuple[str, bool]],
        wrong_indices: list[int],
        correct: int,
        total_time: float,
    ) -> None:
        """Cập nhật giao diện sau khi suy luận hoàn tất."""
        total = len(results)
        avg_time = total_time / total if total > 0 else 0.0
        accuracy = (correct / total) * 100 if total > 0 else 0.0

        self.results = results
        self.wrong_indices = wrong_indices
        self.is_processing = False
        self.process_btn.config(state="normal", text="Xử lý")
        self.load_btn.config(state="normal")

        self.stats_labels["Đã xử lý xong"].config(text=f"Đã xử lý xong: {total} ảnh")
        self.stats_labels["Độ chính xác"].config(text=f"Độ chính xác: {accuracy:.2f}%")
        self.stats_labels["Tổng thời gian xử lý"].config(
            text=f"Tổng thời gian xử lý: {total_time:.2f} giây"
        )
        self.stats_labels["Thời gian trung bình"].config(
            text=f"Thời gian trung bình: {avg_time:.3f} giây/ảnh"
        )

        if self.wrong_indices:
            self.current_wrong_ptr = 0
            self.wrong_btn.config(
                state="normal", text=f"Xem ảnh sai ({len(self.wrong_indices)})"
            )
        else:
            self.wrong_btn.config(state="disabled", text="Không có ảnh sai")

        self.current_idx = 0
        self.show_image()
        messagebox.showinfo("Hoàn tất", f"Độ chính xác: {accuracy:.2f}% ({correct}/{total} ảnh)")


def main() -> None:
    """Điểm khởi chạy giao diện Tkinter."""
    root = tk.Tk()
    CaptchaApp(root)
    root.mainloop()
