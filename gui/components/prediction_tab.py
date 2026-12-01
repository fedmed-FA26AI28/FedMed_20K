"""Image classification workspace; UI updates stay on the Tk main thread."""

import queue
import sys
import threading
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
from PIL import Image, ImageOps

from gui import theme as T
from gui.runners.prediction_runner import PredictionRunner
from utils.prediction_metadata import read_prediction_metadata


class PredictionTab(ctk.CTkScrollableFrame):
    def __init__(self, master, get_python=None, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.get_python = get_python or (lambda: sys.executable)
        self.runner = PredictionRunner()
        self.metadata = None
        self.image_path = None
        self.checkpoint_path = None
        self.result = None
        self._preview = None
        self._busy = False
        self._closed = False
        self._events = queue.SimpleQueue()
        self._controls = []
        self._build()
        self._poll_id = self.after(100, self._poll)

    def _label(self, parent, text, size=12, color=None, bold=False, **kwargs):
        return ctk.CTkLabel(parent, text=text, text_color=color or T.TEXT,
                            font=ctk.CTkFont(size=size, weight="bold" if bold else "normal"), **kwargs)

    def _button(self, parent, text, command, **kwargs):
        button = ctk.CTkButton(parent, text=text, command=command, height=34,
                              fg_color=T.PRIMARY, hover_color=T.PRIMARY_HOVER,
                              text_color=T.ON_ACCENT, **kwargs)
        self._controls.append(button)
        return button

    def _build(self):
        self._label(self, "Medical image classification", size=23, bold=True).pack(anchor="w", pady=(8, 2))
        self._label(self, "Choose a complete model and an image from the matching dataset.", color=T.MUTED).pack(anchor="w", pady=(0, 12))
        model_card = ctk.CTkFrame(self, fg_color=T.PANEL, border_width=1, border_color=T.BORDER)
        model_card.pack(fill="x", pady=(0, 12))
        self._label(model_card, "1  MODEL CHECKPOINT", size=11, bold=True, color=T.ACCENT).pack(anchor="w", padx=16, pady=(12, 6))
        row = ctk.CTkFrame(model_card, fg_color="transparent")
        row.pack(fill="x", padx=16)
        self.checkpoint_entry = ctk.CTkEntry(row, placeholder_text="Select final_model.pth", height=34)
        self.checkpoint_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.checkpoint_entry.bind("<Return>", lambda _event: self.load_checkpoint(self.checkpoint_entry.get()))
        self._controls.append(self.checkpoint_entry)
        self._button(row, "Browse model", self._browse_checkpoint, width=120).pack(side="left", padx=(0, 6))
        self._button(row, "Load", lambda: self.load_checkpoint(self.checkpoint_entry.get()), width=65).pack(side="left")
        self.model_info = self._label(model_card, "No model selected", anchor="w", justify="left", color=T.MUTED, wraplength=790)
        self.model_info.pack(fill="x", padx=16, pady=(8, 4))
        self._label(model_card, "FedBNS / FedBN: choose a site's final model with its matching .metadata.json file.",
                    color=T.MUTED, anchor="w", justify="left", wraplength=790).pack(fill="x", padx=16, pady=(0, 12))

        columns = ctk.CTkFrame(self, fg_color="transparent")
        columns.pack(fill="both", expand=True)
        columns.grid_columnconfigure(0, weight=1, uniform="predict")
        columns.grid_columnconfigure(1, weight=1, uniform="predict")
        columns.grid_rowconfigure(0, weight=1)
        image_card = ctk.CTkFrame(columns, fg_color=T.PANEL, border_width=1, border_color=T.BORDER)
        image_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self._label(image_card, "2  INPUT IMAGE", size=11, bold=True, color=T.ACCENT).pack(anchor="w", padx=16, pady=(12, 8))
        image_row = ctk.CTkFrame(image_card, fg_color="transparent")
        image_row.pack(fill="x", padx=16)
        self.image_entry = ctk.CTkEntry(image_row, placeholder_text="PNG, JPEG, TIFF or BMP", height=34)
        self.image_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.image_entry.bind("<Return>", lambda _event: self.load_image(self.image_entry.get()))
        self._controls.append(self.image_entry)
        self._button(image_row, "Browse image", self._browse_image, width=110).pack(side="left")
        self.preview_box = ctk.CTkFrame(image_card, fg_color=T.SURFACE, height=265)
        self.preview_box.pack(fill="both", expand=True, padx=16, pady=12)
        self.preview_box.pack_propagate(False)
        self.preview_label = self._label(self.preview_box, "Image preview", color=T.MUTED)
        self.preview_label.place(relx=.5, rely=.5, anchor="center")
        self.image_info = self._label(image_card, "Select a benchmark image to begin.", color=T.MUTED, anchor="w", wraplength=350)
        self.image_info.pack(fill="x", padx=16, pady=(0, 8))
        self.predict_button = self._button(image_card, "Predict image", self._start, state="disabled")
        self.predict_button.pack(fill="x", padx=16, pady=(0, 14))

        result_card = ctk.CTkFrame(columns, fg_color=T.PANEL, border_width=1, border_color=T.BORDER)
        result_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self._label(result_card, "3  PREDICTION", size=11, bold=True, color=T.ACCENT).pack(anchor="w", padx=16, pady=(12, 8))
        self.predicted_label = self._label(result_card, "Awaiting prediction", size=21, bold=True, anchor="w", wraplength=350)
        self.predicted_label.pack(fill="x", padx=16)
        self.result_context = self._label(result_card, "All dataset classes will appear below.", color=T.MUTED, anchor="w", justify="left", wraplength=350)
        self.result_context.pack(fill="x", padx=16, pady=(4, 10))
        self.score_list = ctk.CTkScrollableFrame(result_card, fg_color=T.SURFACE)
        self.score_list.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self._label(self.score_list, "Load a model and choose an image.", color=T.MUTED).pack(pady=24)
        self.progress = ctk.CTkProgressBar(self, mode="indeterminate", height=3, progress_color=T.ACCENT)
        self.status = self._label(self, "Ready · CPU inference", color=T.MUTED, anchor="w", justify="left", wraplength=850)
        self.status.pack(fill="x", pady=(10, 3))
        self._label(self, "Research demonstration. Class scores are uncalibrated model probabilities.", color=T.MUTED,
                    anchor="w", wraplength=850).pack(fill="x")

    @staticmethod
    def _path(value):
        return Path(str(value).strip().strip('"')).expanduser().resolve()

    @staticmethod
    def _entry(entry, value):
        entry.delete(0, "end")
        entry.insert(0, str(value))

    def _clear_result(self):
        self.result = None
        self.predicted_label.configure(text="Awaiting prediction")
        self.result_context.configure(text="All dataset classes will appear below.")
        for child in self.score_list.winfo_children():
            child.destroy()

    def _browse_checkpoint(self):
        path = filedialog.askopenfilename(parent=self, title="Choose a complete final model",
                                          filetypes=[("PyTorch model", "*.pth"), ("All files", "*")])
        if path:
            self.load_checkpoint(path)

    def load_checkpoint(self, path):
        if self._busy:
            return
        self._clear_result()
        self.metadata = self.checkpoint_path = None
        try:
            path = self._path(path)
            self._entry(self.checkpoint_entry, path)
            metadata = read_prediction_metadata(path)
            self.metadata, self.checkpoint_path = metadata, path
            name = metadata["dataset"].replace("mnist", "MNIST")
            strategy = metadata.get("strategy", metadata["bn_policy"])
            method = {"fedbns": "FedBNS", "fedbn": "FedBN", "fedavg": "FedAvg",
                      "scaffold": "SCAFFOLD", "centralized": "Centralized"}.get(strategy, strategy)
            context = self._model_context(metadata)
            selection = metadata["checkpoint_selection"].replace("_", " ")
            round_info = f" · Round {metadata['checkpoint_round']}" if metadata.get("checkpoint_round") is not None else ""
            text = f"{name} · {metadata['image_size']} × {metadata['image_size']} · {metadata['num_classes']} classes{round_info}\n{method} · {context} · {selection}"
            if metadata.get("synthetic_test"):
                text += "\nSynthetic test checkpoint — not an experiment result"
            self.model_info.configure(text=text, text_color=T.TEXT)
            self.status.configure(text="Model selected. Choose an image from the same dataset.", text_color=T.MUTED)
        except (ValueError, OSError) as exc:
            self.model_info.configure(text="Model could not be loaded", text_color=T.ERROR)
            self.status.configure(text=str(exc), text_color=T.ERROR)
        self._update_ready()

    def _browse_image(self):
        path = filedialog.askopenfilename(parent=self, title="Choose a medical benchmark image",
                                          filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*")])
        if path:
            self.load_image(path)

    def load_image(self, path):
        if self._busy:
            return
        self._clear_result()
        self.image_path = None
        self.preview_label.configure(image=None, text="Image preview")
        try:
            path = self._path(path)
            self._entry(self.image_entry, path)
            with Image.open(path) as source:
                dimensions = source.size
                preview = ImageOps.contain(source.convert("RGB"), (260, 260))
            self._preview = ctk.CTkImage(preview, size=preview.size)
            self.preview_label.configure(image=self._preview, text="")
            self.image_path = path
            self.image_info.configure(text=f"{path.name} · {dimensions[0]} × {dimensions[1]} px")
            self.status.configure(text="Ready to predict" if self.metadata else "Image selected. Load a model to continue.", text_color=T.MUTED)
        except (ValueError, OSError) as exc:
            self.image_info.configure(text="Image could not be opened")
            self.status.configure(text=str(exc), text_color=T.ERROR)
        self._update_ready()

    @staticmethod
    def _model_context(metadata):
        if metadata["bn_policy"] == "client_local":
            return f"Federated shared weights · Site {metadata['client_id']} normalization"
        if metadata["bn_policy"] == "centralized":
            return "Centralized model"
        return "Global federated model"

    def _update_ready(self):
        ready = self.metadata is not None and self.image_path is not None and not self._busy
        self.predict_button.configure(state="normal" if ready else "disabled")

    def _start(self):
        if self._busy:
            return
        # Apply paths typed into the entries before starting the worker.
        self.load_checkpoint(self.checkpoint_entry.get())
        model_error = self.status.cget("text") if self.metadata is None else None
        if model_error:
            return
        self.load_image(self.image_entry.get())
        if self.metadata is None or self.image_path is None:
            return
        python = self.get_python()
        checkpoint, image = self.checkpoint_path, self.image_path
        self._busy = True
        for control in self._controls:
            control.configure(state="disabled")
        self.progress.pack(fill="x", before=self.status, pady=(8, 0))
        self.progress.start()
        self.status.configure(text="Loading model and predicting on CPU…", text_color=T.ACCENT)

        def work():
            try:
                self._events.put((True, self.runner.predict(python, checkpoint, image)))
            except Exception as exc:
                self._events.put((False, str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        if self._closed:
            return
        try:
            success, payload = self._events.get_nowait()
        except queue.Empty:
            pass
        else:
            self._busy = False
            self.progress.stop()
            self.progress.pack_forget()
            for control in self._controls:
                control.configure(state="normal")
            if success:
                self.result = payload
                self.predicted_label.configure(text=payload["label"])
                context = self._model_context(self.metadata)
                self.result_context.configure(text=f"{payload['probability']:.1%} model score\n{context}")
                for score in sorted(payload["scores"], key=lambda row: row["probability"], reverse=True):
                    row = ctk.CTkFrame(self.score_list, fg_color="transparent")
                    row.pack(fill="x", padx=3, pady=(4, 3))
                    self._label(row, score["label"], anchor="w", wraplength=250).pack(side="left", fill="x", expand=True)
                    self._label(row, f"{score['probability']:.1%}", color=T.ACCENT, bold=True).pack(side="right")
                    bar = ctk.CTkProgressBar(self.score_list, height=5, progress_color=T.ACCENT)
                    bar.pack(fill="x", padx=3, pady=(0, 5))
                    bar.set(score["probability"])
                self.status.configure(text=f"Prediction complete · {len(payload['scores'])} classes · CPU", text_color=T.SUCCESS)
            else:
                self.status.configure(text=payload, text_color=T.ERROR)
            self._update_ready()
        self._poll_id = self.after(100, self._poll)

    def close(self):
        self._closed = True
        self.after_cancel(self._poll_id)
        self.runner.close()
