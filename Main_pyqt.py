import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QMessageBox, QSlider, QAction, QMenuBar, QComboBox,
                             QLineEdit, QGridLayout, QSizePolicy)
from PyQt5.QtGui import QPixmap, QImage, QIcon, QIntValidator, QPainter, QBrush, QColor, QPen
from PyQt5.QtCore import Qt, QSize, QPoint, QRect, pyqtSignal
import numpy as np

# Try to import OpenCV, provide an error message if not found
try:
    import cv2
except ImportError:
    QMessageBox.critical(None, "Error", "OpenCV not found. Please install with 'pip install opencv-python'")
    sys.exit(1)

# Custom QLabel to handle mouse events for cropping
class DraggableImageLabel(QLabel):
    crop_selected = pyqtSignal(QRect)
    crop_mode_status = pyqtSignal(bool)
    update_coords_signal = pyqtSignal(QRect)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setCursor(Qt.ArrowCursor) # Default cursor is now an arrow
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.is_cropping = False
        self.crop_rect = QRect()
        self.original_pixmap = None
        self.crop_mode_enabled = False

    def set_crop_mode(self, enabled):
        """Toggles the crop mode and cursor."""
        self.crop_mode_enabled = enabled
        if enabled:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def setPixmap(self, pixmap):
        self.original_pixmap = pixmap
        self.update_display()
    
    def update_display(self):
        if not self.original_pixmap:
            return

        temp_pixmap = self.original_pixmap.copy()
        
        # If cropping, draw the selection rectangle on a temporary pixmap
        if not self.crop_rect.isNull():
            painter = QPainter(temp_pixmap)
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.DashLine))
            painter.setBrush(QBrush(QColor(255, 255, 255, 50)))
            painter.drawRect(self.crop_rect)
            painter.end()
        
        super().setPixmap(temp_pixmap)

    def mousePressEvent(self, event):
        if self.crop_mode_enabled and event.button() == Qt.LeftButton:
            self.start_point = event.pos()
            self.end_point = event.pos()
            self.is_cropping = True
            self.crop_rect = QRect()
    
    def mouseMoveEvent(self, event):
        if self.is_cropping:
            self.end_point = event.pos()
            self.crop_rect = QRect(self.start_point, self.end_point).normalized()
            self.update_display()
            self.update_coords_signal.emit(self.crop_rect)
        elif self.crop_mode_enabled:
             # Even if not dragging, show cursor position for precision
             current_pos = event.pos()
             self.update_coords_signal.emit(QRect(current_pos.x(), current_pos.y(), 0, 0))


    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.is_cropping:
            self.is_cropping = False
            self.end_point = event.pos()
            self.crop_rect = QRect(self.start_point, self.end_point).normalized()
            
            # Emit the selected rectangle
            self.crop_selected.emit(self.crop_rect)
            
            self.update_display()
            self.update_coords_signal.emit(self.crop_rect)
    
    def clear_crop_rect(self):
        self.crop_rect = QRect()
        self.update_display()
        self.update_coords_signal.emit(self.crop_rect)


class GimpCloneApp(QMainWindow):
    """
    A simplified GIMP-like image editing application with a modern UI.

    This application uses PyQt5 for the GUI and the OpenCV library for
    all image processing operations. It features:
    - A dark-themed, responsive user interface.
    - File operations: Open and Save.
    - Basic image adjustments: Brightness, Contrast.
    - A variety of blur filters from OpenCV with a slider to control kernel size.
    - Canny Edge Detection with adjustable thresholds.
    - **Manual, cursor-driven cropping with a visual overlay and real-time coordinates.**
    - A reset button to revert all changes.
    """
    def __init__(self):
        """Initializes the main window and UI components."""
        super().__init__()

        self.setWindowTitle("Responsive GIMP-like Image Editor with Manual Crop")
        self.setMinimumSize(800, 600)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2c2f33;
                color: #ffffff;
            }
            QPushButton {
                background-color: #7289da;
                color: white;
                border-radius: 8px;
                padding: 10px;
                font-size: 14px;
            }
            QPushButton#openButton {
                font-size: 20px;
                padding: 20px;
            }
            QPushButton:hover {
                background-color: #677bc4;
            }
            QLabel {
                color: #ffffff;
                font-size: 16px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #4f545c;
                height: 8px;
                background: #4f545c;
                margin: 2px 0;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #99aab5;
                border: 1px solid #7289da;
                width: 18px;
                margin: -2px 0;
                border-radius: 9px;
            }
            QMenuBar {
                background-color: #23272a;
                color: #ffffff;
            }
            QMenuBar::item {
                background-color: #23272a;
                color: #ffffff;
            }
            QMenuBar::item:selected {
                background-color: #7289da;
            }
            QMenu {
                background-color: #2c2f33;
                color: #ffffff;
                border: 1px solid #4f545c;
            }
            QMenu::item:selected {
                background-color: #7289da;
            }
        """)

        # --- Variables to store image data ---
        self.original_image_cv = None
        self.current_image_cv = None
        
        # Store state for non-destructive editing
        self.is_grayscale = False
        self.crop_params = None  # (x, y, width, height)
        self.is_edge_filtered = False

        # --- UI Setup ---
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # Image Display Area (on the left) - now responsive
        self.image_display_container = QWidget()
        self.image_display_layout = QVBoxLayout(self.image_display_container)
        self.image_display_layout.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.image_display_container, 3)

        # "Open Image" Button (initially visible)
        self.open_button = QPushButton("Open an Image")
        self.open_button.setObjectName("openButton")
        self.open_button.clicked.connect(self.open_image)
        self.image_display_layout.addWidget(self.open_button)

        # Image Label (initially hidden) - now a custom DraggableImageLabel
        self.image_label = DraggableImageLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px dashed #4f545c; background-color: #23272a;")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.hide()
        self.image_display_layout.addWidget(self.image_label)
        
        # Connect resize event to display_image
        self.image_label.resizeEvent = self.on_resize_image_label
        self.image_label.crop_selected.connect(self.handle_crop_selection)
        self.image_label.update_coords_signal.connect(self.update_crop_coords_display)


        # Tools/Controls Area (on the right)
        self.tools_widget = QWidget()
        tools_layout = QVBoxLayout(self.tools_widget)
        main_layout.addWidget(self.tools_widget, 1)

        # --- Create a menu bar ---
        self.create_menu_bar()

        # --- Create tool controls ---
        self.create_tool_controls(tools_layout)

    def create_menu_bar(self):
        """Creates the menu bar for file operations."""
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")
        
        open_action = QAction("Open...", self)
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        save_action = QAction("Save As...", self)
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

    def create_tool_controls(self, layout):
        """Creates buttons and sliders for image adjustments."""
        
        layout.addWidget(QLabel("Image Adjustments:"))
        
        brightness_control_layout = QHBoxLayout()
        brightness_label = QLabel("Brightness")
        self.brightness_value_label = QLabel("100%")
        brightness_control_layout.addWidget(brightness_label)
        brightness_control_layout.addStretch()
        brightness_control_layout.addWidget(self.brightness_value_label)
        layout.addLayout(brightness_control_layout)
        
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(1, 200)
        self.brightness_slider.setValue(100)
        self.brightness_slider.setSingleStep(1)
        self.brightness_slider.valueChanged.connect(self.apply_adjustments)
        layout.addWidget(self.brightness_slider)

        contrast_control_layout = QHBoxLayout()
        contrast_label = QLabel("Contrast")
        self.contrast_value_label = QLabel("100%")
        contrast_control_layout.addWidget(contrast_label)
        contrast_control_layout.addStretch()
        contrast_control_layout.addWidget(self.contrast_value_label)
        layout.addLayout(contrast_control_layout)

        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(1, 200)
        self.contrast_slider.setValue(100)
        self.contrast_slider.setSingleStep(1)
        self.contrast_slider.valueChanged.connect(self.apply_adjustments)
        layout.addWidget(self.contrast_slider)

        self.grayscale_button = QPushButton("Toggle Grayscale")
        self.grayscale_button.setCheckable(True)
        self.grayscale_button.clicked.connect(self.apply_grayscale)
        layout.addWidget(self.grayscale_button)
        
        layout.addWidget(QLabel("Blur Filters:"))
        self.blur_type_combobox = QComboBox()
        self.blur_type_combobox.addItems(["None", "Average Blur", "Gaussian Blur", "Median Blur", "Bilateral Filter"])
        self.blur_type_combobox.setStyleSheet("QComboBox {padding: 5px; font-size: 14px; border-radius: 8px; background-color: #4f545c; color: white;}")
        layout.addWidget(self.blur_type_combobox)

        blur_radius_control_layout = QHBoxLayout()
        blur_radius_label = QLabel("Radius")
        self.blur_value_label = QLabel("0")
        blur_radius_control_layout.addWidget(blur_radius_label)
        blur_radius_control_layout.addStretch()
        blur_radius_control_layout.addWidget(self.blur_value_label)
        layout.addLayout(blur_radius_control_layout)

        self.blur_radius_slider = QSlider(Qt.Horizontal)
        self.blur_radius_slider.setRange(0, 20)
        self.blur_radius_slider.setValue(0)
        self.blur_radius_slider.setSingleStep(1)
        self.blur_radius_slider.valueChanged.connect(self.apply_blur_filter)
        self.blur_type_combobox.currentTextChanged.connect(lambda: self.apply_blur_filter(self.blur_radius_slider.value()))
        layout.addWidget(self.blur_radius_slider)

        layout.addWidget(QLabel("Edge Detection (Canny):"))
        self.edge_detect_button = QPushButton("Toggle Canny Edge")
        self.edge_detect_button.setCheckable(True)
        self.edge_detect_button.clicked.connect(self.apply_edge_filter)
        layout.addWidget(self.edge_detect_button)

        edge_threshold_layout = QHBoxLayout()
        edge_threshold_label = QLabel("Low Threshold")
        self.edge_low_value_label = QLabel("50")
        edge_threshold_layout.addWidget(edge_threshold_label)
        edge_threshold_layout.addStretch()
        edge_threshold_layout.addWidget(self.edge_low_value_label)
        layout.addLayout(edge_threshold_layout)

        self.edge_low_slider = QSlider(Qt.Horizontal)
        self.edge_low_slider.setRange(0, 255)
        self.edge_low_slider.setValue(50)
        self.edge_low_slider.valueChanged.connect(self.apply_edge_filter)
        layout.addWidget(self.edge_low_slider)
        
        edge_threshold_layout2 = QHBoxLayout()
        edge_threshold_label2 = QLabel("High Threshold")
        self.edge_high_value_label = QLabel("150")
        edge_threshold_layout2.addWidget(edge_threshold_label2)
        edge_threshold_layout2.addStretch()
        edge_threshold_layout2.addWidget(self.edge_high_value_label)
        layout.addLayout(edge_threshold_layout2)

        self.edge_high_slider = QSlider(Qt.Horizontal)
        self.edge_high_slider.setRange(0, 255)
        self.edge_high_slider.setValue(150)
        self.edge_high_slider.valueChanged.connect(self.apply_edge_filter)
        layout.addWidget(self.edge_high_slider)


        # --- Cropping Buttons ---
        layout.addWidget(QLabel("Manual Crop:"))
        
        self.enable_crop_button = QPushButton("Enable Crop Mode")
        self.enable_crop_button.clicked.connect(self.toggle_crop_mode)
        layout.addWidget(self.enable_crop_button)
        
        self.crop_coords_label = QLabel("x: 0, y: 0, w: 0, h: 0")
        layout.addWidget(self.crop_coords_label)


        crop_button_layout = QHBoxLayout()
        
        self.apply_crop_button = QPushButton("Apply Crop")
        self.apply_crop_button.clicked.connect(self.apply_crop)
        self.apply_crop_button.setEnabled(False) # Initially disabled
        crop_button_layout.addWidget(self.apply_crop_button)
        
        self.clear_crop_button = QPushButton("Clear Crop")
        self.clear_crop_button.clicked.connect(self.clear_crop)
        self.clear_crop_button.setEnabled(False) # Initially disabled
        crop_button_layout.addWidget(self.clear_crop_button)
        
        layout.addLayout(crop_button_layout)
        
        # --- Reset Button ---
        self.reset_button = QPushButton("Reset Image")
        self.reset_button.clicked.connect(self.reset_image)
        self.reset_button.setStyleSheet("QPushButton {background-color: #f44336;}")
        self.reset_button.setEnabled(False)
        layout.addWidget(self.reset_button)

        layout.addStretch()

    def open_image(self):
        """
        Opens a file dialog, loads the image with OpenCV, and displays it.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image File", "", "Image Files (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            try:
                image = cv2.imread(file_path)
                if image is None:
                    raise IOError("Failed to read image file.")
                
                self.original_image_cv = image
                self.current_image_cv = self.original_image_cv.copy()
                self.crop_params = None
                self.image_label.clear_crop_rect()
                self.apply_crop_button.setEnabled(False)
                self.clear_crop_button.setEnabled(False)

                self.display_image()
                self.reset_button.setEnabled(True)
                self.open_button.hide()
                self.image_label.show()
                self.enable_crop_button.setEnabled(True)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load image: {e}")
                self.reset_button.setEnabled(False)
        else:
            QMessageBox.warning(self, "Warning", "No image file selected.")

    def save_image(self):
        """Saves the current image to a file."""
        if self.current_image_cv is None:
            QMessageBox.warning(self, "Warning", "No image to save.")
            return

        file_dialog = QFileDialog(self)
        file_dialog.setWindowTitle("Save Image File")
        file_dialog.setNameFilter("PNG (*.png);;JPEG (*.jpg)")
        file_dialog.setAcceptMode(QFileDialog.AcceptSave)
        if file_dialog.exec_():
            file_path = file_dialog.selectedFiles()[0]
            try:
                cv2.imwrite(file_path, self.current_image_cv)
                QMessageBox.information(self, "Success", "Image saved successfully.")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save image: {e}")

    def display_image(self):
        """
        Converts the OpenCV (numpy array) image to QPixmap and displays it,
        scaling it to fit the current size of the image label.
        """
        if self.current_image_cv is None:
            return
        
        height, width = self.current_image_cv.shape[:2]
        is_grayscale = (len(self.current_image_cv.shape) == 2)
        
        if is_grayscale:
            bytes_per_line = width
            q_image = QImage(self.current_image_cv.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
        else:
            bytes_per_line = 3 * width
            rgb_image = cv2.cvtColor(self.current_image_cv, cv2.COLOR_BGR2RGB)
            q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)

    def on_resize_image_label(self, event):
        """
        Handles the resize event of the image label to re-display the image
        with the new size.
        """
        self.display_image()
        super().resizeEvent(event)
    
    def toggle_crop_mode(self):
        """Enables the crop mode and cursor."""
        if self.original_image_cv is None:
            return
        
        self.image_label.set_crop_mode(True)
        self.enable_crop_button.setEnabled(False)
        self.clear_crop_button.setEnabled(True)
        self.apply_crop_button.setEnabled(False)

    def handle_crop_selection(self, rect):
        """
        Handles the crop rectangle signal from DraggableImageLabel.
        """
        if self.original_image_cv is None:
            return

        # Scale the crop rectangle from label coordinates to original image coordinates
        img_h, img_w = self.original_image_cv.shape[:2]
        label_size = self.image_label.size()
        
        w_ratio = img_w / label_size.width()
        h_ratio = img_h / label_size.height()

        x1 = int(rect.x() * w_ratio)
        y1 = int(rect.y() * h_ratio)
        x2 = int(rect.width() * w_ratio) + x1
        y2 = int(rect.height() * h_ratio) + y1
        
        # Clamp coordinates to image boundaries
        x1 = max(0, min(x1, img_w))
        y1 = max(0, min(y1, img_h))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))
        
        if x2 - x1 > 0 and y2 - y1 > 0:
            self.crop_params = (y1, y2, x1, x2)
            self.apply_crop_button.setEnabled(True)
        else:
            self.crop_params = None
            self.apply_crop_button.setEnabled(False)
            
    def update_crop_coords_display(self, rect):
        """
        Updates the coordinate display label with the current crop rectangle.
        """
        # Scale the crop rectangle from label coordinates to original image coordinates
        if self.original_image_cv is None:
            self.crop_coords_label.setText("x: 0, y: 0, w: 0, h: 0")
            return
            
        img_h, img_w = self.original_image_cv.shape[:2]
        label_size = self.image_label.size()
        
        if label_size.width() == 0 or label_size.height() == 0:
            return

        w_ratio = img_w / label_size.width()
        h_ratio = img_h / label_size.height()

        x = int(rect.x() * w_ratio)
        y = int(rect.y() * h_ratio)
        w = int(rect.width() * w_ratio)
        h = int(rect.height() * h_ratio)
        
        self.crop_coords_label.setText(f"x: {x}, y: {y}, w: {w}, h: {h}")

    def apply_crop(self):
        if self.crop_params:
            self.image_label.set_crop_mode(False)
            self._apply_all_adjustments_and_filters()
            self.image_label.clear_crop_rect()
            self.apply_crop_button.setEnabled(False)
            self.clear_crop_button.setEnabled(False)
            self.enable_crop_button.setEnabled(True)
    
    def clear_crop(self):
        self.image_label.set_crop_mode(False)
        self.crop_params = None
        self.image_label.clear_crop_rect()
        self.apply_crop_button.setEnabled(False)
        self.clear_crop_button.setEnabled(False)
        self.enable_crop_button.setEnabled(True)
        self._apply_all_adjustments_and_filters()


    def apply_adjustments(self):
        """Applies brightness and contrast adjustments."""
        if self.original_image_cv is None:
            return

        self.brightness_value_label.setText(f"{self.brightness_slider.value()}%")
        self.contrast_value_label.setText(f"{self.contrast_slider.value()}%")
        
        self._apply_all_adjustments_and_filters()

    def apply_grayscale(self):
        """Toggles the grayscale state and reapplies all filters."""
        if self.original_image_cv is None:
            return
        
        self.is_grayscale = self.grayscale_button.isChecked()
        self._apply_all_adjustments_and_filters()

    def apply_blur_filter(self, value=None):
        """Applies a selected blur filter with the given radius."""
        if self.original_image_cv is None:
            return

        radius = self.blur_radius_slider.value()
        self.blur_value_label.setText(f"{radius}")
        
        self._apply_all_adjustments_and_filters()

    def apply_edge_filter(self):
        """Toggles the edge detection state and updates the UI with threshold values."""
        if self.original_image_cv is None:
            return
            
        self.is_edge_filtered = self.edge_detect_button.isChecked()
        self.edge_low_value_label.setText(str(self.edge_low_slider.value()))
        self.edge_high_value_label.setText(str(self.edge_high_slider.value()))

        self._apply_all_adjustments_and_filters()


    def _apply_all_adjustments_and_filters(self):
        """
        Applies all adjustments and filters in a single, non-destructive pass,
        starting from the original image.
        """
        if self.original_image_cv is None:
            return
        
        temp_image = self.original_image_cv.copy()

        # Apply crop first if defined
        if self.crop_params:
            y1, y2, x1, x2 = self.crop_params
            temp_image = temp_image[y1:y2, x1:x2]
        
        # Ensure we're working with a 3-channel image for consistency
        if len(temp_image.shape) == 2:
            temp_image = cv2.cvtColor(temp_image, cv2.COLOR_GRAY2BGR)


        # Apply Brightness and Contrast
        alpha = self.contrast_slider.value() / 100.0
        beta = (self.brightness_slider.value() - 100)
        temp_image = cv2.addWeighted(temp_image, alpha, temp_image, 0, beta)
        
        # Apply Grayscale if toggled
        if self.is_grayscale:
            temp_image = cv2.cvtColor(temp_image, cv2.COLOR_BGR2GRAY)
            temp_image = cv2.cvtColor(temp_image, cv2.COLOR_GRAY2BGR)

        # Apply Blur Filter
        blur_type = self.blur_type_combobox.currentText()
        radius = self.blur_radius_slider.value()
        
        if radius > 0 and blur_type != "None":
            if blur_type == "Average Blur":
                ksize = max(1, radius)
                temp_image = cv2.blur(temp_image, (ksize, ksize))
            elif blur_type == "Gaussian Blur":
                ksize = 2 * radius + 1
                if ksize > 0:
                    temp_image = cv2.GaussianBlur(temp_image, (ksize, ksize), 0)
            elif blur_type == "Median Blur":
                ksize = 2 * radius + 1
                if ksize > 0:
                    temp_image = cv2.medianBlur(temp_image, ksize)
            elif blur_type == "Bilateral Filter":
                temp_image = cv2.bilateralFilter(temp_image, d=max(1, radius), sigmaColor=75, sigmaSpace=75)

        # Apply Canny Edge Detection if toggled
        if self.is_edge_filtered:
            gray_image = cv2.cvtColor(temp_image, cv2.COLOR_BGR2GRAY)
            low_threshold = self.edge_low_slider.value()
            high_threshold = self.edge_high_slider.value()
            edges = cv2.Canny(gray_image, low_threshold, high_threshold)
            temp_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        self.current_image_cv = temp_image
        self.display_image()

    def reset_image(self):
        """
        Resets the image to its original state and resets all controls.
        """
        if self.original_image_cv is None:
            return
        
        self.current_image_cv = self.original_image_cv.copy()
        
        self.is_grayscale = False
        self.is_edge_filtered = False
        self.crop_params = None
        self.image_label.clear_crop_rect()
        self.apply_crop_button.setEnabled(False)
        self.clear_crop_button.setEnabled(False)
        self.enable_crop_button.setEnabled(True)
        self.image_label.set_crop_mode(False)

        self.brightness_slider.setValue(100)
        self.contrast_slider.setValue(100)
        self.brightness_value_label.setText("100%")
        self.contrast_value_label.setText("100%")
        self.grayscale_button.setChecked(False)
        self.blur_radius_slider.setValue(0)
        self.blur_value_label.setText("0")
        self.blur_type_combobox.setCurrentIndex(0)
        self.edge_detect_button.setChecked(False)
        self.edge_low_slider.setValue(50)
        self.edge_high_slider.setValue(150)
        
        self.display_image()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    main_window = GimpCloneApp()
    main_window.show()
    sys.exit(app.exec_())
