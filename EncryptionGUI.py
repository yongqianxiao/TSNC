#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project : srcDeepEDMD
@File    : EncryptionGUI.py
@IDE     : PyCharm
@Author  : Yongqian Xiao (xiaoyongqian18@nudt.edu.cn)
@Date    : 2025/4/6
'''
import sys
import numpy as np
import time
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QTextEdit,
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, QCheckBox,
                             QTableWidget, QTableWidgetItem, QHeaderView, QGroupBox)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
# Import your encryption functions
from encryption_utils import encryption, timestamp_seed


class EncryptionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Random Password Encryption System")
        self.setGeometry(100, 100, 1200, 1200)

        # Main widget and layout
        main_widget = QWidget()
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        # Create the two columns
        self.left_column = self.create_left_column("Left Encryption")
        self.right_column = self.create_right_column("Right Encryption")

        # Add columns to main layout
        main_layout.addWidget(self.left_column)
        main_layout.addWidget(self.right_column)

        # Connect copy buttons
        self.connect_copy_buttons()

        # Store feature vectors for comparison
        self.left_features = None
        self.right_features = None

        # Store feature dimensions
        self.left_dim = 0
        self.right_dim = 0

        # Initialize timer for updating UI
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_time)
        self.timer.start(1000)  # Update every second

        # Set initial passwords after UI is fully created
        self.left_column.passwd_input.setText("123sdfan.>Ko}[ jkj,.dfsa36")
        self.right_column.passwd_input.setText("123sdfan.>Ko}[ jkj,.dfsa37")

    def create_column_base(self, title, is_left_column=True):
        """Create base components for a column"""
        group_box = QGroupBox(title)
        layout = QVBoxLayout()

        # Password input - showing as plain text
        passwd_layout = QHBoxLayout()
        passwd_label = QLabel("Password:")
        passwd_input = QLineEdit()
        passwd_layout.addWidget(passwd_label)
        passwd_layout.addWidget(passwd_input)
        layout.addLayout(passwd_layout)

        # Seed input
        seed_layout = QHBoxLayout()
        seed_label = QLabel("Random Seed:")
        seed_input = QLineEdit()
        seed_input.setText(str(timestamp_seed()))  # Default to current timestamp
        seed_layout.addWidget(seed_label)
        seed_layout.addWidget(seed_input)
        layout.addLayout(seed_layout)

        # Encryption time display
        time_layout = QHBoxLayout()
        time_label = QLabel("Encryption Time:")
        time_value = QLabel("0.00 ms")
        time_layout.addWidget(time_label)
        time_layout.addWidget(time_value)
        layout.addLayout(time_layout)

        # Feature dimension and block number in one row
        params_layout = QHBoxLayout()

        # Left side shows feature dimension only, right side shows encryption block number only
        if is_left_column:
            # Feature dimension input (only in left column)
            feat_dim_label = QLabel("Feature Dimension:")
            feat_dim_input = QLineEdit()
            feat_dim_input.setText("128")  # Default value

            # Add checkbox
            use_fixed_dim_checkbox = QCheckBox("Use Fixed Dimension")
            use_fixed_dim_checkbox.setChecked(False)  # Unchecked by default

            params_layout.addWidget(feat_dim_label)
            params_layout.addWidget(feat_dim_input)
            params_layout.addWidget(use_fixed_dim_checkbox)

            # Store reference to feature dimension input and checkbox
            group_box.feat_dim_input = feat_dim_input
            group_box.use_fixed_dim_checkbox = use_fixed_dim_checkbox

            # Connect feature dimension input to reset comparison when changed
            feat_dim_input.textChanged.connect(self.reset_comparison)
            use_fixed_dim_checkbox.stateChanged.connect(self.reset_comparison)
        else:
            # Block number input (only in right column)
            block_num_label = QLabel("Encryption Block Number:")
            block_num_input = QLineEdit()
            block_num_input.setText("3")  # Default value

            # Add checkbox
            use_fixed_block_num_checkbox = QCheckBox("Use Fixed Block Number")
            use_fixed_block_num_checkbox.setChecked(False)  # Unchecked by default

            params_layout.addWidget(block_num_label)
            params_layout.addWidget(block_num_input)
            params_layout.addWidget(use_fixed_block_num_checkbox)

            # Store reference to block number input and checkbox
            group_box.block_num_input = block_num_input
            group_box.use_fixed_block_num_checkbox = use_fixed_block_num_checkbox

            # Connect block number input to reset comparison when changed
            block_num_input.textChanged.connect(self.reset_comparison)
            use_fixed_block_num_checkbox.stateChanged.connect(self.reset_comparison)

        # Add the params layout to the main layout
        layout.addLayout(params_layout)

        # Button row layout
        button_layout = QHBoxLayout()

        # Encrypt button
        encrypt_btn = QPushButton("Encrypt")

        # Copy buttons
        copy_passwd_btn = QPushButton("Copy Password")
        copy_seed_btn = QPushButton("Copy Seed")

        # Add buttons to layout
        button_layout.addWidget(encrypt_btn)
        button_layout.addWidget(copy_passwd_btn)
        button_layout.addWidget(copy_seed_btn)

        layout.addLayout(button_layout)

        # Feature display table - Modified to display 4 columns
        table = QTableWidget(0, 4)  # 0 rows initially, 4 columns (index, value, index, value)
        table.setHorizontalHeaderLabels(["Dim", "Value", "Dim", "Value"])
        # Set width of columns 1 and 3 smaller, stretch columns 2 and 4
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(table)

        # Store references to widgets we need to access later
        group_box.passwd_input = passwd_input
        group_box.seed_input = seed_input
        group_box.time_value = time_value
        group_box.table = table
        group_box.encrypt_btn = encrypt_btn
        group_box.copy_passwd_btn = copy_passwd_btn
        group_box.copy_seed_btn = copy_seed_btn
        group_box.layout = layout  # Store layout for adding specific elements

        # Connect encrypt button to function
        encrypt_btn.clicked.connect(lambda: self.encrypt(group_box))

        return group_box

    def reset_comparison(self):
        """Reset comparison results when feature dimensions change"""
        if hasattr(self.left_column, 'distance_value'):
            self.left_column.distance_value.setText("")
        if hasattr(self.right_column, 'verify_value'):
            self.right_column.verify_value.setText("")

    def create_left_column(self, title):
        """Create left column with distance display"""
        group_box = self.create_column_base(title, is_left_column=True)
        layout = group_box.layout

        # Distance display (only in left column)
        distance_layout = QHBoxLayout()
        distance_label = QLabel("Distance:")
        distance_value = QLineEdit()
        distance_value.setReadOnly(True)  # Make it non-editable
        distance_layout.addWidget(distance_label)
        distance_layout.addWidget(distance_value)
        layout.addLayout(distance_layout)

        # Add info display text box - placed below distance display
        # First add label, left aligned
        info_label = QLabel("Info Display:")
        layout.addWidget(info_label)

        # Then add text box
        info_text = QTextEdit()  # Use QTextEdit instead of QLineEdit to support multi-line display
        info_text.setReadOnly(True)  # Set to read-only
        info_text.setMinimumHeight(80)  # Set minimum height
        layout.addWidget(info_text)

        # Store reference to info text box
        group_box.info_text = info_text
        # Store reference to distance value
        group_box.distance_value = distance_value

        group_box.setLayout(layout)
        return group_box

    def create_right_column(self, title):
        """Create right column with verification status"""
        group_box = self.create_column_base(title, is_left_column=False)
        layout = group_box.layout

        # Verification status (only in right column)
        verify_layout = QHBoxLayout()
        verify_label = QLabel("Verification Passed:")
        verify_value = QLineEdit()
        verify_value.setReadOnly(True)  # Make it non-editable
        verify_layout.addWidget(verify_label)
        verify_layout.addWidget(verify_value)
        layout.addLayout(verify_layout)

        # Store reference to verify value
        group_box.verify_value = verify_value

        # Add info display text box - placed below verification status
        # First add label, left aligned
        info_label = QLabel("Info Display:")
        layout.addWidget(info_label)

        # Then add text box
        info_text = QTextEdit()  # Use QTextEdit instead of QLineEdit to support multi-line display
        info_text.setReadOnly(True)  # Set to read-only
        info_text.setMinimumHeight(80)  # Set minimum height
        layout.addWidget(info_text)

        # Store reference to info text box
        group_box.info_text = info_text

        group_box.setLayout(layout)
        return group_box

    def connect_copy_buttons(self):
        """Connect copy buttons to their respective functions"""
        # Left column copy buttons - copy from right to left
        self.left_column.copy_passwd_btn.clicked.connect(self.copy_right_to_left_passwd)
        self.left_column.copy_seed_btn.clicked.connect(self.copy_right_to_left_seed)

        # Right column copy buttons - copy from left to right
        self.right_column.copy_passwd_btn.clicked.connect(self.copy_left_to_right_passwd)
        self.right_column.copy_seed_btn.clicked.connect(self.copy_left_to_right_seed)

    def copy_right_to_left_passwd(self):
        """Copy password from right column to left column"""
        passwd = self.right_column.passwd_input.text()
        self.left_column.passwd_input.setText(passwd)

    def copy_right_to_left_seed(self):
        """Copy seed from right column to left column"""
        seed = self.right_column.seed_input.text()
        self.left_column.seed_input.setText(seed)

    def copy_left_to_right_passwd(self):
        """Copy password from left column to right column"""
        passwd = self.left_column.passwd_input.text()
        self.right_column.passwd_input.setText(passwd)

    def copy_left_to_right_seed(self):
        """Copy seed from left column to right column"""
        seed = self.left_column.seed_input.text()
        self.right_column.seed_input.setText(seed)

    def encrypt(self, column):
        """Handle encryption for a column"""
        # Get input values
        passwd = column.passwd_input.text()

        if not passwd:
            column.time_value.setText("Please enter password")
            return

        try:
            seed = int(column.seed_input.text())
            seed = seed % (2 ** 32 - 1)  # Ensure seed is within valid range
        except ValueError:
            column.time_value.setText("Seed must be an integer")
            return

        # Get feature dimension from left side
        try:
            feat_dim = int(self.left_column.feat_dim_input.text())
            if feat_dim <= 0:
                column.time_value.setText("Feature dimension must be a positive integer")
                return
        except ValueError:
            column.time_value.setText("Feature dimension must be an integer")
            return

        # Get encryption block number from right side
        try:
            block_num = int(self.right_column.block_num_input.text())
            if block_num <= 0:
                column.time_value.setText("Block number must be a positive integer")
                return
        except ValueError:
            column.time_value.setText("Block number must be an integer")
            return

        # Get options for using fixed dimension and fixed block number
        use_fixed_dim = self.left_column.use_fixed_dim_checkbox.isChecked()
        use_fixed_block_num = self.right_column.use_fixed_block_num_checkbox.isChecked()

        # Clear info text box
        column.info_text.clear()

        # Perform encryption and measure time
        start_time = time.time()
        try:
            # Create a custom info collector function
            def info_collector(message):
                # Add new message to text box
                current_text = column.info_text.toPlainText()
                if current_text:
                    new_text = current_text + "\n" + message
                else:
                    new_text = message
                column.info_text.setText(new_text)
                # Ensure UI update
                QApplication.processEvents()

            # Add basic info at start
            if use_fixed_dim:
                info_collector(f"Using fixed feature dimension: {feat_dim}")
            else:
                info_collector("Using dynamic feature dimension")

            if use_fixed_block_num:
                info_collector(f"Using fixed block number: {block_num}")
            else:
                info_collector("Using dynamic block number")

            # Call encryption function with parameters from input fields and info collector
            passwd_feat = encryption(seed, passwd, feat_dim, block_num,
                                     use_fixed_dim, use_fixed_block_num, info_collector)

            # Add final feature vector info
            info_collector(f"Encryption complete, final feature vector dimension: {passwd_feat.shape[0]}")

            # Display results in table
            self.display_features(column.table, passwd_feat)

            # Update encryption time
            end_time = time.time()
            elapsed_time = (end_time - start_time) * 1000  # Convert to milliseconds
            column.time_value.setText(f"{elapsed_time:.2f} ms")

            # Store feature vector and update comparison
            if column == self.left_column:
                self.left_features = passwd_feat
                self.left_dim = passwd_feat.shape[0]  # Use actual feature dimension
            else:
                self.right_features = passwd_feat
                self.right_dim = passwd_feat.shape[0]  # Use actual feature dimension

            # Update distance and verification status
            self.update_comparison()

        except Exception as e:
            column.time_value.setText(f"Encryption Error: {str(e)}")
            # Show error details
            column.info_text.setText(f"Error Details: {str(e)}")
            import traceback
            info_collector(traceback.format_exc())

    def display_features(self, table, features):
        """Display feature vector in table with 4 columns"""
        # Clear existing rows
        table.setRowCount(0)

        # Get feature dimension
        feature_dim = features.shape[0]

        # Calculate required rows (display 2 features per row)
        rows_needed = (feature_dim + 1) // 2  # Round up

        # Add rows
        for row in range(rows_needed):
            table.insertRow(row)

            # Process first feature (left two columns)
            idx1 = row * 2
            index_item1 = QTableWidgetItem(str(idx1))
            table.setItem(row, 0, index_item1)

            value1 = features[idx1][0]
            if abs(value1) < 0.001:
                value_str1 = f"{value1:.6e}"
            else:
                value_str1 = f"{value1:.6f}"
            value_item1 = QTableWidgetItem(value_str1)
            table.setItem(row, 1, value_item1)

            # Process second feature (right two columns), if exists
            idx2 = row * 2 + 1
            if idx2 < feature_dim:
                index_item2 = QTableWidgetItem(str(idx2))
                table.setItem(row, 2, index_item2)

                value2 = features[idx2][0]
                if abs(value2) < 0.001:
                    value_str2 = f"{value2:.6e}"
                else:
                    value_str2 = f"{value2:.6f}"
                value_item2 = QTableWidgetItem(value_str2)
                table.setItem(row, 3, value_item2)
            else:
                # If no second feature, leave empty
                table.setItem(row, 2, QTableWidgetItem(""))
                table.setItem(row, 3, QTableWidgetItem(""))

        # Ensure table scrolls to top
        table.scrollToTop()

    def update_comparison(self):
        """Update distance and verification status between left and right features"""
        if self.left_features is not None and self.right_features is not None:
            try:
                # Check if feature vector dimensions match on both sides
                left_dim = self.left_features.shape[0]
                right_dim = self.right_features.shape[0]

                if left_dim != right_dim:
                    self.left_column.distance_value.setText(f"Dimension mismatch ({left_dim} vs {right_dim})")
                    self.right_column.verify_value.setText("Dimension mismatch")
                    return

                # Calculate Euclidean distance
                distance = np.linalg.norm(self.left_features - self.right_features)

                # Check if verification passes (using same threshold as in main.py)
                threshold = 0.01
                verification_passed = np.all(np.abs(self.left_features - self.right_features) < threshold)

                # Update left column with distance
                self.left_column.distance_value.setText(f"{distance:.8f}")

                # Update right column with verification status
                verification_text = "Passed" if verification_passed else "Failed"
                self.right_column.verify_value.setText(verification_text)
            except Exception as e:
                # Handle potential errors during comparison
                self.left_column.distance_value.setText(f"Comparison Error: {str(e)}")
                self.right_column.verify_value.setText(f"Comparison Error")
        else:
            # Clear the fields if we don't have both feature vectors
            if hasattr(self.left_column, 'distance_value'):
                self.left_column.distance_value.setText("")
            if hasattr(self.right_column, 'verify_value'):
                self.right_column.verify_value.setText("")

    def update_time(self):
        """Update the seed field with current timestamp if not modified"""
        # This function could be expanded to update the seed automatically
        # if the user hasn't manually changed it
        pass


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Use Fusion style for consistent look across platforms

    # Set application font
    font = QFont("Arial", 10)
    app.setFont(font)

    window = EncryptionGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
