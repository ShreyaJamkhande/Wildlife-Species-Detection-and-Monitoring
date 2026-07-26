"""
Modern Theme System for Wildlife Monitor
Professional dark theme with clean, minimal aesthetics.
"""

from typing import Dict


class ModernTheme:
    """Modern professional theme - no AI aesthetics."""
    
    # === BACKGROUNDS ===
    BG_PRIMARY = "#1a1a1a"      # Main window
    BG_SECONDARY = "#242424"    # Panels
    BG_ELEVATED = "#2d2d2d"     # Cards/elevated elements
    BG_INPUT = "#1f1f1f"        # Input fields
    
    # === ACCENTS ===
    ACCENT_BLUE = "#3daee9"     # Primary actions
    SUCCESS_GREEN = "#27ae60"   # Detections/success
    WARNING_ORANGE = "#f39c12"  # Warnings
    ERROR_RED = "#e74c3c"       # Errors
    
    # === TEXT ===
    TEXT_PRIMARY = "#e0e0e0"    # Main text
    TEXT_SECONDARY = "#888888"  # Muted text
    TEXT_DISABLED = "#555555"   # Disabled
    
    # === BORDERS ===
    BORDER_SUBTLE = "#333333"
    BORDER_FOCUS = "#3daee9"
    
    # === DETECTION COLORS (Professional, not flashy) ===
    BBOX_COLORS = [
        (61, 174, 233),   # Blue
        (39, 174, 96),    # Green  
        (243, 156, 18),   # Orange
        (155, 89, 182),   # Purple (minimal use)
        (231, 76, 60),    # Red
        (52, 152, 219),   # Light blue
        (46, 204, 113),   # Mint
        (230, 126, 34),   # Dark orange
    ]
    
    @staticmethod
    def get_main_stylesheet() -> str:
        """Get main application stylesheet."""
        return f"""
            QMainWindow {{
                background-color: {ModernTheme.BG_PRIMARY};
                color: {ModernTheme.TEXT_PRIMARY};
            }}
            
            QWidget {{
                background-color: {ModernTheme.BG_PRIMARY};
                color: {ModernTheme.TEXT_PRIMARY};
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 13px;
            }}
            
            /* Groups */
            QGroupBox {{
                background-color: {ModernTheme.BG_SECONDARY};
                border: 1px solid {ModernTheme.BORDER_SUBTLE};
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 12px;
                font-weight: 500;
            }}
            
            QGroupBox::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 4px 8px;
                color: {ModernTheme.TEXT_PRIMARY};
            }}
            
            /* Labels */
            QLabel {{
                background: transparent;
                color: {ModernTheme.TEXT_PRIMARY};
            }}
        """
    
    @staticmethod
    def get_button_stylesheet() -> str:
        """Modern button styling."""
        return f"""
            QPushButton {{
                background-color: {ModernTheme.ACCENT_BLUE};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: 500;
            }}
            
            QPushButton:hover {{
                background-color: #4dbef9;
            }}
            
            QPushButton:pressed {{
                background-color: #2d9ed9;
            }}
            
            QPushButton:disabled {{
                background-color: {ModernTheme.BG_ELEVATED};
                color: {ModernTheme.TEXT_DISABLED};
            }}
        """
    
    @staticmethod
    def get_slider_stylesheet() -> str:
        """Modern slider styling (YouTube-like)."""
        return f"""
            QSlider::groove:horizontal {{
                border: none;
                height: 4px;
                background: {ModernTheme.BG_ELEVATED};
                border-radius: 2px;
            }}
            
            QSlider::sub-page:horizontal {{
                background: {ModernTheme.ACCENT_BLUE};
                border-radius: 2px;
            }}
            
            QSlider::handle:horizontal {{
                background: {ModernTheme.ACCENT_BLUE};
                border: none;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }}
            
            QSlider::handle:horizontal:hover {{
                background: #4dbef9;
                width: 16px;
                height: 16px;
                margin: -6px 0;
                border-radius: 8px;
            }}
        """
    
    @staticmethod
    def get_combobox_stylesheet() -> str:
        """Modern dropdown styling."""
        return f"""
            QComboBox {{
                background-color: {ModernTheme.BG_INPUT};
                color: {ModernTheme.TEXT_PRIMARY};
                border: 1px solid {ModernTheme.BORDER_SUBTLE};
                border-radius: 6px;
                padding: 8px 12px;
                min-width: 120px;
            }}
            
            QComboBox:hover {{
                border-color: {ModernTheme.BORDER_FOCUS};
            }}
            
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
            
            QComboBox::down-arrow {{
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 6px solid {ModernTheme.TEXT_SECONDARY};
                margin-right: 8px;
            }}
            
            QComboBox QAbstractItemView {{
                background-color: {ModernTheme.BG_SECONDARY};
                border: 1px solid {ModernTheme.BORDER_SUBTLE};
                selection-background-color: {ModernTheme.ACCENT_BLUE};
                border-radius: 4px;
            }}
        """


def apply_modern_theme(app):
    """Apply modern theme to the application."""
    app.setStyleSheet(ModernTheme.get_main_stylesheet())
