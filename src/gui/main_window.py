"""
Main window for Wildlife Monitoring System.
Modern, professional interface.
"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QStatusBar, QMenuBar, QMenu, QMessageBox
)
from PyQt6.QtCore import Qt, QSize, QTimer
from PyQt6.QtGui import QAction
# Removed sys, QApplication, QTabWidget, QLabel, QPushButton, QMessageBox, Path

from .monitoring_panel import MonitoringPanel
from .analytics_panel import AnalyticsPanel
from .reports_panel import ReportsPanel
from .modern_theme import ModernTheme
from ..database import DatabaseManager
from ..utils.logger import get_logger
# Removed get_config

logger = get_logger(__name__)


class MainWindow(QMainWindow):
    """Modern main window - clean, professional, no AI aesthetics."""
    
    def __init__(self, db_manager: DatabaseManager):
        super().__init__()
        self.db_manager = db_manager
        
        # Modern window settings
        self.setWindowTitle("Wildlife Monitor")
        self.setMinimumSize(1280, 800)
        
        # Apply modern theme
        self.setStyleSheet(ModernTheme.get_main_stylesheet())
        
        # Initialize components
        self.init_ui()
        
        logger.info("Modern GUI initialized")
    
    def init_ui(self):
        """Initialize modern UI - single page, no tabs."""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Create monitoring panel (main view)
        self.monitoring_panel = MonitoringPanel()
        main_layout.addWidget(self.monitoring_panel)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet(f"""
            QStatusBar {{
                background-color: {ModernTheme.BG_SECONDARY};
                color: {ModernTheme.TEXT_SECONDARY};
                border-top: 1px solid {ModernTheme.BORDER_SUBTLE};
                padding: 4px 8px;
            }}
        """)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")
        
        # Simple minimal menu
        self.create_menu()
    
    def create_menu(self):
        """Create minimal modern menu."""
        menubar = self.menuBar()
        menubar.setStyleSheet(f"""
            QMenuBar {{
                background-color: {ModernTheme.BG_SECONDARY};
                color: {ModernTheme.TEXT_PRIMARY};
                border-bottom: 1px solid {ModernTheme.BORDER_SUBTLE};
                padding: 4px;
            }}
            QMenuBar::item {{
                padding: 6px 12px;
                background: transparent;
            }}
            QMenuBar::item:selected {{
                background-color: {ModernTheme.BG_ELEVATED};
            }}
            QMenu {{
                background-color: {ModernTheme.BG_SECONDARY};
                border: 1px solid {ModernTheme.BORDER_SUBTLE};
            }}
            QMenu::item {{
                padding: 8px 30px;
            }}
            QMenu::item:selected {{
                background-color: {ModernTheme.ACCENT_BLUE};
            }}
        """)
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        # Simple actions
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # About
        about_action = QAction('&About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # Quick Start Guide
        guide_action = QAction('&Quick Start Guide', self)
        guide_action.setShortcut('F1')
        guide_action.triggered.connect(self.show_quick_start)
        help_menu.addAction(guide_action)
    
    def init_statusbar(self):
        """Initialize status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        
        # Status label
        self.status_label = QLabel("Ready")
        self.statusbar.addWidget(self.status_label)
        
        # Spacer
        self.statusbar.addPermanentWidget(QLabel("  |  "))
        
        # FPS label
        self.fps_label = QLabel("FPS: 0")
        self.statusbar.addPermanentWidget(self.fps_label)
        
        # Detection count
        self.detection_label = QLabel("Detections: 0")
        self.statusbar.addPermanentWidget(self.detection_label)
        
        # Update timer
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.update_statusbar)
        self.status_timer.start(1000)  # Update every second
    
    def update_statusbar(self):
        """Update status bar statistics."""
        try:
            if hasattr(self, 'monitoring_panel'):
                # Get stats from monitoring panel
                stats = self.monitoring_panel.get_stats()
                self.fps_label.setText(f"FPS: {stats.get('fps', 0):.1f}")
                self.detection_label.setText(f"Detections: {stats.get('detections', 0)}")
        except:
            pass
    
    def apply_theme(self, theme: str):
        """Apply color theme."""
        if theme == 'dark':
            self.setStyleSheet("""
                QMainWindow {
                    background-color: #2b2b2b;
                    color: #ffffff;
                }
                QTabWidget::pane {
                    border: 1px solid #444;
                    background-color: #3c3c3c;
                }
                QTabBar::tab {
                    background-color: #2b2b2b;
                    color: #ffffff;
                    padding: 8px 16px;
                    margin-right: 2px;
                }
                QTabBar::tab:selected {
                    background-color: #3c3c3c;
                    border-bottom: 2px solid #0d7377;
                }
                QLabel {
                    color: #ffffff;
                }
                QPushButton {
                    background-color: #0d7377;
                    color: #ffffff;
                    border: none;
                    padding: 8px 16px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #14FFEC;
                    color: #000000;
                }
                QPushButton:pressed {
                    background-color: #0a5557;
                }
                QStatusBar {
                    background-color: #1e1e1e;
                    color: #ffffff;
                }
            """)
        else:
            # Light theme
            self.setStyleSheet("""
                QMainWindow {
                    background-color: #f5f5f5;
                    color: #000000;
                }
                QTabWidget::pane {
                    border: 1px solid #ccc;
                    background-color: #ffffff;
                }
                QTabBar::tab {
                    background-color: #e0e0e0;
                    color: #000000;
                    padding: 8px 16px;
                    margin-right: 2px;
                }
                QTabBar::tab:selected {
                    background-color: #ffffff;
                    border-bottom: 2px solid #2196F3;
                }
            """)
        
        self.current_theme = theme
    
    def toggle_theme(self):
        """Toggle between dark and light theme."""
        new_theme = 'light' if self.current_theme == 'dark' else 'dark'
        self.apply_theme(new_theme)
        logger.info(f"Theme changed to {new_theme}")
    
    def open_media(self):
        """Open media file dialog."""
        if hasattr(self, 'monitoring_panel'):
            self.monitoring_panel.open_file_dialog()
            self.tabs.setCurrentIndex(0)  # Switch to monitoring tab
    
    def open_database_manager(self):
        """Open database manager dialog."""
        QMessageBox.information(
            self,
            "Database Manager",
            "Database Manager feature coming soon!\n\nDatabase location: ./data/wildlife_monitoring.db"
        )
    
    def show_quick_start(self):
        """Show quick start guide."""
        QMessageBox.information(
            self,
            "Quick Start Guide",
            """<h3>Wildlife Monitoring System - Quick Start</h3>
            
            <p><b>Step 1: Load Media</b></p>
            <ul>
                <li>Select source type (Video/Image)</li>
                <li>Click 'Browse' to select a file</li>
                <li>Or use File → Open Media (Ctrl+O)</li>
            </ul>
            
            <p><b>Step 2: Start Detection</b></p>
            <ul>
                <li>Click 'Play' to start analysis</li>
                <li>Adjust confidence slider for sensitivity</li>
                <li>Click 'Snapshot' to save current frame</li>
            </ul>
            
            <p><b>Step 3: View Results</b></p>
            <ul>
                <li>Analytics tab: See detection statistics</li>
                <li>Reports tab: Generate PDF/CSV reports</li>
            </ul>
            
            <p><i>Database includes 55+ preloaded species!</i></p>
            """
        )
    
    
    def open_media(self):
        """Open media file dialog."""
        if hasattr(self, 'monitoring_panel'):
            self.monitoring_panel.open_file_dialog()
            self.tabs.setCurrentIndex(0)  # Switch to monitoring tab
    
    def show_about(self):
        """Show about dialog."""
        try:
            from ..database.init_species_data import get_species_count
            species_count = get_species_count()
        except:
            species_count = "55+"
        
        QMessageBox.about(
            self,
            "About Wildlife Monitoring System",
            f"""
            <h2>Wildlife Monitoring System</h2>
            <p>Version 1.0.0</p>
            <p>A computer vision system for wildlife detection and tracking.</p>
            
            <p><b>Preloaded Species Database:</b> {species_count} species</p>
            
            <p><b>Features:</b></p>
            <ul>
                <li>Real-time object detection (YOLOv8)</li>
                <li>Multi-object tracking (DeepSORT)</li>
                <li>Analytics and reporting</li>
            </ul>
            <p><b>Technologies:</b> PyTorch, OpenCV, PyQt6, SQLAlchemy</p>
            <p>© 2024 Wildlife Conservation AI</p>
            """
        )
    
    def open_documentation(self):
        """Open documentation."""
        QMessageBox.information(
            self,
            "Documentation",
            "Documentation:\n\n"
            "• README.md - Project overview\n"
            "• QUICKSTART.md - Installation guide\n"
            "• implementation_plan.md - Technical details\n"
            "• research_papers.md - Research references"
        )
    
    def closeEvent(self, event):
        """Handle window close event."""
        reply = QMessageBox.question(
            self,
            'Exit Confirmation',
            'Are you sure you want to exit?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            logger.info("Application closing")
            event.accept()
        else:
            event.ignore()


def main():
    """Main function to run the modern GUI."""
    import sys
    from PyQt6.QtWidgets import QApplication
    
    # Initialize database
    from src.database import init_database
    db_manager = init_database()
    
    app = QApplication(sys.argv)
    app.setApplicationName("Wildlife Monitor")
    
    # Create and show main window
    window = MainWindow(db_manager)
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
