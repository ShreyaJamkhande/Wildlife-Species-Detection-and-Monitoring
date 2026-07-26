"""GUI package for Wildlife Monitoring System."""

from .main_window import MainWindow
from .main_window import main
from .monitoring_panel import MonitoringPanel
from .analytics_panel import AnalyticsPanel
from .dataset_panel import DatasetPanel
from .reports_panel import ReportsPanel

__all__ = [
    'MainWindow',
    'main',
    'MonitoringPanel',
    'AnalyticsPanel',
    'DatasetPanel',
    'ReportsPanel'
]
