"""维观主题。Graphite, Fluent light and legacy Mocha for native Qt controls.

UI surfaces are independent from scientific channel colors and rendering.
"""
from pathlib import Path

# Verified against the FluorAI theme and its bundled
# resources/themes/fluent2/webLightTheme.json. Keep a local snapshot so the
# workstation does not depend on another application's folder at runtime.
FONT_FAMILY='Microsoft YaHei'
FONT_PT=10
_LIGHT = dict(window='#f5f5f5',shell='#fafafa',panel='#ffffff',canvas='#f0f0f0',
              image_well='#1c293b',field='#ffffff',border='#e0e0e0',button_border='#b3b3b3',editor_border='#616161',text='#242424',
              muted='#616161',accent='#0f6cbd',accent_hover='#115ea3',
              accent_soft='#ebf3fc',success='#107c10',success_hover='#0e700e',danger='#c50f1f',
              disabled='#bdbdbd',border_high='#d1d1d1',hover='#f5f5f5',radius=4,control_height=30,
              brand='#7956df',science_interaction='#0f6cbd',
              icon_detail='#116cc1', icon_teal='#007a72', icon_violet='#7141c8')
_LIGHT.update(on_accent='#ffffff',selection_border='#b4d6fa',command_border='#c9dff5',
    scrollbar='#c2c2c2',workflow_background='#d7e8fc',workflow_text='#12569a',workflow_border='#92b7df',
    image_border='#2c3d55',image_toolbar='#25354c',image_text='#c6d4e6',image_hint='#9eb2cb')
# Verified against 荧析 src/ui_theme.py and its bundled Catppuccin Mocha palette.
# Source application files/preferences are not read at runtime.
_DARK = dict(_LIGHT,window='#1e1e2e',shell='#181825',panel='#313244',canvas='#11111b',
    image_well='#11111b',field='#181825',border='#313244',button_border='#6c7086',editor_border='#585b70',
    text='#cdd6f4',muted='#a6adc8',disabled='#6c7086',accent='#89b4fa',accent_hover='#b4befe',
    accent_soft='#303851',on_accent='#11111b',success='#a6e3a1',success_hover='#94e2d5',
    danger='#f38ba8',border_high='#585b70',hover='#45475a',radius=5,brand='#cba6f7',
    science_interaction='#89dceb',selection_border='#585b70',command_border='#585b70',
    icon_detail='#89dceb', icon_teal='#94e2d5', icon_violet='#cba6f7',
    scrollbar='#585b70',workflow_background='#303851',workflow_text='#cdd6f4',workflow_border='#585b70',
    image_border='#313244',image_toolbar='#181825',image_text='#cdd6f4',image_hint='#a6adc8')
_GRAPHITE = dict(
    _DARK, window='#181c25', shell='#11151e', panel='#222936', canvas='#0c1018',
    field='#141a24', border='#343d4d', border_high='#475367', button_border='#475367',
    editor_border='#536075', text='#edf2fa', muted='#afbbcf', disabled='#8491a5',
    accent='#87baff', accent_hover='#abceff', accent_soft='#203e63', brand='#87baff',
    selection_border='#527cbc', command_border='#517fbe', hover='#314057', radius=4,
    scrollbar='#536075', workflow_background='#203e63', workflow_text='#e2edff',
    workflow_border='#517fbe', image_border='#343d4d', image_toolbar='#141a24',
    image_well='#080c13', science_interaction='#91d6ff', control_height=28,
    icon_detail='#67bcff', icon_teal='#56e0d0', icon_violet='#bc9aff',
    image_text='#edf2fa', image_hint='#afbbcf', on_accent='#0a192e',
)
DEFAULT_THEME = 'graphite'
THEME_OPTIONS = {'graphite': '维观深色 · Graphite', 'fluent-light': '浅色 · Fluent 2',
                 'mocha-dark': '经典深色 · Catppuccin Mocha'}
THEME_TOKENS = {'graphite': _GRAPHITE, 'fluent-light': _LIGHT, 'mocha-dark': _DARK}
_active_theme = DEFAULT_THEME
TOKENS = dict(THEME_TOKENS[DEFAULT_THEME])


def current_theme():return _active_theme


def saved_theme(settings=None):
    from PyQt5 import QtCore
    prefs = settings if settings is not None else QtCore.QSettings('Weiview','Weiview')
    value = prefs.value('appearance/theme', DEFAULT_THEME)
    return value if value in THEME_OPTIONS else DEFAULT_THEME


def theme_events():
    from PyQt5 import QtCore,QtWidgets
    app=QtWidgets.QApplication.instance()
    if not hasattr(app,'_weiview_theme_events'):
        class ThemeEvents(QtCore.QObject):changed=QtCore.pyqtSignal()
        app._weiview_theme_events=ThemeEvents(app)
    return app._weiview_theme_events


_resource = (Path(__file__).parents[1]/'icons').as_posix()
def build_style():
    resource=_resource+('/dark' if current_theme() != 'fluent-light' else '')
    return f"""
QWidget {{ background:{TOKENS['window']}; color:{TOKENS['text']}; font-family:'{FONT_FAMILY}','Segoe UI'; font-size:{FONT_PT}pt; }}
QMainWindow,QDialog,QMessageBox {{ background:{TOKENS['window']}; }}
QLabel {{background:transparent;}}
QLabel#brandTitle {{font-size:12pt;font-weight:600;color:{TOKENS['text']};}}
QMenuBar {{background:{TOKENS['shell']};padding:4px;}}
QMenuBar::item:selected,QMenu::item:selected {{background:{TOKENS['accent_soft']};}}
QMenu {{background:{TOKENS['field']};border:1px solid {TOKENS['border']};border-radius:5px;padding:5px;}}
QMenu::item:disabled {{color:{TOKENS['disabled']};}}
QMenu::item {{padding:6px 24px 6px 10px;border-radius:4px;}}
QToolBar {{background:{TOKENS['shell']};border:0;border-bottom:1px solid {TOKENS['border']};spacing:2px;padding:5px 6px;}}
QToolBar::separator {{background:{TOKENS['border']};width:1px;margin:8px;}}
QToolBar QWidget {{background:transparent;}}
QToolButton {{background:transparent;border:1px solid {TOKENS['button_border']};border-radius:5px;padding:5px;color:{TOKENS['text']};}}
QToolButton:hover {{background:{TOKENS['hover']};}}
QToolButton#VolumeTile {{background:{TOKENS['shell']};border-color:{TOKENS['border']};padding:4px;}}
QToolButton#VolumeTile:hover,QToolButton#VolumeTile:focus {{background:{TOKENS['accent_soft']};border-color:{TOKENS['accent']};}}
QWidget#ParameterSliderRow,QWidget#ParameterSliderRow QSlider {{background:transparent;}}
QToolButton:checked {{background:{TOKENS['accent_soft']};border-color:{TOKENS['selection_border']};color:{TOKENS['accent']};}}
QPushButton {{background:{TOKENS['panel']};border:1px solid {TOKENS['button_border']};border-radius:{TOKENS['radius']}px;padding:0px 12px;min-height:{TOKENS['control_height']}px;}}
QPushButton:hover {{background:{TOKENS['hover']};border-color:{TOKENS['button_border']};}}
QPushButton:pressed {{background:{TOKENS['field']};color:{TOKENS['muted']};}}
QPushButton:focus,QToolButton:focus {{border:1px solid {TOKENS['accent']};}}
QPushButton[role="primary"] {{background:{TOKENS['accent']};border-color:{TOKENS['accent']};color:{TOKENS['on_accent']};}}
QPushButton[role="primary"]:hover {{background:{TOKENS['accent_hover']};}}
QPushButton[role="run"] {{background:{TOKENS['success']};border-color:{TOKENS['success']};color:{TOKENS['on_accent']};}}
QPushButton[role="run"]:hover {{background:{TOKENS['success_hover']};}}
QPushButton:disabled,QToolButton:disabled {{color:{TOKENS['disabled']};background:{TOKENS['shell']};border-color:{TOKENS['border_high']};}}
QPushButton[role="primary"]:disabled,QPushButton[role="run"]:disabled {{color:{TOKENS['disabled']};background:{TOKENS['shell']};border-color:{TOKENS['border']};}}
QLabel[muted="true"] {{color:{TOKENS['muted']};}}
QLabel[small="true"] {{font-size:9pt;}}
QFrame#WelcomeCard {{background:{TOKENS['panel']};border:1px solid {TOKENS['border']};border-radius:10px;}}
QFrame#WelcomeCard QLabel {{background:transparent;}}
QLabel#brandTitle {{font-size:12pt;font-weight:600;color:{TOKENS['text']};}}
QLabel[welcomeTitle="true"] {{font-size:32pt;letter-spacing:5px;color:{TOKENS['text']};}}
QLabel[heading="true"] {{background:{TOKENS['shell']};font-weight:600;padding:9px 12px;border-bottom:1px solid {TOKENS['border']};}}
QWidget#InspectorPanel,QWidget#InspectorBody {{background:{TOKENS['shell']};}}
QWidget#ScenePanel,QTreeWidget#SceneTree {{background:{TOKENS['canvas']};}}
QFrame#SceneTools,QWidget#ViewTools {{background:{TOKENS['shell']};border-bottom:1px solid {TOKENS['border']};}}
QTreeWidget#SceneTree {{padding:2px 4px;border-bottom:1px solid {TOKENS['border']};}}
QTreeWidget#SceneTree::item:hover {{background:{TOKENS['hover']};}}
QTreeWidget#SceneTree::item:selected {{background:{TOKENS['accent_soft']};color:{TOKENS['text']};}}
QFrame#SettingsCard {{background:{TOKENS['panel']};border:1px solid {TOKENS['border']};border-radius:{TOKENS['radius']+1}px;}}
QFrame#SettingsCard QWidget {{background:transparent;}}
QFrame#SettingsCard QLineEdit,QFrame#SettingsCard QSpinBox,QFrame#SettingsCard QDoubleSpinBox,QFrame#SettingsCard QComboBox {{background:{TOKENS['field']};}}
QLabel[sectionTitle="true"] {{background:transparent;font-weight:600;color:{TOKENS['text']};padding:0 0 2px 0;}}
QToolButton#CommandButton:checked {{background:{TOKENS['accent_soft']};border-color:{TOKENS['command_border']};}}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox {{background:{TOKENS['field']};border:1px solid {TOKENS['editor_border']};border-radius:{TOKENS['radius']}px;padding:0px 8px;min-height:{TOKENS['control_height']}px;selection-background-color:{TOKENS['accent_soft']};selection-color:{TOKENS['text']};}}
QLineEdit:hover,QSpinBox:hover,QDoubleSpinBox:hover,QComboBox:hover {{border-color:{TOKENS['border_high']};}}
QPlainTextEdit {{background:{TOKENS['field']};border:1px solid {TOKENS['border']};border-radius:5px;padding:6px;}}
QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus {{border-color:{TOKENS['accent']};}}
QLineEdit[invalid="true"] {{border-color:{TOKENS['danger']};}}
QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QComboBox:disabled {{background:{TOKENS['shell']};color:{TOKENS['disabled']};border-color:{TOKENS['border']};}}
QComboBox {{padding-right:28px;}}
QComboBox::drop-down {{width:25px;border:0;border-left:1px solid {TOKENS['border']};border-top-right-radius:4px;border-bottom-right-radius:4px;}}
QComboBox::down-arrow {{image:url({resource}/chevron-down.svg);width:11px;height:11px;}}
QComboBox QAbstractItemView {{background:{TOKENS['field']};color:{TOKENS['text']};selection-background-color:{TOKENS['accent_soft']};selection-color:{TOKENS['text']};border:1px solid {TOKENS['border_high']};padding:4px;}}
QAbstractSpinBox::up-button,QAbstractSpinBox::down-button {{width:22px;border:0;border-left:1px solid {TOKENS['border']};}}
QAbstractSpinBox::up-arrow {{image:url({resource}/chevron-up.svg);width:10px;height:10px;}}
QAbstractSpinBox::down-arrow {{image:url({resource}/chevron-down.svg);width:10px;height:10px;}}
QTreeWidget,QTableWidget,QTableView,QListWidget {{background:{TOKENS['field']};alternate-background-color:{TOKENS['shell']};border:0;selection-background-color:{TOKENS['accent_soft']};selection-color:{TOKENS['text']};}}
QTreeWidget::item,QListWidget::item {{min-height:28px;padding:2px 4px;border-radius:4px;}}
QHeaderView::section {{background:{TOKENS['shell']};padding:7px;border:0;border-right:1px solid {TOKENS['border']};border-bottom:1px solid {TOKENS['border']};}}
QTabWidget::pane {{border:0;background:{TOKENS['shell']};}}
QTabBar::tab {{background:transparent;color:{TOKENS['muted']};padding:10px 15px;border-bottom:2px solid transparent;}}
QTabBar::tab:hover {{background:{TOKENS['hover']};}}
QTabBar::tab:selected {{color:{TOKENS['accent']};border-bottom-color:{TOKENS['accent']};}}
QGroupBox {{background:{TOKENS['panel']};border:1px solid {TOKENS['border']};border-radius:4px;margin-top:2px;padding:30px 10px 10px;}}
QGroupBox::title {{subcontrol-origin:margin;subcontrol-position:top left;left:9px;top:7px;padding:0 3px;color:{TOKENS['accent']};font-weight:600;}}
QToolButton[sectionLink="true"] {{background:{TOKENS['accent_soft']};color:{TOKENS['accent']};font-size:9pt;padding:5px 2px;border:1px solid transparent;border-radius:3px;}}
QToolButton[sectionLink="true"]:hover {{border-color:{TOKENS['accent']};}}
QDialog QTabBar::tab {{padding:7px 12px;}}
QDialog QTabBar::tab:selected {{background:{TOKENS['accent_soft']};color:{TOKENS['accent']};}}
QDialog QLabel[heading="true"] {{padding:6px 10px;border-left:3px solid {TOKENS['accent']};}}
QDialog QTableView,QDialog QListWidget {{border:1px solid {TOKENS['border']};border-radius:4px;}}
QDialog QSplitter::handle {{background:{TOKENS['border']};}}
QSlider::groove:horizontal {{height:4px;background:{TOKENS['border']};border-radius:2px;}}
QSlider::handle:horizontal {{background:{TOKENS['accent']};width:12px;margin:-5px 0;border:2px solid {TOKENS['on_accent']};border-radius:6px;}}
QSlider::sub-page:horizontal {{background:{TOKENS['accent']};}}
QCheckBox {{spacing:7px;min-height:25px;background:transparent;}}
QCheckBox::indicator,QGroupBox#VolumeStyle::indicator,QGroupBox#MaterialLighting::indicator {{width:15px;height:15px;border:1px solid {TOKENS['editor_border']};background:{TOKENS['field']};border-radius:3px;}}
QCheckBox::indicator:checked,QGroupBox#VolumeStyle::indicator:checked,QGroupBox#MaterialLighting::indicator:checked {{background:{TOKENS['accent']};border-color:{TOKENS['accent']};image:url({resource}/check.svg);}}
QRadioButton {{spacing:7px;min-height:25px;background:transparent;}}
QRadioButton::indicator {{width:14px;height:14px;border:1px solid {TOKENS['editor_border']};border-radius:8px;background:{TOKENS['field']};}}
QRadioButton::indicator:hover,QRadioButton::indicator:focus {{border-color:{TOKENS['accent']};}}
QRadioButton::indicator:checked {{width:6px;height:6px;border:5px solid {TOKENS['accent']};}}
QRadioButton::indicator:disabled {{border-color:{TOKENS['border']};background:{TOKENS['shell']};}}
QScrollArea {{border:0;background:transparent;}}
QWidget#FlimSettingsSurface,QWidget#FlimSourceFields,QFrame#FlimSources {{background:{TOKENS['window']};}}
QFrame#FlimSources {{border:0;border-bottom:1px solid {TOKENS['border']};}}
QToolButton#FlimAddData {{background:{TOKENS['shell']};min-height:{TOKENS['control_height']}px;padding:0px 24px 0px 8px;}}
QToolButton#FlimAddData:hover {{background:{TOKENS['hover']};}}
QToolButton#FlimAddData:disabled {{color:{TOKENS['disabled']};border-color:{TOKENS['border']};}}
QToolButton#FlimAddData::menu-indicator {{image:url({resource}/chevron-down.svg);width:11px;height:11px;subcontrol-position:center right;right:8px;}}
QScrollBar:vertical {{background:transparent;width:10px;margin:0;}}
QScrollBar::handle:vertical {{background:{TOKENS['scrollbar']};min-height:28px;border-radius:4px;}}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {{height:0;}}
QScrollBar:horizontal {{background:transparent;height:10px;}}
QScrollBar::handle:horizontal {{background:{TOKENS['scrollbar']};min-width:28px;border-radius:4px;}}
QSplitter::handle {{background:{TOKENS['border']};width:3px;height:3px;}}
QProgressBar {{background:{TOKENS['border']};border:0;max-height:4px;}}
QProgressBar::chunk {{background:{TOKENS['accent']};}}
QStatusBar {{background:{TOKENS['shell']};color:{TOKENS['muted']};border-top:1px solid {TOKENS['border']};}}
QToolTip {{background:{TOKENS['field']};color:{TOKENS['text']};border:1px solid {TOKENS['border_high']};padding:6px;border-radius:5px;}}
QFrame#DialogHeader {{background:{TOKENS['shell']};border:0;border-bottom:1px solid {TOKENS['border']};}}
QFrame#DialogHeader QWidget {{background:transparent;}}
QLabel[dialogTitle="true"] {{font-size:13pt;font-weight:600;color:{TOKENS['text']};}}
QLabel[workflowStep="true"] {{background:{TOKENS['canvas']};color:{TOKENS['muted']};border:1px solid {TOKENS['border']};border-radius:4px;padding:6px 12px;}}
QLabel[workflowStep="true"][active="true"] {{background:{TOKENS['workflow_background']};color:{TOKENS['workflow_text']};border-color:{TOKENS['workflow_border']};font-weight:600;}}
QFrame#ImageWell {{background:{TOKENS['image_well']};border:1px solid {TOKENS['image_border']};border-radius:8px;}}
QFrame#ImageToolbar {{background:{TOKENS['image_toolbar']};border:0;border-radius:0;}}
QFrame#ImageToolbar QLabel {{color:{TOKENS['image_text']};background:transparent;}}
QGraphicsView {{border:0;}}
QLabel#ImageHint {{color:{TOKENS['image_hint']};background:transparent;padding:2px 4px;}}
QFrame#DialogActions {{background:{TOKENS['shell']};border:0;border-top:1px solid {TOKENS['border']};}}
QFrame#DialogActions QLabel {{background:transparent;color:{TOKENS['muted']};}}
QPushButton[compact="true"] {{padding:3px;min-height:21px;min-width:23px;background:{TOKENS['shell']};}}
QToolButton[disclosure="true"] {{text-align:left;padding:3px 0;color:{TOKENS['muted']};}}
QFrame#SettingsCard QPushButton {{background:{TOKENS['panel']};}}
QFrame#SettingsCard QPushButton[compact="true"] {{background:{TOKENS['shell']};}}
QFrame#SettingsCard QPushButton:hover {{background:{TOKENS['hover']};}}
QFrame#SettingsCard QPushButton[role="run"] {{background:{TOKENS['success']};color:{TOKENS['on_accent']};border-color:{TOKENS['success']};}}
QFrame#SettingsCard QPushButton[role="run"]:hover {{background:{TOKENS['success_hover']};}}
QFrame#SettingsCard QPushButton:disabled {{background:{TOKENS['shell']};color:{TOKENS['disabled']};border-color:{TOKENS['border']};}}
QFrame#SettingsCard QPushButton[role="run"]:disabled {{background:{TOKENS['shell']};color:{TOKENS['disabled']};border-color:{TOKENS['border']};}}
QFrame#SettingsCard QPushButton[role="primary"] {{background:{TOKENS['accent']};color:{TOKENS['on_accent']};border-color:{TOKENS['accent']};}}
QFrame#SettingsCard QPushButton[role="primary"]:hover {{background:{TOKENS['accent_hover']};}}
QFrame#SettingsCard QPushButton[role="primary"]:disabled {{background:{TOKENS['shell']};color:{TOKENS['disabled']};border-color:{TOKENS['border']};}}
/* Workbench hierarchy: shared surfaces, independent scientific data colors. */
QFrame#PageHeader,QFrame#WelcomeHero {{background:{TOKENS['shell']};border-bottom:1px solid {TOKENS['border']};}}
QFrame#PageHeader QLabel,QFrame#WelcomeHero QLabel,QFrame#WelcomeStep QLabel {{background:transparent;}}
QLabel[pageTitle="true"] {{font-size:20pt;font-weight:600;color:{TOKENS['text']};}}
QLabel[pageSubtitle="true"] {{color:{TOKENS['muted']};font-size:10pt;}}
QLabel[eyebrow="true"] {{color:{TOKENS['brand']};font-size:9pt;font-weight:600;letter-spacing:1px;}}
QLabel[cardTitle="true"] {{font-size:12pt;font-weight:600;color:{TOKENS['text']};}}
QFrame#PageCard,QFrame#WelcomeStep {{background:{TOKENS['panel']};border:1px solid {TOKENS['border']};border-radius:4px;}}
QFrame#PageToolbar {{background:{TOKENS['shell']};border:1px solid {TOKENS['border']};border-radius:8px;}}
QFrame#PageToolbar QLabel {{background:transparent;}}
QWidget#WelcomePage {{background:{TOKENS['window']};}}
QLabel#WelcomeTitle {{font-size:26pt;font-weight:600;}}
QPushButton[galleryLink="true"] {{text-align:left;min-height:34px;}}
QLabel[stepNumber="true"] {{color:{TOKENS['accent']};font-weight:600;font-size:11pt;}}
QPushButton[welcomeAction="true"] {{min-height:40px;padding:0 16px;border-radius:7px;}}
QPushButton#brandHeader {{background:{TOKENS['shell']};border:1px solid {TOKENS['border']};border-radius:8px;padding:0 8px;font-size:11pt;font-weight:600;}}
QPushButton#brandHeader:hover {{background:{TOKENS['hover']};border-color:{TOKENS['button_border']};}}
QPushButton#brandHeader:checked {{background:{TOKENS['accent_soft']};border-color:{TOKENS['command_border']};}}
QToolButton#CommandButton,QToolButton#EditCommandButton {{border:1px solid transparent;border-radius:4px;padding:3px;}}
QToolButton#CommandButton:hover,QToolButton#EditCommandButton:hover {{background:{TOKENS['hover']};}}
QToolButton#CommandButton:focus,QToolButton#EditCommandButton:focus {{border-color:{TOKENS['accent']};}}
QToolButton#CommandButton[navigation="true"] {{font-weight:600;}}
QToolButton#CommandButton[navigation="true"]:checked {{background:{TOKENS['accent_soft']};color:{TOKENS['accent']};border-bottom:2px solid {TOKENS['accent']};}}
QTabWidget#InspectorTabs QTabBar::tab,QTabWidget#FlimSettingsTabs QTabBar::tab {{padding:6px 10px;margin:1px;border-radius:3px;}}
QTabWidget#DisplayTabs QTabBar::tab {{padding:4px 10px;margin:0;border-radius:0;font-size:9pt;}}
QTabWidget#DisplayTabs QTabBar::tab:selected {{color:{TOKENS['accent']};background:{TOKENS['shell']};border-bottom:2px solid {TOKENS['accent']};}}
QFrame#SectionCoordinates {{background:{TOKENS['shell']};border:0;}}
QFrame#SectionCoordinates QLabel[heading="true"] {{padding:2px;border:0;color:{TOKENS['muted']};}}
QFrame#SectionCoordinates QSpinBox {{min-height:23px;}}
QWidget#ScenePanel QTreeWidget::item {{min-height:23px;padding:1px 4px;}}
QWidget#ViewTools QToolButton {{border:1px solid transparent;padding:4px;}}
QWidget#ViewTools QToolButton:hover {{background:{TOKENS['hover']};}}
QWidget#ViewTools QToolButton:checked {{background:{TOKENS['accent_soft']};border-color:{TOKENS['accent']};color:{TOKENS['accent']};}}
QPushButton:checked {{background:{TOKENS['accent_soft']};color:{TOKENS['accent']};border-color:{TOKENS['selection_border']};}}
QTabWidget#FlimSettingsTabs QTabBar::tab {{padding:5px 7px;}}
QPushButton#ZoomButton {{padding:0;}}
QTabWidget#InspectorTabs QTabBar::tab:selected {{background:{TOKENS['accent_soft']};font-weight:600;}}
QWidget#ScenePanel QLabel[heading="true"] {{border-left:3px solid {TOKENS['brand']};font-size:10pt;}}
QFrame#SettingsCard {{border-radius:4px;}}
QWidget#DatasetHeader {{background:{TOKENS['shell']};border-bottom:1px solid {TOKENS['border_high']};}}
QLabel#DatasetHeading {{border:0;padding:9px 12px;font-size:10pt;}}
QWidget#TimelineBar {{background:{TOKENS['shell']};border-top:1px solid {TOKENS['border']};}}
QWidget#ViewTools {{border-left:1px solid {TOKENS['border']};}}
QWidget#LibraryFolders {{background:{TOKENS['shell']};border:1px solid {TOKENS['border']};border-radius:7px;}}
QFrame#LibraryEmpty {{background:{TOKENS['shell']};border:1px solid {TOKENS['border']};border-radius:7px;}}
QFrame#LibraryEmpty QLabel {{background:transparent;}}
QTableView#StatisticsTable {{background:{TOKENS['field']};border:1px solid {TOKENS['border']};border-radius:7px;}}
QTableView#StatisticsTable QHeaderView::section {{font-weight:600;}}
QDockWidget#AgentDock {{background:{TOKENS['window']};border:1px solid {TOKENS['border_high']};}}
QWidget#AgentDockTitle {{background:{TOKENS['shell']};border-bottom:1px solid {TOKENS['border_high']};}}
QWidget#AgentDockTitle QToolButton {{padding:0;border-radius:{TOKENS['radius']}px;}}
QWidget#AgentDockTitle QToolButton:pressed {{background:{TOKENS['field']};border-color:{TOKENS['accent']};}}
QTextBrowser#AgentTranscript {{background:{TOKENS['field']};border:1px solid {TOKENS['border_high']};border-radius:9px;padding:10px;}}
QPlainTextEdit#AgentInput {{border:1px solid {TOKENS['editor_border']};border-radius:8px;padding:9px;}}
QPlainTextEdit#AgentInput:focus {{border-color:{TOKENS['accent']};}}
"""

STYLE=build_style()



def apply_theme(app,theme=None,*,persist=False,settings=None):
    """Apply an explicit/saved Weiview appearance; never import the Qt6 source UI."""
    global _active_theme,STYLE
    from PyQt5 import QtCore,QtGui,QtWidgets
    selected=theme if theme is not None else saved_theme(settings)
    if selected not in THEME_OPTIONS:raise ValueError('Unknown appearance theme: '+str(selected))
    if persist:
        prefs=settings if settings is not None else QtCore.QSettings('Weiview','Weiview')
        prefs.setValue('appearance/theme',selected);prefs.sync()
    if not getattr(app,'_weiview_font_ready',False):
        font_path=Path('C:/Windows/Fonts/msyh.ttc')
        if font_path.is_file():QtGui.QFontDatabase.addApplicationFont(str(font_path))
        app.setStyle('Fusion');app.setFont(QtGui.QFont(FONT_FAMILY,FONT_PT));app._weiview_font_ready=True
    _active_theme=selected;TOKENS.clear();TOKENS.update(THEME_TOKENS[selected]);STYLE=build_style()
    palette=QtGui.QPalette()
    for role,key in ((QtGui.QPalette.Window,'window'),(QtGui.QPalette.WindowText,'text'),
        (QtGui.QPalette.Base,'field'),(QtGui.QPalette.AlternateBase,'shell'),(QtGui.QPalette.Text,'text'),
        (QtGui.QPalette.Button,'panel'),(QtGui.QPalette.ButtonText,'text'),(QtGui.QPalette.Highlight,'accent_soft'),
        (QtGui.QPalette.HighlightedText,'text'),(QtGui.QPalette.ToolTipBase,'panel'),(QtGui.QPalette.ToolTipText,'text'),
        (QtGui.QPalette.Link,'accent_hover'),(QtGui.QPalette.Mid,'border_high'),(QtGui.QPalette.Dark,'canvas'),
        (QtGui.QPalette.PlaceholderText,'muted')):palette.setColor(role,QtGui.QColor(TOKENS[key]))
    for role in (QtGui.QPalette.Text,QtGui.QPalette.ButtonText,QtGui.QPalette.WindowText):palette.setColor(QtGui.QPalette.Disabled,role,QtGui.QColor(TOKENS['disabled']))
    app.setPalette(palette);app.setStyleSheet(STYLE);app._weiview_theme_id=selected
    theme_events().changed.emit()
    for widget in app.allWidgets():widget.update()
