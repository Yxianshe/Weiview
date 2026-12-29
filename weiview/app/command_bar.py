"""Fit the existing primary commands using Qt's styled logical size hints."""
from PyQt5 import QtCore,QtWidgets


class ResponsiveCommandBar(QtWidgets.QToolBar):
    def __init__(self,title,parent=None):
        super().__init__(title,parent)
        self._commands=();self._brand=None
        self._presentation=None;self._widths=None
        self._layout_timer=QtCore.QTimer(self);self._layout_timer.setSingleShot(True)
        self._layout_timer.timeout.connect(self._fit_commands)

    def bind_commands(self,brand,buttons,*,label_groups):
        self._brand=brand;self._brand_text=brand.text();self._commands=tuple(buttons)
        # Restore related labels together, while keeping actions in the same order.
        self._labels={'compact': ()}
        visible=()
        for name, group in label_groups:
            visible += tuple(group)
            self._labels[name]=visible
        self._labels['full']=self._commands
        for widget in (brand,*self._commands):widget.installEventFilter(self)
        self.invalidate_command_width()

    def invalidate_command_width(self):
        self._widths=None
        if hasattr(self,'_layout_timer'):self._layout_timer.start(0)

    def changeEvent(self,event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange,QtCore.QEvent.StyleChange):
            self.invalidate_command_width()

    def eventFilter(self,watched,event):
        if event.type() in (QtCore.QEvent.FontChange,QtCore.QEvent.StyleChange):
            self.invalidate_command_width()
        return super().eventFilter(watched,event)

    def showEvent(self,event):
        # Establish the first native window's accessible names/layout before
        # returning to its show message; later style updates remain coalesced.
        self._widths=None;self._fit_commands();self._layout_timer.stop()
        super().showEvent(event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'_layout_timer'):self._layout_timer.start(0)

    def _set_presentation(self,presentation):
        if presentation==self._presentation:return
        self._presentation=presentation
        self._brand.setText(self._brand_text if presentation=='full' else '维观')
        labeled=self._labels[presentation]
        for button in self._commands:
            show_label=button in labeled
            button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon if show_label else QtCore.Qt.ToolButtonIconOnly)
            button.setMinimumSize(48 if show_label else 32,36)
        self.layout().invalidate()

    def _fit_commands(self):
        if self._brand is None:return
        if self._widths is None:
            for widget in (self._brand,*self._commands):widget.ensurePolished()
            self._widths={}
            for presentation in reversed(self._labels):
                self._set_presentation(presentation)
                self._widths[presentation]=self.sizeHint().width()
        self._set_presentation(next((mode for mode,width in self._widths.items() if self.width()>=width),'compact'))
