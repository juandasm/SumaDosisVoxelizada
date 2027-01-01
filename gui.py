# -*- coding: utf-8 -*-
"""
gui.py — Vista y controlador (PySide6).

Contiene el lienzo de visualización (SliceCanvas) y la ventana principal
(MainWindow). La ventana no realiza cálculos médicos: delega toda la lógica en
image_processing.py y se limita a coordinar la entrada del usuario (diálogos,
sliders, rueda del ratón) con el renderizado.

Funcionalidades de interacción:
  * Rueda del ratón sobre un lienzo  -> cambia el corte (sincronizada con su slider).
  * Ctrl + rueda del ratón           -> zoom centrado en el puntero.
  * Arrastre con botón izquierdo     -> paneo, o mover el divisor (barrido) /
                                       desplazar el tablero (tablero de ajedrez).
  * Arrastre con botón central/derecho -> paneo, disponible siempre.
  * Doble clic                       -> restablecer vista (ajuste automático).
"""

import ctypes
import html
import io
import json
import os
import sys
from datetime import datetime

import numpy as np
from PySide6.QtCore import (
    QBuffer, QEvent, QModelIndex, QObject, QPoint, QRectF, Qt, QThread, QTimer, Signal,
)
from PySide6.QtGui import QColor, QCursor, QImage, QLinearGradient, QPainter, QPen, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDateEdit,
    QDateTimeEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

import pyqtgraph as pg

import image_processing as ip

# Carpeta de ejemplo usada como directorio inicial de los diálogos, si existe.
DEFAULT_DIR = "Imágenes y objeto de registro espacial"

# Recuadro neutro (información) y ámbar (hay algo que revisar o recalcular).
_INFO_STYLE = (
    "background-color: #E8EAF6; color: #4E597A; border: 1px solid #9AA4B8;"
    " border-radius: 4px; padding: 6px;"
)
_ALERT_STYLE = (
    "background-color: #FFE082; color: #5D3A00; border: 2px solid #F57C00;"
    " border-radius: 4px; padding: 6px;"
)

# Celda de la matriz 2x2 que ocupa cada orientación (fila, columna).
_PANEL_POSITIONS = {
    "axial": (0, 0),
    "coronal": (0, 1),
    "sagittal": (1, 0),
    "dvh": (1, 1),
}


class SliceCanvas(QWidget):
    """Lienzo que dibuja un corte con proporción física real (mm).

    Internamente trabaja en coordenadas del mundo en milímetros: el corte se
    dibuja en el rectángulo (0,0,phys_w,phys_h). El zoom (px por mm) y el
    centro (mm) definen la transformación a coordenadas de pantalla.
    """

    sliceScrolled = Signal(int)      # +1 / -1
    dividerMoved = Signal(float)     # posición del divisor en mm
    checkerShifted = Signal(float, float)  # desplazamiento del tablero en px
    windowLevelChanged = Signal(float, float)  # desplazamiento (dx, dy) en px
    mouseHovered = Signal(float, float)  # posición del cursor en mm (wx, wy)
    doubleClicked = Signal()

    ZOOM_FACTOR = 1.25

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = None          # QImage RGB actual
        self._phys_w = 1.0          # ancho del corte en mm
        self._phys_h = 1.0          # alto del corte en mm
        self._zoom = None           # px/mm; None == ajuste automático
        self._center_mm = [0.0, 0.0]
        self._manual_zoom = False   # si el usuario ya hizo zoom manualmente
        self._divider_mm = None     # modo barrido activo si no es None
        self._control_mode = "pan"  # qué hace el arrastre izquierdo
        self._drag_kind = None      # tipo de arrastre en curso
        self._dragging = False
        self._last_pos = None
        self._background = QColor(30, 30, 30)
        self._border_color = QColor(180, 180, 180)
        self._dose_scale_mode = None   # "colorwash" | "isodose" | None
        self._dose_scale_max = 0.0
        self._dose_scale_levels = []
        self.setMouseTracking(True)
        self.setMinimumSize(220, 220)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------ API
    def set_slice(self, rgb, phys_w, phys_h, divider_mm=None):
        """Actualiza la imagen a mostrar y su tamaño físico en mm."""
        h, w = rgb.shape[:2]
        # Se copia el QImage para no depender de la vida del array numpy.
        self._image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._phys_w = float(phys_w)
        self._phys_h = float(phys_h)
        self._divider_mm = divider_mm
        if not self._manual_zoom:
            self._center_mm = [self._phys_w / 2.0, self._phys_h / 2.0]
        self.update()

    def has_image(self):
        return self._image is not None

    def reset_view(self):
        """Vuelve al encuadre automático centrado."""
        self._manual_zoom = False
        self._zoom = None
        if self._image is not None:
            self._center_mm = [self._phys_w / 2.0, self._phys_h / 2.0]
        self.update()

    def set_control_mode(self, mode):
        """Define el comportamiento del arrastre con botón izquierdo.

        'pan'     -> paneo del corte.
        'divider' -> mover la línea divisoria (modo barrido).
        'checker' -> desplazar el patrón del tablero de ajedrez.
        """
        self._control_mode = mode

    def set_dose_scale(self, mode, min_dose, max_dose, levels):
        """Activa/desactiva la escala de dosis flotante (colorbar)."""
        self._dose_scale_mode = mode
        self._dose_scale_min = float(min_dose)
        self._dose_scale_max = float(max_dose)
        self._dose_scale_levels = list(levels)
        self.update()

    # ----------------------------------------------------- transformaciones
    def _fit_zoom(self):
        """Zoom que encaja todo el corte en el widget (px por mm)."""
        if self._image is None or self.width() <= 1:
            return 1.0
        return max(
            min(self.width() / self._phys_w, self.height() / self._phys_h), 1e-6
        )

    def _effective_zoom(self):
        return self._fit_zoom() if self._zoom is None else self._zoom

    def _world_from_screen(self, x, y):
        """Convierte coordenadas de pantalla a milímetros del corte."""
        z = self._effective_zoom()
        wx = (x - self.width() / 2.0) / z + self._center_mm[0]
        wy = (y - self.height() / 2.0) / z + self._center_mm[1]
        return wx, wy

    # ------------------------------------------------------------ pintado
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._background)
        if self._image is None:
            self._draw_border(painter)
            painter.end()
            return

        # Interpolación suave al escalar: evita el aspecto pixelado al hacer zoom.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        z = self._effective_zoom()
        cx, cy = self._center_mm
        # Transformación mundo (mm) -> pantalla.
        painter.setTransform(
            QTransform()
            .translate(self.width() / 2.0, self.height() / 2.0)
            .scale(z, z)
            .translate(-cx, -cy)
        )
        painter.drawImage(QRectF(0.0, 0.0, self._phys_w, self._phys_h), self._image)

        # Línea divisoria del modo barrido.
        if self._divider_mm is not None:
            sx, _ = self._screen_from_world(self._divider_mm, 0.0)
            painter.setPen(QPen(QColor(0, 255, 255), 2))
            painter.drawLine(int(sx), 0, int(sx), self.height())

        painter.resetTransform()
        if self._dose_scale_mode is not None:
            self._draw_dose_scale(painter)
        self._draw_border(painter)
        painter.end()

    def _draw_border(self, painter):
        """Borde sutil que delimita la ventana rectangular de la vista."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QPen(self._border_color, 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    @staticmethod
    def _jet_rgb(t):
        """Color jet RGB (0-255) para una fracción t en [0, 1]."""
        t = max(0.0, min(1.0, float(t)))
        r = max(0.0, min(1.0, 1.5 - abs(4.0 * t - 3.0)))
        g = max(0.0, min(1.0, 1.5 - abs(4.0 * t - 2.0)))
        b = max(0.0, min(1.0, 1.5 - abs(4.0 * t - 1.0)))
        return QColor(int(r * 255), int(g * 255), int(b * 255))

    def _draw_dose_scale(self, painter):
        """Leyenda de dosis flotante en la esquina inferior derecha."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)

        if self._dose_scale_mode == "colorwash":
            self._draw_colorwash_bar(painter)
        elif self._dose_scale_mode == "isodose":
            self._draw_isodose_legend(painter)

    def _draw_colorwash_bar(self, painter):
        """Barra de gradiente vertical tipo jet (colorwash)."""
        bar_w, bar_h = 14, 180
        margin = 10
        x0 = self.width() - bar_w - margin - 40
        y0 = self.height() - bar_h - margin

        # Fondo semitransparente.
        painter.fillRect(x0 - 4, y0 - 2, bar_w + 44, bar_h + 4,
                         QColor(0, 0, 0, 160))

        # Gradiente jet de abajo (min) a arriba (max).
        gradient = QLinearGradient(x0, y0 + bar_h, x0, y0)
        n_stops = 12
        for i in range(n_stops + 1):
            t = i / n_stops
            gradient.setColorAt(t, self._jet_rgb(t))
        painter.fillRect(x0, y0, bar_w, bar_h, gradient)

        # Borde de la barra.
        painter.setPen(QPen(QColor(200, 200, 200), 1))
        painter.drawRect(x0, y0, bar_w, bar_h)

        # Etiquetas: min abajo, max arriba.
        dmin = self._dose_scale_min
        dmax = self._dose_scale_max
        painter.setPen(QColor(255, 255, 255))
        labels = [
            (0.0, f"{dmin:.1f}"),
            (0.25, f"{dmin + 0.25 * (dmax - dmin):.1f}"),
            (0.5, f"{dmin + 0.50 * (dmax - dmin):.1f}"),
            (0.75, f"{dmin + 0.75 * (dmax - dmin):.1f}"),
            (1.0, f"{dmax:.1f}"),
        ]
        text_x = x0 + bar_w + 3
        fm = painter.fontMetrics()
        for frac, text in labels:
            ty = y0 + bar_h * (1.0 - frac) - fm.height() / 2
            painter.drawText(text_x, int(ty) + fm.ascent(), text)

        # Unidad.
        painter.drawText(text_x, y0 - 4, "Gy")

    def _draw_isodose_legend(self, painter):
        """Lista de líneas coloreadas con su valor en Gy (isodosis)."""
        levels = self._dose_scale_levels
        if not levels:
            return
        margin = 10
        line_w = 18
        row_h = 16
        legend_h = len(levels) * row_h + 4
        x0 = self.width() - line_w - 60 - margin - 40
        y0 = self.height() - legend_h - margin

        painter.fillRect(x0 - 4, y0 - 2, line_w + 68, legend_h + 4,
                         QColor(0, 0, 0, 160))

        dmin = self._dose_scale_min
        dmax = self._dose_scale_max
        drange = dmax - dmin
        painter.setPen(QColor(255, 255, 255))
        for i, level in enumerate(reversed(levels)):
            y = y0 + i * row_h
            t = (level - dmin) / drange if drange > 0 else 1.0
            t = max(0.0, min(1.0, t))
            color = self._jet_rgb(t)
            painter.setPen(color)
            painter.drawLine(x0, y + row_h // 2, x0 + line_w, y + row_h // 2)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(x0 + line_w + 4, y + row_h - 3,
                             f"{level:.1f} Gy")

    def _screen_from_world(self, wx, wy):
        """Convierte milímetros del corte a coordenadas de pantalla."""
        z = self._effective_zoom()
        sx = (wx - self._center_mm[0]) * z + self.width() / 2.0
        sy = (wy - self._center_mm[1]) * z + self.height() / 2.0
        return sx, sy

    # ------------------------------------------------------------- eventos
    def wheelEvent(self, event):
        """Ctrl+rueda -> zoom centrado en el ratón; rueda -> cambiar corte."""
        if self._image is None:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = self.ZOOM_FACTOR if event.angleDelta().y() > 0 else 1.0 / self.ZOOM_FACTOR
            self._zoom_at(event.position().x(), event.position().y(), factor)
        else:
            delta = 1 if event.angleDelta().y() > 0 else -1
            self.sliceScrolled.emit(delta)

    def _zoom_at(self, mx, my, factor):
        """Aplica zoom dejando fijo el punto del corte bajo el ratón."""
        wx, wy = self._world_from_screen(mx, my)
        fit = self._fit_zoom()
        new_zoom = float(np.clip(self._effective_zoom() * factor, fit / 50.0, fit * 200.0))
        self._zoom = new_zoom
        self._manual_zoom = True
        # Nuevo centro tal que el punto bajo el ratón no se mueva.
        self._center_mm[0] = wx - (mx - self.width() / 2.0) / new_zoom
        self._center_mm[1] = wy - (my - self.height() / 2.0) / new_zoom
        self.update()

    def mousePressEvent(self, event):
        if self._image is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_kind = self._control_mode
        elif event.button() == Qt.MouseButton.MiddleButton:
            # El paneo queda siempre disponible con el botón central.
            self._drag_kind = "pan"
        elif event.button() == Qt.MouseButton.RightButton:
            # Clic derecho + arrastrar = ventana/nivel (W/L) dinámico.
            self._drag_kind = "wl"
        else:
            return
        self._dragging = True
        self._last_pos = event.position()
        if self._drag_kind == "divider":
            self._move_divider_to(event.position().x())
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif self._drag_kind == "checker":
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif self._drag_kind == "wl":
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        else:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._image is None:
            return
        wx, wy = self._world_from_screen(event.position().x(), event.position().y())
        self.mouseHovered.emit(wx, wy)
        if not self._dragging or self._last_pos is None:
            return
        if self._drag_kind == "wl":
            dx = event.position().x() - self._last_pos.x()
            dy = event.position().y() - self._last_pos.y()
            self._last_pos = event.position()
            self.windowLevelChanged.emit(float(dx), float(dy))
            return
        z = self._effective_zoom()
        dx = (event.position().x() - self._last_pos.x()) / z
        dy = (event.position().y() - self._last_pos.y()) / z
        if self._drag_kind == "divider":
            self._move_divider_to(event.position().x())
        elif self._drag_kind == "checker":
            # El desplazamiento del tablero se expresa en píxeles de datos.
            self.checkerShifted.emit(float(dx), float(dy))
            self._last_pos = event.position()
        else:
            # Paneo: el desplazamiento en píxeles se traduce a mm según el zoom.
            self._center_mm[0] -= dx
            self._center_mm[1] -= dy
            self._last_pos = event.position()
        self.update()

    def mouseReleaseEvent(self, event):
        self._dragging = False
        self._last_pos = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        self.doubleClicked.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_R:
            self.reset_view()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._manual_zoom:
            self._zoom = None  # recalcular el ajuste automático al redimensionar
            self.update()

    def _move_divider_to(self, mx):
        """Mueve el divisor a la posición de pantalla dada (en mm)."""
        wx, _ = self._world_from_screen(mx, 0.0)
        self._divider_mm = float(np.clip(wx, 0.0, self._phys_w))
        self.dividerMoved.emit(self._divider_mm)


class OrientationPanel(QWidget):
    """Panel de una orientación: lienzo + slider de cortes sincronizados.

    Incluye un botón en la esquina superior derecha para maximizar la vista y
    volver al modo normal (las tres vistas en matriz 2x2).
    """

    maximizeRequested = Signal()

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.maximize_btn = QToolButton()
        self.maximize_btn.setAutoRaise(True)
        self.maximize_btn.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton)
        )
        self.maximize_btn.setToolTip("Maximizar esta vista")
        self.maximize_btn.clicked.connect(self.maximizeRequested)
        self.canvas = SliceCanvas()
        self.canvas.doubleClicked.connect(self.maximizeRequested)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)

        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.title_label, 1)
        header.addWidget(self.maximize_btn)
        layout.addLayout(header)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.slider)
        self.setLayout(layout)

    def set_maximized(self, maximized):
        """Alterna el icono y la ayuda del botón según el estado de la vista."""
        if maximized:
            self.maximize_btn.setIcon(
                self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarNormalButton)
            )
            self.maximize_btn.setToolTip("Restaurar las tres vistas")
        else:
            self.maximize_btn.setIcon(
                self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton)
            )
            self.maximize_btn.setToolTip("Maximizar esta vista")


class StructurePanel(QWidget):
    """Celda libre: lista de estructuras con visibilidad, color, α/β y opacidad.

    Cada fila ofrece:
      * checkbox       -> visible / oculta (si está desmarcada no se dibuja nada).
      * botón de color -> abre el selector y cambia el color de la estructura.
      * nombre + α/β   -> valor editable (Gy) usado por el motor biológico.
      * barra 0-100    -> opacidad del relleno (0 = solo contorno, 100 = opaco).

    Las filas se pueden reordenar arrastrándolas (drag & drop). El orden visual
    (de arriba a abajo) es la prioridad en los solapamientos de α/β: la
    estructura más arriba gana el vóxel. El contorno externo del paciente
    contiene a todas las demás, así que va siempre el último: por encima de un
    órgano, su α/β y su TRF sustituirían a los del órgano.
    """

    structures_changed = Signal()
    structures_reordered = Signal(object)   # lista de índices (orden visual)
    background_ab_changed = Signal(float)
    # Ha cambiado algo que interviene en la BED/EQD2 (α/β, TRF o prioridad).
    bio_params_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._visible = []
        self._colors = []
        self._opacity = []
        self._alpha_betas = []
        self._trfs_by_role = {"primaria": []}   # lista por índice de estructura y rol
        self._background_trf_by_role = {"primaria": 1.0}
        self._roles = ["primaria"]              # roles disponibles (orden)
        self._active_role = "primaria"
        self._order = []           # orden visual: lista de índices de estructura
        self._names = []           # nombre de cada estructura, por índice
        self._external = set()     # índices del contorno externo (siempre al final)
        self._background_ab = 3.0
        self._restoring_order = False  # True mientras set_state reordena filas
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        title = QLabel("Estructuras (arrastra las filas para fijar prioridad)")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        layout.addWidget(title)

        trf_row = QHBoxLayout()
        trf_row.addWidget(QLabel("TRF del plan:"))
        self._combo_trf_plan = QComboBox()
        self._combo_trf_plan.setToolTip("Selecciona el plan cuyos factores TRF editar")
        self._combo_trf_plan.currentIndexChanged.connect(self._on_trf_plan_changed)
        trf_row.addWidget(self._combo_trf_plan, 1)
        layout.addLayout(trf_row)

        self._list = QListWidget()
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._list.setMinimumHeight(120)
        self._list.model().rowsMoved.connect(self._on_rows_moved)
        layout.addWidget(self._list, 1)

        self._msg = QLabel("No se encontraron estructuras (RTSTRUCT).")
        self._msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._msg.setWordWrap(True)
        layout.addWidget(self._msg)

        self._priority_notice = QLabel()
        self._priority_notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._priority_notice.setWordWrap(True)
        self._priority_notice.setStyleSheet(
            "QLabel { background-color: #E8EAF6; color: #4E597A; border: 1px solid #9AA4B8;"
            " border-radius: 4px; padding: 6px; font-weight: bold; font-size: 11px; }"
        )
        self._priority_notice.hide()
        layout.addWidget(self._priority_notice)

        footer = QHBoxLayout()
        footer.addWidget(QLabel("α/β fondo:"))
        self._spin_bg_ab = QDoubleSpinBox()
        self._spin_bg_ab.setRange(0.1, 30.0)
        self._spin_bg_ab.setDecimals(1)
        self._spin_bg_ab.setValue(self._background_ab)
        self._spin_bg_ab.setSuffix(" Gy")
        self._spin_bg_ab.setToolTip("α/β del tejido no contorneado")
        self._spin_bg_ab.valueChanged.connect(self._on_bg_ab_changed)
        footer.addWidget(self._spin_bg_ab)
        footer.addWidget(QLabel("TRF fondo:"))
        self._spin_bg_trf = QDoubleSpinBox()
        self._spin_bg_trf.setRange(0.0, 1.0)
        self._spin_bg_trf.setDecimals(1)
        self._spin_bg_trf.setSingleStep(0.1)
        self._spin_bg_trf.setValue(self.background_trf_for(self._active_role))
        self._spin_bg_trf.setToolTip("TRF del tejido no contorneado")
        self._spin_bg_trf.valueChanged.connect(self._on_bg_trf_changed)
        self._spin_bg_ab.wheelEvent = lambda event: event.ignore()
        self._spin_bg_trf.wheelEvent = lambda event: event.ignore()
        footer.addWidget(self._spin_bg_trf)
        layout.addLayout(footer)

    # ------------------------------------------------- TRF por plan
    def set_roles(self, roles):
        """Define los roles (planes) para los que se editan los TRF.

        ``roles`` debe ser una lista de nombres ("primaria", "Previo 1", ...).
        """
        self._roles = list(roles)
        for role in self._roles:
            self._trfs_by_role.setdefault(role, [1.0] * len(self._trfs_by_role.get("primaria", [])))
            self._background_trf_by_role.setdefault(role, 1.0)
        # Volver a llenar el combo sin disparar la recarga de valores.
        combo = self._combo_trf_plan
        combo.blockSignals(True)
        combo.clear()
        for role in self._roles:
            combo.addItem(ip.role_label(role))
        if self._active_role not in self._roles:
            self._active_role = self._roles[0]
        combo.setCurrentIndex(self._roles.index(self._active_role))
        combo.blockSignals(False)
        self._sync_trf_widgets()

    def _on_trf_plan_changed(self, index):
        self._active_role = self._roles[index]
        self._sync_trf_widgets()

    def _sync_trf_widgets(self):
        """Recarga los spinboxes TRF (por estructura y fondo) del plan activo."""
        role = self._active_role
        if role == "primaria":
            # Solo se rellena la base si la longitud no coincide con la actual
            # (nº de estructuras). Si ya es válida se conserva: de lo contrario
            # se pisarían los TRFs restaurados desde un proyecto guardado.
            if len(self._trfs_by_role.get("primaria", [])) != len(self._alpha_betas):
                self._trfs_by_role["primaria"] = [1.0] * len(self._alpha_betas)
            self._background_trf_by_role.setdefault("primaria", 1.0)
        trfs = self._trfs_by_role.setdefault(
            role, [1.0] * len(self._alpha_betas))
        self._background_trf_by_role.setdefault(role, 1.0)
        self._spin_bg_trf.setValue(self._background_trf_by_role[role])
        self._set_trf_locked(self._spin_bg_trf, role,
                             unlocked_tooltip="TRF del tejido no contorneado")
        for i in range(self._list.count()):
            item = self._list.item(i)
            w = self._list.itemWidget(item)
            if w is None:
                continue
            spin = w.findChild(QDoubleSpinBox, "__trf_spin")
            if spin is not None:
                idx = w.struct_idx
                spin.blockSignals(True)
                spin.setValue(trfs[idx] if idx < len(trfs) else 1.0)
                spin.blockSignals(False)
                self._set_trf_locked(
                    spin, role,
                    unlocked_tooltip="Factor de recuperación tisular (TRF) para la dosis del plan activo"
                )

    def _set_trf_locked(self, spin, role, unlocked_tooltip=None):
        """Fija un spinbox TRF en solo lectura cuando el rol activo es el primario."""
        locked = role == "primaria"
        spin.setReadOnly(locked)
        spin.setButtonSymbols(
            QAbstractSpinBox.NoButtons if locked else QAbstractSpinBox.UpDownArrows
        )
        if locked:
            spin.setToolTip("TRF del plan primario (fijado a 1.0)")
        elif unlocked_tooltip is not None:
            spin.setToolTip(unlocked_tooltip)

    def trfs_by_role(self):
        """Devuelve el dict {role: [trf por estructura]}."""
        return {role: list(self._trfs_by_role.get(role, []))
                for role in self._roles}

    def background_trfs_by_role(self):
        return {role: float(self._background_trf_by_role.get(role, 1.0))
                for role in self._roles}

    def _trfs_for_active(self):
        return self._trfs_by_role.setdefault(
            self._active_role, [1.0] * len(self._alpha_betas))

    def _on_bg_ab_changed(self, value):
        self._background_ab = float(value)
        self.background_ab_changed.emit(self._background_ab)
        self.bio_params_changed.emit()

    def background_ab(self):
        return self._background_ab

    def set_background_ab(self, value):
        self._background_ab = float(value)
        self._spin_bg_ab.setValue(self._background_ab)

    def set_drag_enabled(self, enabled):
        self._list.setDragEnabled(bool(enabled))
        self._list.viewport().setAcceptDrops(bool(enabled))

    def clear(self, message=None):
        """Vacía la lista y muestra el mensaje indicado (o el genérico)."""
        self._list.clear()
        self._visible = []
        self._colors = []
        self._opacity = []
        self._alpha_betas = []
        self._names = []
        self._external = set()
        self._trfs_by_role = {"primaria": [1.0] * 0}
        self._background_trf_by_role = {"primaria": 1.0}
        self._roles = ["primaria"]
        self._active_role = "primaria"
        self._order = []
        self._msg.setText(message or "No se encontraron estructuras (RTSTRUCT).")
        self._msg.show()
        self._priority_notice.hide()

    def set_structures(self, names, colors, external=()):
        """Rellena la lista con las estructuras cargadas (todas visibles, α/β 3).

        ``external`` son los índices del contorno externo del paciente: se
        colocan al final de la lista y ya no se mueven de ahí.
        """
        self.clear()
        self._msg.hide()
        self._names = [str(n) for n in names]
        self._external = {int(i) for i in external}
        notice = (
            "Prioridad clínica: en zonas de solapamiento, la estructura "
            "situada más arriba en esta lista impondrá su valor de α/β sobre "
            "las inferiores al calcular la dosis biológica."
        )
        if self._external:
            notice += " El contorno externo va siempre el último."
        self._priority_notice.setText(notice)
        self._priority_notice.show()
        for idx, (name, color) in enumerate(zip(names, colors)):
            self._add_row(idx, name, color)
        self._apply_order(range(len(self._names)))
        self.structures_changed.emit()

    # ------------------------------------------------- estado persistente
    def get_state(self):
        """Serializa el estado visual/clínico del panel a un dict JSON-friendly."""
        self._rebuild_order()
        return {
            # Los nombres permiten restaurar por estructura y no por posición:
            # si el RTSTRUCT cambia de orden, cada α/β vuelve a su estructura.
            "names": list(self._names),
            "visible": [bool(v) for v in self._visible],
            "colors": [[int(c) for c in col] for col in self._colors],
            "opacity": [int(o) for o in self._opacity],
            "alpha_betas": [float(a) for a in self._alpha_betas],
            "trfs_by_role": {
                str(role): [float(v) for v in values]
                for role, values in self._trfs_by_role.items()
            },
            "background_trf_by_role": {
                str(role): float(v)
                for role, v in self._background_trf_by_role.items()
            },
            "roles": list(self._roles),
            "background_ab": float(self._background_ab),
            "order": list(self._order),
        }

    def set_state(self, state):
        """Restaura el estado del panel y sincroniza la interfaz visual.

        Debe llamarse con las filas ya creadas (tras ``set_structures`` y
        ``set_roles``, es decir, después de registrar). Cada valor guardado se
        asigna a la estructura del mismo NOMBRE; los proyectos antiguos sin
        nombres se restauran por posición, como antes. Los roles TRF son los
        del registro actual: de los guardados solo se toman los valores de los
        roles que siguen existiendo.

        Reordena las filas según ``order``, vuelca los valores en los widgets
        de cada fila (checkbox, color, slider, α/β), repuebla el combo de plan
        TRF y emite ``structures_reordered``, ``structures_changed`` y
        ``bio_params_changed``.

        Devuelve la lista de estructuras guardadas que no existen en el
        RTSTRUCT actual (sus valores no se han podido aplicar).
        """
        if not isinstance(state, dict):
            return []

        n = len(self._alpha_betas)
        saved_names = [str(x) for x in (state.get("names") or [])]

        # Correspondencia índice guardado -> índice actual.
        missing = []
        if saved_names:
            exact = {name: i for i, name in enumerate(self._names)}
            lower = {name.lower(): i for i, name in enumerate(self._names)}
            mapping = {}
            for j, name in enumerate(saved_names):
                i = exact.get(name, lower.get(name.lower()))
                if i is None or i in mapping.values():
                    missing.append(name)
                    continue
                mapping[j] = i
        else:
            # Proyecto guardado con una versión anterior (sin nombres): se
            # asume el mismo RTSTRUCT, con las estructuras en el mismo orden.
            mapping = {j: j for j in range(n)}

        def restore(values, target, conv):
            # Se escribe por índice para NO alterar la longitud de las listas
            # (el renderizador indexa por estructura y asume paridad).
            for j, v in enumerate(values or []):
                i = mapping.get(j)
                if i is not None and i < len(target):
                    target[i] = conv(v)

        restore(state.get("visible"), self._visible, bool)
        restore(state.get("colors"), self._colors, lambda c: [int(x) for x in c][:3])
        restore(state.get("opacity"), self._opacity, int)
        restore(state.get("alpha_betas"), self._alpha_betas, float)

        # Roles: los del registro actual (fijados con set_roles).
        if "primaria" not in self._roles:
            self._roles.insert(0, "primaria")
        if self._active_role not in self._roles:
            self._active_role = self._roles[0]
        saved_trfs = state.get("trfs_by_role") or {}
        saved_bg = state.get("background_trf_by_role") or {}
        for role in self._roles:
            values = [1.0] * n
            restore(saved_trfs.get(role), values, float)
            self._trfs_by_role[role] = values
            self._background_trf_by_role[role] = float(saved_bg.get(role, 1.0))

        self._background_ab = float(state.get("background_ab", self._background_ab))

        # Orden guardado (índices guardados) traducido a índices actuales.
        order = []
        for j in state.get("order") or []:
            i = mapping.get(int(j))
            if i is not None and i not in order:
                order.append(i)
        self._apply_order(order)
        # Volcar los valores del estado en los widgets de cada fila.
        self._sync_rows_from_state()

        if self._list.count() > 0:
            self._msg.hide()
            self._priority_notice.show()
        else:
            self._msg.show()
            self._priority_notice.hide()

        # Spinbox de α/β de fondo y combo de plan TRF.
        self._spin_bg_ab.blockSignals(True)
        self._spin_bg_ab.setValue(self._background_ab)
        self._spin_bg_ab.blockSignals(False)

        combo = self._combo_trf_plan
        combo.blockSignals(True)
        combo.clear()
        for role in self._roles:
            combo.addItem(ip.role_label(role))
        if self._active_role in self._roles:
            combo.setCurrentIndex(self._roles.index(self._active_role))
        combo.blockSignals(False)
        self._sync_trf_widgets()

        self.structures_reordered.emit(list(self._order))
        self.structures_changed.emit()
        self.bio_params_changed.emit()
        return missing

    def overridden_by_external(self, state):
        """Estructuras cuyo α/β o TRF anulaba el contorno externo en ``state``.

        Son las que el estado guardado tenía por debajo del contorno externo
        con valores distintos de los suyos. Hay que llamarlo después de
        ``set_state``, que ya lo ha llevado al final.
        """
        names = [str(x) for x in (state.get("names") or [])] or list(self._names)
        order = [int(j) for j in state.get("order") or [] if int(j) < len(names)]
        external = {self._names[i].lower() for i in self._external}

        def values(j):
            lists = [state.get("alpha_betas") or []]
            lists += [v for role, v in (state.get("trfs_by_role") or {}).items()
                      if role != "primaria"]
            return [float(v[j]) for v in lists if j < len(v)]

        affected = []
        above = None
        for j in order:
            if names[j].lower() in external:
                above = j if above is None else above
            elif above is not None and values(j) != values(above):
                affected.append(names[j])
        return affected

    def _row_of(self, struct_idx):
        """Fila (posición visual) que ocupa la estructura ``struct_idx``."""
        for row in range(self._list.count()):
            w = self._list.itemWidget(self._list.item(row))
            if w is not None and w.struct_idx == struct_idx:
                return row
        return None

    def _apply_order(self, order):
        """Reordena las filas del QListWidget según ``order``.

        Las filas se MUEVEN dentro del modelo con ``model().moveRow``, el
        mismo mecanismo que usa el drag & drop interno, que desplaza cada
        fila conservando su widget.

        No se deben sacar los ítems (``takeItem``/``removeItemWidget``) para
        volver a insertarlos: al desvincular un widget de su fila, Qt lo
        destruye con ``deleteLater()``. Si después se reinserta con
        ``setItemWidget``, la vista guarda un puntero a un widget que se
        destruye en el siguiente ciclo de eventos: las filas quedan en blanco
        y el siguiente repintado de la lista cierra la aplicación (segfault en
        ``QAbstractItemView::updateEditorGeometries``).
        """
        current = [
            self._list.itemWidget(self._list.item(r)).struct_idx
            for r in range(self._list.count())
            if self._list.itemWidget(self._list.item(r)) is not None
        ]
        desired = [idx for idx in order if idx in current]
        desired += [idx for idx in current if idx not in desired]
        desired = self._external_last(desired)
        model = self._list.model()
        self._restoring_order = True
        try:
            for target, struct_idx in enumerate(desired):
                row = self._row_of(struct_idx)
                # Las posiciones < target ya están colocadas, así que row >= target
                # y el movimiento siempre es hacia arriba (destino = target).
                if row is not None and row != target:
                    model.moveRow(QModelIndex(), row, QModelIndex(), target)
        finally:
            self._restoring_order = False
        self._rebuild_order()

    def _external_last(self, order):
        """El mismo orden, con el contorno externo al final."""
        return ([i for i in order if i not in self._external]
                + [i for i in order if i in self._external])

    def _sync_rows_from_state(self):
        """Vuelca los valores del estado en los widgets de cada fila."""
        for i in range(self._list.count()):
            item = self._list.item(i)
            w = self._list.itemWidget(item)
            if w is None:
                continue
            idx = w.struct_idx
            checkbox = w.findChild(QCheckBox)
            if checkbox is not None and idx < len(self._visible):
                checkbox.blockSignals(True)
                checkbox.setChecked(self._visible[idx])
                checkbox.blockSignals(False)
            color_btn = w.findChild(QPushButton)
            if color_btn is not None and idx < len(self._colors):
                self._apply_swatch(color_btn, self._colors[idx])
            slider = w.findChild(QSlider)
            if slider is not None and idx < len(self._opacity):
                slider.blockSignals(True)
                slider.setValue(self._opacity[idx])
                slider.blockSignals(False)
                opacity_label = w.findChild(QLabel, "__opacity_label")
                if opacity_label is not None:
                    opacity_label.setText(f"{self._opacity[idx]}%")
            trf_spin = w.findChild(QDoubleSpinBox, "__trf_spin")
            for spin in w.findChildren(QDoubleSpinBox):
                if spin is trf_spin:
                    continue
                if idx < len(self._alpha_betas):
                    spin.blockSignals(True)
                    spin.setValue(self._alpha_betas[idx])
                    spin.blockSignals(False)

    def _add_row(self, idx, name, color):
        row = QWidget()
        vbox = QVBoxLayout(row)
        vbox.setContentsMargins(2, 2, 2, 2)
        vbox.setSpacing(2)
        row.struct_idx = idx

        header = QHBoxLayout()
        checkbox = QCheckBox()
        checkbox.setChecked(True)
        checkbox.setToolTip("Mostrar / ocultar la estructura")
        color_btn = QPushButton()
        color_btn.setFixedSize(26, 22)
        color_btn.setToolTip("Cambiar el color de la estructura")
        is_external = idx in self._external
        name_label = QLabel(f"{name} (contorno externo)" if is_external else name)
        name_label.setWordWrap(True)
        if is_external:
            name_label.setToolTip(
                "Contorno externo del paciente, según el tipo EXTERNAL del "
                "RTSTRUCT. Va siempre el último: su α/β y su TRF solo se usan "
                "donde no hay otra estructura."
            )
        ab_spin = QDoubleSpinBox()
        ab_spin.setRange(0.1, 30.0)
        ab_spin.setDecimals(1)
        ab_spin.setValue(3.0)
        ab_spin.setSuffix(" Gy")
        ab_spin.setToolTip("α/β de esta estructura (Gy)")
        ab_spin.wheelEvent = lambda event: event.ignore()
        header.addWidget(checkbox)
        header.addWidget(color_btn)
        header.addWidget(name_label, 1)
        header.addWidget(QLabel("α/β:"))
        header.addWidget(ab_spin)
        vbox.addLayout(header)

        slider_row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(0)
        slider.setToolTip("Opacidad del relleno (0 = solo contorno)")
        value_label = QLabel("0%")
        value_label.setObjectName("__opacity_label")
        value_label.setFixedWidth(36)
        value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider_row.addWidget(slider, 1)
        slider_row.addWidget(value_label)
        trf_label = QLabel("TRF:")
        trf_label.setToolTip("Factor de recuperación tisular (TRF) para la dosis del plan activo")
        trf_spin = QDoubleSpinBox()
        trf_spin.setObjectName("__trf_spin")
        trf_spin.setRange(0.0, 1.0)
        trf_spin.setDecimals(1)
        trf_spin.setSingleStep(0.1)
        trf_spin.setValue(self._trfs_for_active()[idx] if idx < len(self._trfs_for_active()) else 1.0)
        trf_spin.setFixedWidth(52)
        trf_spin.setToolTip("Factor de recuperación tisular (TRF) para la dosis del plan activo")
        trf_spin.valueChanged.connect(lambda v, i=idx: self._on_trf_changed(i, v))
        trf_spin.wheelEvent = lambda event: event.ignore()
        slider_row.addWidget(trf_label)
        slider_row.addWidget(trf_spin)
        vbox.addLayout(slider_row)

        self._apply_swatch(color_btn, color)
        checkbox.toggled.connect(lambda checked, i=idx: self._on_visibility_toggled(i, checked))
        slider.valueChanged.connect(lambda v, i=idx: self._on_opacity_changed(i, v))
        slider.valueChanged.connect(lambda v, lbl=value_label: lbl.setText(f"{v}%"))
        color_btn.clicked.connect(lambda _=False, i=idx: self._on_color_clicked(i))
        ab_spin.valueChanged.connect(lambda v, i=idx: self._on_ab_changed(i, v))

        item = QListWidgetItem()
        item.setSizeHint(row.sizeHint())
        if is_external:
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDragEnabled)
        self._list.addItem(item)
        self._list.setItemWidget(item, row)
        self._visible.append(True)
        self._colors.append([int(c) for c in color])
        self._opacity.append(0)
        self._alpha_betas.append(3.0)
        for role in self._roles:
            self._trfs_by_role.setdefault(role, [])
            self._trfs_by_role[role].append(1.0)

    def _rebuild_order(self):
        """Reconstruye el orden visual leyendo el índice de cada fila.

        El contorno externo cuenta siempre como el último, aunque su fila
        todavía no lo esté (ver ``_on_rows_moved``).
        """
        order = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            widget = self._list.itemWidget(item)
            if widget is not None:
                order.append(widget.struct_idx)
            else:
                order.append(i)
        self._order = self._external_last(order)

    def _on_rows_moved(self, *args):
        if self._restoring_order:
            # set_state reordena fila a fila y emite las señales una sola vez al final.
            return
        self._rebuild_order()
        # Si se ha soltado una fila por debajo del contorno externo, este vuelve
        # al final. Se hace al terminar el arrastre: mover filas mientras Qt
        # todavía lo está procesando no es seguro.
        QTimer.singleShot(0, lambda: self._apply_order(self._order))
        self.structures_reordered.emit(self._order)
        self.structures_changed.emit()
        self.bio_params_changed.emit()

    @staticmethod
    def _apply_swatch(button, color):
        r, g, b = color
        button.setStyleSheet(f"background-color: rgb({r},{g},{b});")

    def order(self):
        """Índices de estructura en orden visual (arriba -> abajo)."""
        return list(self._order)

    def visibles(self):
        """Estado de visibilidad de cada estructura (bool), por índice."""
        return list(self._visible)

    def colors(self):
        """Color actual de cada estructura ([r, g, b] 0-255), por índice."""
        return [list(c) for c in self._colors]

    def opacities(self):
        """Opacidad actual (int 0-100), por índice de estructura."""
        return list(self._opacity)

    def alpha_betas(self):
        """α/β (Gy) de cada estructura, por índice."""
        return list(self._alpha_betas)

    def trfs(self):
        """TRF de cada estructura del plan activo, por índice."""
        return list(self._trfs_for_active())

    def background_trf(self):
        return self._background_trf_by_role.get(self._active_role, 1.0)

    def set_background_trf(self, value):
        self._background_trf_by_role[self._active_role] = float(value)
        self._spin_bg_trf.setValue(self._background_trf_by_role[self._active_role])

    def background_trf_for(self, role):
        return self._background_trf_by_role.get(role, 1.0)

    # ------------------------------------------------------- señales
    def _on_visibility_toggled(self, idx, checked):
        self._visible[idx] = bool(checked)
        self.structures_changed.emit()

    def _on_opacity_changed(self, idx, value):
        self._opacity[idx] = value
        self.structures_changed.emit()

    def _on_ab_changed(self, idx, value):
        self._alpha_betas[idx] = float(value)
        self.structures_changed.emit()
        self.bio_params_changed.emit()

    def _on_trf_changed(self, idx, value):
        trfs = self._trfs_by_role.setdefault(
            self._active_role, [1.0] * len(self._alpha_betas))
        while len(trfs) <= idx:
            trfs.append(1.0)
        trfs[idx] = float(value)
        self.structures_changed.emit()
        self.bio_params_changed.emit()

    def _on_bg_trf_changed(self, value):
        self._background_trf_by_role[self._active_role] = float(value)
        self.bio_params_changed.emit()

    def _on_color_clicked(self, idx):
        chosen = QColorDialog.getColor(QColor(*self._colors[idx]), self, "Color de la estructura")
        if not chosen.isValid():
            return
        self._colors[idx] = [chosen.red(), chosen.green(), chosen.blue()]
        for i in range(self._list.count()):
            w = self._list.itemWidget(self._list.item(i))
            if w is not None and w.struct_idx == idx:
                self._apply_swatch(w.findChild(QPushButton), self._colors[idx])
                break
        self.structures_changed.emit()


class DVHWidget(QWidget):
    """Cuadrante dedicado al histograma dosis-volumen (DVH).

    Muestra una curva por estructura visible: porcentaje de volumen que recibe
    al menos una dosis dada (Gy). Cruceta interactiva con snapping al hacer
    clic y arrastrar sobre las curvas. Doble clic -> maximizar.
    """

    maximizeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._plot = pg.PlotWidget()
        self._plot.setBackground("k")
        self._plot.setLabel("bottom", "Dosis", units="Gy")
        self._plot.setLabel("left", "Volumen", units="%")
        self._plot.addLegend(offset=(10, 10))
        self._plot.showGrid(x=True, y=True, alpha=0.25)
        self._plot.getViewBox().setMouseEnabled(x=False, y=False)
        self._curves = []          # [{name, x, y, color}] del modo activo
        self._dragging = False     # True mientras el botón izquierdo está presionado

        # Cruceta: líneas verticales/horizontales + texto de datos.
        self._vline = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen("w", style=Qt.PenStyle.DashLine, width=1),
        )
        self._hline = pg.InfiniteLine(
            angle=0, movable=False,
            pen=pg.mkPen("w", style=Qt.PenStyle.DashLine, width=1),
        )
        self._crosshair_text = pg.TextItem("", color="w", anchor=(0, 1))
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self._crosshair_text.setVisible(False)
        self._plot.addItem(self._vline)
        self._plot.addItem(self._hline)
        self._plot.addItem(self._crosshair_text)

        self._plot.installEventFilter(self)
        self._plot.getViewBox().scene().sigMouseMoved.connect(self._on_mouse_moved)

        self._title = QLabel("DVH (dosis-volumen)")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(True)
        self._msg = QLabel("Selecciona estructuras para calcular el DVH.")
        self._msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._msg.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(self._title)
        layout.addWidget(self._msg)
        layout.addWidget(self._plot, 1)

    def eventFilter(self, obj, event):
        if obj is self._plot:
            etype = event.type()
            if etype == QEvent.Type.MouseButtonDblClick:
                self.maximizeRequested.emit()
                return True
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                self._snap_to_nearest(event.position())
                return False
            if etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._dragging = False
                return False
        return super().eventFilter(obj, event)

    def set_dose_label(self, text):
        """Indica en el título de qué dosis son las curvas ("" si no hay)."""
        self._title.setText(f"DVH: {text}" if text else "DVH (dosis-volumen)")

    def show_message(self, text):
        """Muestra un aviso y oculta la gráfica."""
        self._curves = []
        self._msg.setText(text)
        self._msg.show()
        self._plot.hide()

    def _hide_crosshair(self):
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self._crosshair_text.setVisible(False)

    def clear(self):
        """Borra las curvas actuales y la cruceta."""
        self._plot.clear()
        self._curves = []
        self._hide_crosshair()
        self._dragging = False
        # Re-añadir los elementos de la cruceta al PlotItem.
        self._plot.addItem(self._vline)
        self._plot.addItem(self._hline)
        self._plot.addItem(self._crosshair_text)

    def update_curves(self, dose_array, names, masks, colors, visibles):
        """Dibuja una curva DVH por estructura visible.

        `dose_array` es la dosis activa (física/BED/EQD2) sobre la rejilla del
        primario; el resto de argumentos describen las estructuras cargadas.
        """
        self._plot.clear()
        self._curves = []
        self._hide_crosshair()
        self._dragging = False
        # Re-añadir los elementos de la cruceta al PlotItem.
        self._plot.addItem(self._vline)
        self._plot.addItem(self._hline)
        self._plot.addItem(self._crosshair_text)
        if dose_array is None or names is None or not len(names):
            self.show_message("No hay estructuras ni dosis para calcular el DVH.")
            return
        any_drawn = False
        for name, mask, color, visible in zip(names, masks, colors, visibles):
            if not visible:
                continue
            x, y = ip.compute_dvh(dose_array, mask)
            if x.size <= 1:
                continue
            self._plot.plot(x, y, pen=pg.mkPen(QColor(*color), width=2), name=name)
            self._curves.append({"name": name, "x": x, "y": y,
                                 "color": [int(c) for c in color]})
            any_drawn = True
        if any_drawn:
            self._msg.hide()
            self._plot.show()
        else:
            self.show_message("Ninguna estructura visible. Marca una para ver su DVH.")

    def _snap_to_nearest(self, screen_pos):
        """Ancla la cruceta al punto de curva más cercano a la posición dada."""
        if not self._curves or not self._plot.isVisible():
            return
        vb = self._plot.getViewBox()
        p = vb.mapSceneToView(screen_pos)
        xmin, xmax = vb.viewRange()[0]
        if not (xmin <= p.x() <= xmax):
            return
        best = None
        for c in self._curves:
            x = np.asarray(c["x"])
            y = np.asarray(c["y"])
            idx = int(np.argmin(np.abs(x - p.x())))
            dist = (p.x() - x[idx]) ** 2 + (p.y() - y[idx]) ** 2
            if best is None or dist < best[0]:
                best = (dist, c, idx)
        if best is None:
            return
        _, c, idx = best
        x_val = float(np.asarray(c["x"])[idx])
        y_val = float(np.asarray(c["y"])[idx])
        pen_color = QColor(*c["color"])
        dash_pen = pg.mkPen(pen_color, style=Qt.PenStyle.DashLine, width=1)
        self._vline.setPen(dash_pen)
        self._hline.setPen(dash_pen)
        self._vline.setValue(x_val)
        self._hline.setValue(y_val)
        self._vline.setVisible(True)
        self._hline.setVisible(True)
        self._crosshair_text.setColor(pen_color)
        self._crosshair_text.setText(
            f"{c['name']}  |  {x_val:.2f} Gy  |  {y_val:.2f} %"
        )
        self._crosshair_text.setPos(x_val, y_val)
        self._crosshair_text.setVisible(True)

    def _on_mouse_moved(self, pos):
        """Actualiza la cruceta durante el arrastre (drag)."""
        if self._dragging and self._curves and self._plot.isVisible():
            self._snap_to_nearest(pos)


class ConstraintPanel(QWidget):
    """Panel de restricciones clínicas del DVH (evaluación en vivo).

    Permite añadir restricciones (D_max/D_mean/D_min/D_Volumen/V_Dosis) sobre
    estructuras cargadas, con operador de límite máx (≤) o mín (≥) y unidad de
    volumen %/cc cuando aplica. Emite `request_evaluate` cada vez que cambia
    algo de la configuración; `MainWindow` responde llamando a
    `evaluate(dvhs)` con los `StructureDVH` en caché.
    """

    request_evaluate = Signal()
    request_uncertainty = Signal(float)   # radio de la esfera de error (mm)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._constraints = []   # (structure_name, DVHConstraint)
        self._results = {}       # id(constraint) -> ConstraintResult
        # Incertidumbre de registro: id(constraint) -> (constraint, resultado)
        # y datos del cálculo ({"mode", "radius"}) para mostrarlo solo cuando
        # la dosis visible es la misma con la que se calculó.
        self._unc_results = {}
        self._unc_info = None
        self._dose_context = ("physical", True)   # (modo, ¿suma total?)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # --- Configurador de una nueva restricción ------------------------
        config = QGroupBox("Nueva restricción")
        form = QGridLayout(config)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)

        form.addWidget(QLabel("Estructura:"), 0, 0)
        self._combo_structure = QComboBox()
        self._combo_structure.currentIndexChanged.connect(lambda _: self.request_evaluate.emit())
        form.addWidget(self._combo_structure, 0, 1, 1, 3)

        self._combo_metric = QComboBox()
        self._combo_metric.addItem("D_max (dosis máxima)", "dmax")
        self._combo_metric.addItem("D_mean (dosis media)", "dmean")
        self._combo_metric.addItem("D_min (dosis mínima)", "dmin")
        self._combo_metric.addItem("D_V (dosis en un volumen)", "dvol")
        self._combo_metric.addItem("V_D (volumen que recibe una dosis)", "vdose")
        form.addWidget(QLabel("Métrica:"), 1, 0)
        form.addWidget(self._combo_metric, 1, 1)

        self._combo_op = QComboBox()
        self._combo_op.addItem("≤ (límite máximo)", "max")
        self._combo_op.addItem("≥ (límite mínimo)", "min")
        form.addWidget(QLabel("Operador:"), 1, 2)
        form.addWidget(self._combo_op, 1, 3)

        self._val_box = QWidget()
        self._val_layout = QHBoxLayout(self._val_box)
        self._val_layout.setContentsMargins(0, 0, 0, 0)
        self._val_layout.setSpacing(4)
        self._lbl_val = QLabel("Volumen:")
        self._spin_val = QDoubleSpinBox()
        self._spin_val.setRange(0.0, 100000.0)
        self._spin_val.setDecimals(2)
        self._spin_val.setValue(2.0)
        self._combo_unit = QComboBox()
        self._combo_unit.addItem("%", "pct")
        self._combo_unit.addItem("cc", "cc")
        self._val_layout.addWidget(self._lbl_val)
        self._val_layout.addWidget(self._spin_val)
        form.addWidget(self._val_box, 2, 0, 1, 2)

        self._limit_box = QWidget()
        self._limit_layout = QHBoxLayout(self._limit_box)
        self._limit_layout.setContentsMargins(0, 0, 0, 0)
        self._limit_layout.setSpacing(4)
        self._lbl_limit = QLabel("Límite dosis (Gy):")
        self._spin_limit = QDoubleSpinBox()
        self._spin_limit.setRange(0.0, 100000.0)
        self._spin_limit.setDecimals(2)
        self._spin_limit.setValue(50.0)
        self._lbl_tolerance = QLabel("Tolerancia (+/-):")
        self._spin_tolerance = QDoubleSpinBox()
        self._spin_tolerance.setRange(0.0, 100000.0)
        self._spin_tolerance.setDecimals(2)
        self._spin_tolerance.setValue(0.0)
        self._limit_layout.addWidget(self._lbl_limit)
        self._limit_layout.addWidget(self._spin_limit)
        self._limit_layout.addWidget(self._lbl_tolerance)
        self._limit_layout.addWidget(self._spin_tolerance)
        form.addWidget(self._limit_box, 2, 2, 1, 2)

        self._combo_metric.currentIndexChanged.connect(lambda _: self._on_metric_changed())
        self._combo_op.currentIndexChanged.connect(lambda _: self.request_evaluate.emit())
        self._spin_val.valueChanged.connect(lambda _: self.request_evaluate.emit())
        self._spin_limit.valueChanged.connect(lambda _: self.request_evaluate.emit())
        self._spin_tolerance.valueChanged.connect(lambda _: self.request_evaluate.emit())
        self._combo_unit.currentIndexChanged.connect(lambda _: self.request_evaluate.emit())

        btn_row = QHBoxLayout()
        self._btn_add = QPushButton("Añadir restricción")
        self._btn_add.clicked.connect(self._on_add)
        self._btn_clear = QPushButton("Limpiar todas")
        self._btn_clear.clicked.connect(self._on_clear)
        self._btn_save_template = QPushButton("Guardar Plantilla")
        self._btn_save_template.setToolTip("Exporta las restricciones actuales a un archivo JSON.")
        self._btn_save_template.clicked.connect(self._save_constraints_template)
        self._btn_load_template = QPushButton("Cargar Plantilla")
        self._btn_load_template.setToolTip("Importa restricciones desde un archivo JSON y reemplaza las actuales.")
        self._btn_load_template.clicked.connect(self._load_constraints_template)
        btn_row.addWidget(self._btn_add)
        btn_row.addWidget(self._btn_clear)
        btn_row.addWidget(self._btn_save_template)
        btn_row.addWidget(self._btn_load_template)
        btn_row.addStretch(1)
        form.addLayout(btn_row, 3, 0, 1, 4)

        layout.addWidget(config)
        self._on_metric_changed()

        # --- Incertidumbre del registro rígido -----------------------------
        unc_box = QGroupBox("Incertidumbre del registro rígido (intervalo y peor caso)")
        unc_layout = QGridLayout(unc_box)
        unc_layout.setHorizontalSpacing(8)
        unc_layout.setVerticalSpacing(4)
        unc_layout.addWidget(QLabel("Radio de error:"), 0, 0)
        self._spin_unc_radius = QDoubleSpinBox()
        self._spin_unc_radius.setRange(0.5, 20.0)
        self._spin_unc_radius.setSingleStep(0.5)
        self._spin_unc_radius.setDecimals(1)
        self._spin_unc_radius.setValue(5.0)
        self._spin_unc_radius.setSuffix(" mm")
        self._spin_unc_radius.setToolTip(
            "Error máximo de traslación supuesto en el registro (matriz del SRO) "
            "de cada CT previo."
        )
        unc_layout.addWidget(self._spin_unc_radius, 0, 1)
        self._btn_unc = QPushButton("Calcular peor caso")
        self._btn_unc.setToolTip(
            "Desplaza la dosis de cada plan previo dentro de una esfera del radio "
            "indicado y busca, para cada restricción, la posición más desfavorable "
            "(≤: la que más sube el valor; ≥: la que más lo baja) y la más "
            "favorable, para dar el resultado como intervalo. La dosis "
            "primaria y las estructuras no se mueven. Se calcula sobre la suma "
            "total en el modo de dosis activo (Física, BED o EQD2)."
        )
        self._btn_unc.clicked.connect(
            lambda: self.request_uncertainty.emit(float(self._spin_unc_radius.value()))
        )
        unc_layout.addWidget(self._btn_unc, 0, 2)
        self._progress_unc = QProgressBar()
        self._progress_unc.setVisible(False)
        unc_layout.addWidget(self._progress_unc, 0, 3)
        unc_layout.setColumnStretch(3, 1)
        self._lbl_unc_status = QLabel(
            "Supone un error de traslación en el registro de cada CT previo y "
            "busca la posición más desfavorable para cada restricción."
        )
        self._lbl_unc_status.setWordWrap(True)
        self._lbl_unc_status.setStyleSheet("color: #555555;")
        unc_layout.addWidget(self._lbl_unc_status, 1, 0, 1, 4)
        layout.addWidget(unc_box)

        # --- Lista de restricciones y resultados ---------------------------
        self._lbl_dose = QLabel()
        self._lbl_dose.setWordWrap(True)
        self._lbl_dose.hide()
        layout.addWidget(self._lbl_dose)
        self._msg = QLabel("Añade restricciones para evaluar el cumplimiento del plan.")
        self._msg.setWordWrap(True)
        layout.addWidget(self._msg)

        self._list_widget = QWidget()
        self._list_layout = QVBoxLayout(self._list_widget)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(4)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._list_widget)
        layout.addWidget(scroll, 1)

    # ------------------------------------------------------- selección métrica
    def _move_unit_to(self, target):
        """Coloca el combo de unidad en la fila del valor o del límite."""
        for box_layout in (self._val_layout, self._limit_layout):
            box_layout.removeWidget(self._combo_unit)
        if target == "val":
            self._val_layout.addWidget(self._combo_unit)
            self._combo_unit.show()
        elif target == "limit":
            self._limit_layout.insertWidget(2, self._combo_unit)
            self._combo_unit.show()
        else:
            self._combo_unit.hide()
            self._combo_unit.setParent(None)

    def _on_metric_changed(self):
        metric = self._combo_metric.currentData()
        if metric in ("dmax", "dmean", "dmin"):
            self._val_box.hide()
            self._move_unit_to(None)
            self._lbl_limit.setText("Límite dosis (Gy):")
            self._spin_limit.setSuffix(" Gy")
        elif metric == "dvol":
            self._val_box.show()
            self._lbl_val.setText("Volumen:")
            self._spin_val.setSuffix("")
            self._lbl_limit.setText("Límite dosis (Gy):")
            self._spin_limit.setSuffix(" Gy")
            self._move_unit_to("val")
        else:  # vdose
            self._val_box.show()
            self._lbl_val.setText("Dosis (Gy):")
            self._spin_val.setSuffix(" Gy")
            self._lbl_limit.setText("Límite volumen:")
            self._spin_limit.setSuffix("")
            self._move_unit_to("limit")
        self.request_evaluate.emit()

    # ------------------------------------------------------------- acciones
    def set_structures(self, names):
        """Actualiza el desplegable de estructuras disponibles."""
        self._combo_structure.blockSignals(True)
        self._combo_structure.clear()
        for name in names or []:
            self._combo_structure.addItem(name)
        self._combo_structure.blockSignals(False)
        self._btn_add.setEnabled(self._combo_structure.count() > 0)

    def clear(self):
        """Vacía la lista de restricciones."""
        self._constraints = []
        self._results = {}
        self._unc_results = {}
        self._unc_info = None
        self._rebuild_list()

    # ------------------------------------------- incertidumbre de registro
    _MODE_LABELS = {"physical": "Física", "bed": "BED", "eqd2": "EQD2"}

    def constraints(self):
        """Copia de la lista [(nombre de estructura, DVHConstraint)]."""
        return list(self._constraints)

    def uncertainty_radius(self):
        return float(self._spin_unc_radius.value())

    def set_uncertainty_radius(self, value):
        try:
            self._spin_unc_radius.setValue(float(value))
        except (TypeError, ValueError):
            pass

    def uncertainty_report(self):
        """Estado del cálculo para el informe: None o (info, ¿aplicable?).

        Es aplicable si corresponde a la dosis que se está mostrando (mismo
        modo y suma total); si es de otro modo el informe solo lo indica.
        """
        if not self._unc_results or self._unc_info is None:
            return None
        applicable = self._dose_context == (self._unc_info.get("mode"), True)
        return dict(self._unc_info), applicable

    def uncertainty_for(self, constraint):
        """Resultado de incertidumbre de una restricción (o None)."""
        return self._uncertainty_for(constraint)

    @classmethod
    def mode_label(cls, mode):
        return cls._MODE_LABELS.get(mode, str(mode))

    @staticmethod
    def uncertainty_range(unc):
        """(bajo, alto, Δ bajo, Δ alto, ¿el peor es el alto?) de un resultado."""
        nominal = unc["nominal"].actual
        worst = unc["worst"].actual
        best = unc.get("best").actual if unc.get("best") is not None else nominal
        low, high = min(worst, best, nominal), max(worst, best, nominal)
        worst_is_high = worst >= best
        return low, high, low - nominal, high - nominal, worst_is_high

    def set_dose_context(self, mode, is_sum):
        """Modo de dosis visible y si se ve la suma total (no un plan suelto)."""
        self._dose_context = (mode, bool(is_sum))

    def set_dose_label(self, text, alert=False):
        """Dosis con la que se evalúan las restricciones ("" si no hay).

        ``alert`` la resalta: no es toda la dosis acumulada o no está al día.
        """
        style = f"QLabel {{ {_ALERT_STYLE if alert else _INFO_STYLE} }}"
        if self._lbl_dose.styleSheet() != style:
            self._lbl_dose.setStyleSheet(style)
        self._lbl_dose.setText(text)
        self._lbl_dose.setVisible(bool(text))

    def set_uncertainty_busy(self, busy):
        """Bloquea el botón y muestra la barra de progreso durante el cálculo."""
        self._btn_unc.setEnabled(not busy)
        self._spin_unc_radius.setEnabled(not busy)
        self._progress_unc.setVisible(busy)
        if busy:
            self._progress_unc.setValue(0)

    def set_uncertainty_progress(self, frac, label):
        self._progress_unc.setValue(int(max(0.0, min(100.0, float(frac)))))
        self._lbl_unc_status.setText(str(label))

    def set_uncertainty_status(self, text):
        self._lbl_unc_status.setText(str(text))

    def set_uncertainty_results(self, pairs, info):
        """Guarda los resultados: `pairs` = [(DVHConstraint, dict de resultado)]."""
        self._unc_results = {id(c): (c, r) for c, r in pairs}
        self._unc_info = dict(info)
        mode = self._MODE_LABELS.get(info.get("mode"), "?")
        self._lbl_unc_status.setText(
            f"Intervalo y peor caso calculados con un error de hasta {info.get('radius', 0):g} mm "
            f"en el registro de cada CT previo (dosis {mode}, suma total)."
        )
        self._rebuild_list()

    def clear_uncertainty(self, message=None):
        """Descarta los resultados (las dosis o los datos han cambiado)."""
        had = bool(self._unc_results)
        self._unc_results = {}
        self._unc_info = None
        if message is not None and had:
            self._lbl_unc_status.setText(message)
        if had:
            self._rebuild_list()

    def _uncertainty_for(self, constraint):
        entry = self._unc_results.get(id(constraint))
        if entry is None or entry[0] is not constraint:
            return None
        return entry[1]

    @staticmethod
    def _format_shift(vec):
        return "(" + ", ".join(f"{v:+.1f}" for v in np.asarray(vec, dtype=float)) + ") mm"

    @classmethod
    def format_shifts(cls, shifts):
        """Texto "Previo 1: (+0.0, +4.6, -1.9) mm; Previo 2: ..."."""
        return "; ".join(f"{role}: {cls._format_shift(t)}" for role, t in shifts.items())

    def _uncertainty_widget(self, constraint):
        """Línea con el peor caso de la restricción (o None si no hay)."""
        unc = self._uncertainty_for(constraint)
        if unc is None or self._unc_info is None:
            return None
        label = QLabel()
        label.setWordWrap(True)
        mode = self._unc_info.get("mode")
        if self._dose_context != (mode, True):
            label.setText(
                f"Peor caso calculado sobre la suma total en dosis "
                f"{self._MODE_LABELS.get(mode, '?')}: selecciona ese modo y "
                "'Suma total' para verlo."
            )
            label.setStyleSheet("color: #888888; font-style: italic;")
            return label
        if "error" in unc:
            label.setText(f"Peor caso: no evaluable ({unc['error']})")
            label.setStyleSheet("color: #b8860b;")
            return label
        worst = unc["worst"]
        if worst.passed:
            mark, color = "✅", "#2e7d32"
        elif worst.warning:
            mark, color = "❗", "#f57c00"
        else:
            mark, color = "❌", "#d32f2f"
        radius = self._unc_info.get("radius", 0.0)
        unit = worst.unit
        low, high, d_low, d_high, worst_is_high = self.uncertainty_range(unc)
        low_txt = f"{low:.2f}"
        high_txt = f"{high:.2f}"
        d_low_txt = f"{d_low:+.2f}"
        d_high_txt = f"{d_high:+.2f}"
        if worst_is_high:
            high_txt, d_high_txt = f"<b>{high_txt}</b>", f"<b>{d_high_txt}</b>"
        else:
            low_txt, d_low_txt = f"<b>{low_txt}</b>", f"<b>{d_low_txt}</b>"
        label.setText(
            f"{mark} <b>Error de registro ±{radius:g} mm:</b> "
            f"{low_txt} – {high_txt} {unit} "
            f"({d_low_txt} / {d_high_txt} respecto a {unc['nominal'].actual:.2f}) "
            f"— peor caso con la dosis previa desplazada {self.format_shifts(unc['shifts'])}"
        )
        label.setStyleSheet(f"color: {color};")
        best_shifts = unc.get("best_shifts") or {}
        label.setToolTip(
            "Intervalo de la restricción con un error de registro de hasta "
            f"{radius:g} mm en cada CT previo. En negrita, el extremo más "
            "desfavorable (el icono dice si se cumple en ese caso).\n"
            f"Peor caso: {worst.actual:.2f} {unit} — {self.format_shifts(unc['shifts'])}\n"
            + (f"Mejor caso: {unc['best'].actual:.2f} {unit} — "
               f"{self.format_shifts(best_shifts)}\n" if unc.get("best") is not None else "")
            + "Desplazamiento de la dosis de cada plan previo respecto al CT "
            "primario, en coordenadas DICOM del paciente (x, y, z):\n"
            "  x: + hacia la izquierda del paciente\n"
            "  y: + hacia posterior\n"
            "  z: + hacia craneal"
        )
        return label

    def _on_add(self):
        name = self._combo_structure.currentText()
        if not name:
            return
        metric = self._combo_metric.currentData()
        op = self._combo_op.currentData()
        tolerance = self._spin_tolerance.value()
        if metric == "dmax":
            constraint = ip.DMaxConstraint(self._spin_limit.value(), op, tolerance=tolerance)
        elif metric == "dmean":
            constraint = ip.DMeanConstraint(self._spin_limit.value(), op, tolerance=tolerance)
        elif metric == "dmin":
            constraint = ip.DMinConstraint(self._spin_limit.value(), op, tolerance=tolerance)
        elif metric == "dvol":
            constraint = ip.DAtVolumeConstraint(
                self._spin_val.value(), self._combo_unit.currentData(),
                self._spin_limit.value(), op, tolerance=tolerance,
            )
        else:  # vdose
            constraint = ip.VAtDoseConstraint(
                self._spin_val.value(), self._spin_limit.value(),
                self._combo_unit.currentData(), op, tolerance=tolerance,
            )
        self._constraints.append((name, constraint))
        self._results[id(constraint)] = None
        self.request_evaluate.emit()

    def _on_clear(self):
        self.clear()

    def _remove_constraint(self, constraint):
        """Elimina una única restricción de la lista."""
        self._constraints = [
            (n, c) for n, c in self._constraints if c is not constraint
        ]
        self._results.pop(id(constraint), None)
        self._unc_results.pop(id(constraint), None)
        self._rebuild_list()
        self.request_evaluate.emit()

    # ------------------------------------------------------------ evaluación
    def evaluate(self, dvhs):
        """Re-evalúa todas las restricciones con los `StructureDVH` dados.

        `dvhs` mapea nombre de estructura -> `ip.StructureDVH`.
        """
        dvhs = dvhs or {}
        self._results = {}
        for name, constraint in self._constraints:
            dvh = dvhs.get(name)
            if dvh is None:
                self._results[id(constraint)] = ip.ConstraintResult(
                    0.0, 0.0, False, "Sin curva DVH (¿estructura sin dosis?)"
                )
                continue
            try:
                self._results[id(constraint)] = constraint.evaluate(dvh)
            except Exception as exc:  # noqa: BLE001 - nunca debe romper el panel
                self._results[id(constraint)] = ip.ConstraintResult(
                    0.0, 0.0, False, f"Error evaluando: {exc}"
                )
        self._rebuild_list()

    def _rebuild_list(self):
        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not self._constraints:
            self._msg.setText("Añade restricciones para evaluar el cumplimiento del plan.")
            self._msg.show()
            return
        self._msg.hide()
        self._constraints.sort(key=lambda t: t[0].lower())
        for name, constraint in self._constraints:
            self._list_layout.addWidget(self._row_widget(name, constraint))
        self._list_layout.addStretch(1)

    def _row_widget(self, name, constraint):
        """Fila con el resultado: estructura, métrica, valor real/límite y ✅/❗/❌."""
        result = self._results.get(id(constraint))
        passed = result is not None and result.passed
        warning = result is not None and getattr(result, "warning", False)
        if passed:
            mark, color, tip = "✅", "#2e7d32", "Restricción cumplida"
        elif warning:
            mark, color, tip = "❗", "#f57c00", "Restricción en alerta (tolerancia)"
        else:
            mark, color, tip = "❌", "#d32f2f", "Restricción no cumplida"
        status = QLabel(mark)
        status.setStyleSheet(f"color: {color}; font-size: 16px;")
        status.setToolTip(tip)

        desc = QLabel(f"<b>{name}</b> — {constraint.description}")
        desc.setWordWrap(True)

        detail = QLabel(result.formatted() if result is not None else "pendiente de evaluar")
        detail.setWordWrap(True)
        if result is not None and not result.unit:
            detail.setStyleSheet("color: #b8860b;")

        edit_btn = QToolButton()
        edit_btn.setText("✎")
        edit_btn.setAutoRaise(True)
        edit_btn.setToolTip("Editar esta restricción")
        edit_btn.setStyleSheet("color: #4E597A; font-weight: bold;")
        edit_btn.clicked.connect(
            lambda _=False, c=constraint, n=name: self._edit_constraint(n, c)
        )

        del_btn = QToolButton()
        del_btn.setText("✕")
        del_btn.setAutoRaise(True)
        del_btn.setToolTip("Eliminar esta restricción")
        del_btn.setStyleSheet("color: #d32f2f; font-weight: bold;")
        del_btn.clicked.connect(lambda _=False, c=constraint: self._remove_constraint(c))

        row = QWidget()
        v = QVBoxLayout(row)
        v.setContentsMargins(4, 2, 4, 2)
        v.setSpacing(2)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        h.addWidget(status)
        h.addWidget(desc, 1)
        h.addWidget(detail)
        h.addWidget(edit_btn)
        h.addWidget(del_btn)
        v.addLayout(h)
        unc_label = self._uncertainty_widget(constraint)
        if unc_label is not None:
            unc_row = QHBoxLayout()
            unc_row.setContentsMargins(28, 0, 0, 0)
            unc_row.addWidget(unc_label, 1)
            v.addLayout(unc_row)
        return row

    def _edit_constraint(self, name, constraint):
        """Carga la restricción en los campos para editarla y la retira de la lista."""
        self._combo_structure.setCurrentText(name)
        op_index = self._combo_op.findData(constraint.op)
        if op_index >= 0:
            self._combo_op.setCurrentIndex(op_index)

        if isinstance(constraint, ip.DMaxConstraint):
            metric = "dmax"
            limit = constraint.limit_gy
        elif isinstance(constraint, ip.DMeanConstraint):
            metric = "dmean"
            limit = constraint.limit_gy
        elif isinstance(constraint, ip.DMinConstraint):
            metric = "dmin"
            limit = constraint.limit_gy
        elif isinstance(constraint, ip.VAtDoseConstraint):
            metric = "vdose"
            limit = constraint.limit_volume
            value = constraint.dose_gy
            unit = constraint.unit
        elif isinstance(constraint, ip.DAtVolumeConstraint):
            metric = "dvol"
            limit = constraint.limit_gy
            value = constraint.volume_value
            unit = constraint.unit
        else:
            return

        metric_index = self._combo_metric.findData(metric)
        if metric_index >= 0:
            self._combo_metric.setCurrentIndex(metric_index)

        self._spin_limit.setValue(limit)
        self._spin_tolerance.setValue(getattr(constraint, "tolerance", 0.0))
        if metric in ("vdose", "dvol"):
            if hasattr(self, "_spin_val"):
                self._spin_val.setValue(value)
            unit_index = self._combo_unit.findData(unit)
            if unit_index >= 0:
                self._combo_unit.setCurrentIndex(unit_index)

        self._remove_constraint(constraint)

    # ------------------------------------------------- plantillas JSON
    @staticmethod
    def _constraint_to_dict(name, constraint):
        """Serializa una restricción a un dict JSON-friendly."""
        base = {"structure": name, "op": constraint.op, "tolerance": constraint.tolerance}
        if isinstance(constraint, ip.DMaxConstraint):
            base["metric"] = "dmax"
            base["limit"] = constraint.limit_gy
        elif isinstance(constraint, ip.DMeanConstraint):
            base["metric"] = "dmean"
            base["limit"] = constraint.limit_gy
        elif isinstance(constraint, ip.DMinConstraint):
            base["metric"] = "dmin"
            base["limit"] = constraint.limit_gy
        elif isinstance(constraint, ip.VAtDoseConstraint):
            base["metric"] = "vdose"
            base["value"] = constraint.dose_gy
            base["limit"] = constraint.limit_volume
            base["unit"] = constraint.unit
        elif isinstance(constraint, ip.DAtVolumeConstraint):
            base["metric"] = "dvol"
            base["value"] = constraint.volume_value
            base["limit"] = constraint.limit_gy
            base["unit"] = constraint.unit
        return base

    @staticmethod
    def _dict_to_constraint(entry):
        """Reconstruye un DVHConstraint a partir de un dict de plantilla."""
        metric = entry.get("metric", "")
        op = entry.get("op", "max")
        tolerance = entry.get("tolerance", 0.0)
        if metric == "dmax":
            return ip.DMaxConstraint(entry["limit"], op, tolerance=tolerance)
        if metric == "dmean":
            return ip.DMeanConstraint(entry["limit"], op, tolerance=tolerance)
        if metric == "dmin":
            return ip.DMinConstraint(entry["limit"], op, tolerance=tolerance)
        if metric == "vdose":
            return ip.VAtDoseConstraint(
                entry.get("value", 0.0), entry["limit"],
                entry.get("unit", "pct"), op, tolerance=tolerance,
            )
        if metric == "dvol":
            return ip.DAtVolumeConstraint(
                entry.get("value", 0.0), entry.get("unit", "pct"),
                entry["limit"], op, tolerance=tolerance,
            )
        raise ValueError(f"Métrica desconocida en la plantilla: {metric!r}")

    def _save_constraints_template(self):
        """Exporta las restricciones actuales a un archivo JSON."""
        if not self._constraints:
            QMessageBox.warning(
                self, "Sin restricciones",
                "No hay restricciones para guardar en la plantilla."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Plantilla de Restricciones",
            "restricciones.json", "JSON (*.json)"
        )
        if not path:
            return
        data = [self._constraint_to_dict(name, c) for name, c in self._constraints]
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
            QMessageBox.information(
                self, "Plantilla guardada",
                f"Plantilla guardada correctamente:\n{path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error al guardar", str(exc))

    def _load_constraints_template(self):
        """Importa restricciones desde un JSON, reemplazando las actuales."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Cargar Plantilla de Restricciones", "",
            "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            QMessageBox.critical(self, "Error al leer plantilla", str(exc))
            return
        if not isinstance(data, list) or not data:
            QMessageBox.warning(
                self, "Plantilla vacía",
                "El archivo no contiene restricciones."
            )
            return

        # Estructuras disponibles en el paciente actual.
        patient_structures = [
            self._combo_structure.itemText(i)
            for i in range(self._combo_structure.count())
        ]
        patient_lower = {s.lower(): s for s in patient_structures}

        auto_mapped = []
        orphans = []
        for entry in data:
            tpl_name = entry.get("structure", "")
            real_name = patient_lower.get(tpl_name.lower())
            if real_name is not None:
                auto_mapped.append((real_name, entry))
            else:
                orphans.append({"template_name": tpl_name, "entry": entry})

        mapping = {o["template_name"]: None for o in orphans}

        if orphans:
            dlg = ConstraintMappingDialog(orphans, patient_structures, self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            mapping = dlg.result_mapping()

        # Reconstruir restricciones.
        self._constraints = []
        self._results = {}
        for real_name, entry in auto_mapped:
            try:
                c = self._dict_to_constraint(entry)
                self._constraints.append((real_name, c))
                self._results[id(c)] = None
            except Exception:
                pass
        for o in orphans:
            target = mapping.get(o["template_name"])
            if target is None:
                continue
            entry = o["entry"]
            try:
                c = self._dict_to_constraint(entry)
                self._constraints.append((target, c))
                self._results[id(c)] = None
            except Exception:
                pass

        self._rebuild_list()
        if self._constraints:
            self.request_evaluate.emit()
        else:
            QMessageBox.information(
                self, "Plantilla cargada",
                "No se asignó ninguna restricción."
            )


class ConstraintMappingDialog(QDialog):
    """Diálogo para reasignar estructuras huérfanas de una plantilla."""

    def __init__(self, orphans, patient_structures, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reasignar estructuras de la plantilla")
        self.setMinimumWidth(500)
        self._orphans = orphans
        self._combos = {}

        layout = QVBoxLayout(self)
        info = QLabel(
            "Algunas estructuras de la plantilla no coinciden con las del paciente.\n"
            "Selecciona a qué estructura asignar cada una, u omítelas."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem
        table = QTableWidget(len(orphans), 2)
        table.setHorizontalHeaderLabels(["Estructura de la plantilla", "Asignar a"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)

        for row_i, o in enumerate(orphans):
            name_item = QTableWidgetItem(o["template_name"])
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(row_i, 0, name_item)

            combo = QComboBox()
            combo.addItem("(Omitir)", None)
            for s in patient_structures:
                combo.addItem(s, s)
            table.setCellWidget(row_i, 1, combo)
            self._combos[o["template_name"]] = combo

        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(table)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def result_mapping(self):
        """Devuelve {template_name: patient_name_or_None}."""
        return {
            name: combo.currentData()
            for name, combo in self._combos.items()
        }


class _BioComputeWorker(QObject):
    """Ejecuta el recálculo biológico en un hilo aparte.

    Vive en un QThread persistente; `MainWindow` le encola snapshots con
    `_bio_job_requested`. Calcula la suma física y las matrices BED/EQD2,
    emitiendo progreso y resultado sin tocar la GUI.
    """

    progress = Signal(float, str)   # (fracción 0-100, etiqueta)
    finished = Signal(object)       # dict con bed_total/eqd2_total/physical_total
    error = Signal(str)

    def run_job(self, snapshot):
        try:
            result = ip.compute_biological_dose(
                snapshot["plan_groups"],
                snapshot["reference_image"],
                snapshot["masks"],
                snapshot["alpha_betas"],
                snapshot["order"],
                background_ab=snapshot["background_ab"],
                trfs_by_role=snapshot.get("trfs_by_role"),
                background_trf_by_role=snapshot.get("background_trf_by_role"),
                progress_cb=self.progress.emit,
            )
            phys_result = ip.accumulate_physical_dose(
                snapshot["plan_groups"], snapshot["reference_image"]
            )
            result["physical_total"] = phys_result["sum"]
            result["phys_by_role"] = phys_result["by_role"]
            result["auto_switch"] = bool(snapshot.get("auto_switch"))
            result["generation"] = snapshot.get("generation")
            result["parameters"] = snapshot.get("parameters")
            self.finished.emit(result)
        except Exception as exc:  # noqa: BLE001 - se notifica a la GUI
            self.error.emit(str(exc))


class _UncertaintyWorker(QObject):
    """Calcula el peor caso por error de registro en un hilo aparte."""

    progress = Signal(float, str)   # (fracción 0-100, etiqueta)
    finished = Signal(object)       # dict con "results" y datos del snapshot
    error = Signal(str)

    def run_job(self, snapshot):
        try:
            results = ip.registration_uncertainty(
                snapshot["plan_groups"],
                snapshot["reference_image"],
                snapshot["masks"],
                [(idx, c) for idx, c, _ in snapshot["constraints"]],
                mode=snapshot["mode"],
                radius_mm=snapshot["radius"],
                alpha_betas=snapshot["alpha_betas"],
                order=snapshot["order"],
                background_ab=snapshot["background_ab"],
                trfs_by_role=snapshot.get("trfs_by_role"),
                background_trf_by_role=snapshot.get("background_trf_by_role"),
                progress_cb=self.progress.emit,
            )
            self.finished.emit({
                "results": results,
                "constraints": [c for _, c, _ in snapshot["constraints"]],
                "mode": snapshot["mode"],
                "radius": snapshot["radius"],
                "generation": snapshot["generation"],
            })
        except Exception as exc:  # noqa: BLE001 - se notifica a la GUI
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    """Ventana principal de la aplicación de registro rígido de TC."""

    # Solicitud de recálculo (BED/EQD2 + suma física) desde la GUI al worker.
    _bio_job_requested = Signal(object)
    # Solicitud de cálculo de incertidumbre de registro al worker.
    _unc_job_requested = Signal(object)

    def __init__(self):
        super().__init__()
        QApplication.instance().setStyle("Fusion")
        self.setWindowTitle("Suma de dosis biológica voxelizada")
        self.resize(1400, 900)

        # ------------------------------------------------------------------
        # Estado interno (Modelo). Los volúmenes viven solo tras "Registrar".
        # ------------------------------------------------------------------
        self._prim = None            # CTVolume primario (fijo)
        self._sec = None             # CTVolume secundario (móvil, sin transformar)
        self._sec_reg = None         # secundaria remuestreada sobre la rejilla primaria
        self._sec_orig = None        # secundaria remuestreada SIN registrar (comparación)
        self._registration = None    # SpatialRegistration (matriz)
        self._previous_inputs = []   # lista de dicts {folder, series, reg_file, reg, name}
        self._prev_vols = []         # tras _register: [{"name","reg","orig","matrix"}]
        self._structures = None      # RTStructureSet del primario (o None)
        self._dose_sum = None        # DoseSum sobre la rejilla primaria (o None)
        self._dose_bed = None        # DoseArrayView BED (o None si no calculado)
        self._dose_eqd2 = None       # DoseArrayView EQD2 (o None si no calculado)
        self._dose_sum_by_role = {}  # {rol: DoseSum} de cada plan por separado
        self._dose_bed_by_role = {}  # {rol: DoseArrayView BED} por plan
        self._dose_eqd2_by_role = {}  # {rol: DoseArrayView EQD2} por plan
        self._bio_mode = "physical"  # dosis mostrada: física, BED o EQD2
        self._plan_groups = []       # dosis agrupadas por plan para BED/EQD2
        self._patient_metadata = None  # filiación del paciente (para informe PDF)
        self._bio_running = False    # recálculo en curso
        self._bio_pending = False    # hubo ediciones durante el cálculo (relanzar)
        self._bio_generation = 0     # cambia con cada carga de dosis (descarta resultados viejos)
        self._bio_parameters = None  # α/β, TRF, N y orden con los que se calculó la BED/EQD2
        self._load_warnings = []     # avisos sobre los datos cargados (tipo de dosis, paciente...)
        self._dose_records = []      # datos de cada RTDOSE sumado (para las comprobaciones)
        self._rtplan_paths = []      # RTPLAN encontrados en las carpetas
        self._struct_path = None     # RTSTRUCT cargado (o None)
        self._unc_running = False    # cálculo de incertidumbre de registro en curso
        self._unc_generation = 0     # cambia cuando las dosis/datos dejan de valer
        # Configuración de un proyecto cargado (estructuras + restricciones)
        # que se aplicará al terminar el siguiente registro correcto.
        self._pending_project_state = None
        self._bio_pending_auto_switch = True
        self._show_dose = True       # dibujar la dosis sumada (colorwash o isodosis)
        self._dose_opacity = 0.6     # opacidad del colorwash / líneas de isodosis
        self._dose_mode = "colorwash"      # 'colorwash' | 'isodose'
        self._dose_level_count = 10        # número de líneas de isodosis
        self._dose_ref_mode = "relative"   # 'relative' (%) o 'absolute' (Gy)
        self._dose_min_val = 0.0           # valor del spinbox mínimo
        self._dose_max_val = 100.0         # valor del spinbox máximo (default 100%)
        self._dvh_data = {}              # nombre estructura -> ip.StructureDVH
        self._maximized_orientation = None  # orientación maximizada (o None)
        self._wl_accum = [0.0, 0.0]      # deltas (dx, dy) pendientes de aplicar
        self._wl_timer = QTimer(self)
        self._wl_timer.setInterval(30)   # agrupa el W/L en ventanas de 30 ms
        self._wl_timer.setSingleShot(True)
        self._vmin = -1000.0
        self._vmax = 1000.0
        self._mode = ip.MODE_BLEND
        self._alpha = 0.5
        self._tile = 150
        self._dividers = {o: None for o in ip.ORIENTATIONS}
        self._checker_offset = {o: (0.0, 0.0) for o in ip.ORIENTATIONS}
        self._window_preset = "Auto (percentiles)"  # etiqueta del preset activo
        self._window_center = 0.0
        self._window_width = 0.0
        self._last_dir = DEFAULT_DIR if os.path.isdir(DEFAULT_DIR) else os.getcwd()

        self._build_ui()
        self._set_title_bar_color()

        # Hilo persistente para el recálculo de BED/EQD2 y la suma física.
        # Los trabajos se encolan con `_bio_job_requested`; el worker vive en
        # el hilo y emite `progress`/`finished`/`error` (conexiones en cola).
        self._bio_worker = _BioComputeWorker()
        self._bio_thread = QThread(self)
        self._bio_worker.moveToThread(self._bio_thread)
        self._bio_worker.progress.connect(self._on_bio_progress)
        self._bio_worker.finished.connect(self._on_bio_finished)
        self._bio_worker.error.connect(self._on_bio_error)
        self._bio_job_requested.connect(self._bio_worker.run_job)

        # Hilo para la incertidumbre de registro (peor caso por restricción).
        self._unc_worker = _UncertaintyWorker()
        self._unc_thread = QThread(self)
        self._unc_worker.moveToThread(self._unc_thread)
        self._unc_worker.progress.connect(self._constraint_panel.set_uncertainty_progress)
        self._unc_worker.finished.connect(self._on_uncertainty_finished)
        self._unc_worker.error.connect(self._on_uncertainty_error)
        self._unc_job_requested.connect(self._unc_worker.run_job)

        QApplication.instance().installEventFilter(self)

        self.statusBar().showMessage("Selecciona el CT primario, el CT secundario y el registro.")

    def _set_title_bar_color(self):
        """Tiñe la barra de título de Windows (DWM) manteniendo funciones nativas."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            DWMWA_CAPTION_COLOR = 35
            DWMWA_TEXT_COLOR = 36
            bg = ctypes.c_int(0x007A594E)   # BGR del acento #4E597A
            fg = ctypes.c_int(0x00FFFFFF)   # texto blanco
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, DWMWA_CAPTION_COLOR, ctypes.byref(bg), ctypes.sizeof(bg))
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, DWMWA_TEXT_COLOR, ctypes.byref(fg), ctypes.sizeof(fg))
        except Exception:
            pass

    # --------------------------------------------------------- construcción
    def _build_ui(self):
        controls = self._build_controls()
        views = self._build_views()
        tabs = self._build_tabs()

        # Zona derecha: visores arriba (matriz 2x2 + maximizado) y pestañas abajo,
        # separados por un divisor vertical que el usuario puede arrastrar.
        self._view_splitter = QSplitter(Qt.Orientation.Vertical)
        self._view_splitter.addWidget(views)
        self._view_splitter.addWidget(tabs)
        self._view_splitter.setStretchFactor(0, 3)
        self._view_splitter.setStretchFactor(1, 1)
        self._view_splitter.setSizes([700, 320])

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(controls)
        splitter.addWidget(self._view_splitter)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 1000])

        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self._lbl_patient_banner = QLabel(" PACIENTE: (Sin cargar)  |  NHC: ---")
        self._lbl_patient_banner.setStyleSheet(
            "background-color: #4E597A; color: white; padding: 8px; font-weight: bold; font-size: 14px;"
        )
        main_layout.addWidget(self._lbl_patient_banner)
        self._lbl_patient_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(splitter, 1)
        self.setCentralWidget(main_widget)

        self._apply_stylesheet()

    def _apply_stylesheet(self):
        """Aplica la hoja de estilos global (QSS) de la aplicación."""
        self.setStyleSheet("""
            /* Fondo general de la ventana */
            QMainWindow { background-color: #FAFAFA; }

            /* === Panel lateral izquierdo === */
            QFrame#leftPanel {
                background-color: #F0F2F6;
                border-right: 1px solid #D0D0D0;
            }
            QFrame#leftPanel QLabel {
                background-color: transparent;
            }

            /* === Botones principales (acento) === */
            QPushButton#primaryBtn {
                background-color: #4E597A;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }
            QPushButton#primaryBtn:hover { background-color: #5F6B8F; }
            QPushButton#primaryBtn:disabled {
                background-color: #D3D3D3;
                color: #888888;
            }

            /* === Botones Examinar (grises) === */
            QPushButton:not(#primaryBtn) {
                background-color: #DDE1E8;
                border: 1px solid #C4C9D4;
                border-radius: 4px;
                padding: 3px 10px;
            }
            QPushButton:not(#primaryBtn):hover { background-color: #C8CED9; }

            /* === QGroupBox === */
            QGroupBox {
                border: 1px solid #D0D0D0;
                border-radius: 4px;
                margin-top: 2ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                color: #4E597A;
                font-weight: bold;
                background-color: transparent;
            }

            /* === Sliders y barras === */
            QSlider::handle:horizontal {
                background: #4E597A;
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #D0D0D0;
                border-radius: 3px;
            }
            QProgressBar {
                border: 1px solid #D0D0D0;
                border-radius: 4px;
                text-align: center;
                background-color: #EDEFF3;
            }
            QProgressBar::chunk { background-color: #4E597A; }
        """)

    def _build_controls(self):
        """Columna izquierda: selección de datos y controles de fusión."""
        controls = QFrame()
        controls.setObjectName("leftPanel")
        controls.setMinimumWidth(300)
        layout = QVBoxLayout(controls)

        # --- Guardar / Cargar proyecto --------------------------------------
        project_row = QHBoxLayout()
        self._btn_save_project = QPushButton("Guardar Proyecto...")
        self._btn_save_project.setToolTip(
            "Guarda la selección de CTs, el estado de las estructuras, las\n"
            "restricciones y las fracciones/prescripción editadas de cada plan\n"
            "en un archivo de proyecto (.json)."
        )
        self._btn_save_project.clicked.connect(self._save_project)
        self._btn_load_project = QPushButton("Cargar Proyecto...")
        self._btn_load_project.setToolTip(
            "Restaura un proyecto guardado. Si algún archivo o serie DICOM ya no\n"
            "existe, avisa y permite revincularlo manualmente antes de registrar."
        )
        self._btn_load_project.clicked.connect(self._load_project)
        project_row.addWidget(self._btn_save_project)
        project_row.addWidget(self._btn_load_project)
        layout.addLayout(project_row)

        # --- Modo un solo CT ------------------------------------------------
        self._chk_single_ct = QCheckBox("Modo un solo CT (Planes sobre la misma imagen)")
        self._chk_single_ct.setToolTip(
            "Activa este modo cuando no hay CT secundario ni objeto de registro.\n"
            "Todas las dosis comparten el mismo Frame of Reference."
        )
        self._chk_single_ct.toggled.connect(self._on_single_ct_toggled)
        layout.addWidget(self._chk_single_ct)

        # --- CT primario ---------------------------------------------------
        self._combo_prim = QComboBox()
        self._btn_prim_folder = QPushButton("Examinar...")
        self._lbl_prim_path = QLabel("(sin seleccionar)")
        self._lbl_prim_path.setWordWrap(True)
        self._btn_prim_folder.clicked.connect(lambda: self._browse_ct_folder("prim"))
        layout.addWidget(self._group_series("CT Primario (fijo)", self._btn_prim_folder,
                                            self._lbl_prim_path, self._combo_prim))

        # --- Planes previos (reirradiaciones: lista dinámica) -----------------
        prev_box = QGroupBox("CTs previos")
        self._previous_container = QVBoxLayout(prev_box)
        self._previous_container.setContentsMargins(4, 4, 4, 4)
        self._btn_add_previous = QPushButton("+ Añadir CT Previo")
        self._btn_add_previous.clicked.connect(self._add_previous_block)
        self._previous_container.addWidget(self._btn_add_previous)
        layout.addWidget(prev_box)

        # --- Registrar -------------------------------------------------------
        self._btn_register = QPushButton("Registrar y visualizar")
        self._btn_register.setObjectName("primaryBtn")
        self._btn_register.clicked.connect(self._register)
        layout.addWidget(self._btn_register)

        # --- Modo de fusión ---------------------------------------------------
        fusion_box = QGroupBox("Fusión")
        fusion_layout = QVBoxLayout(fusion_box)

        self._combo_mode = QComboBox()
        for value, label in ip.FUSION_MODES:
            self._combo_mode.addItem(label, value)
        self._combo_mode.setCurrentIndex(self._combo_mode.findData(ip.MODE_BLEND))
        self._combo_mode.currentIndexChanged.connect(lambda _: self._on_mode_changed())

        self._combo_fusion_view = QComboBox()
        self._combo_fusion_view.setToolTip("Qué par de imágenes fusionar (Primario vs un CT previo)")
        self._combo_fusion_view.currentIndexChanged.connect(lambda _: self._refresh_all())

        self._slider_alpha = QSlider(Qt.Orientation.Horizontal)
        self._slider_alpha.setRange(0, 100)
        self._slider_alpha.setValue(50)
        self._lbl_alpha = QLabel("Alpha: 0.50")
        self._slider_alpha.valueChanged.connect(lambda _: self._on_alpha_changed())

        self._slider_tile = QSlider(Qt.Orientation.Horizontal)
        self._slider_tile.setRange(100, 200)
        self._slider_tile.setSingleStep(2)
        self._slider_tile.setValue(150)
        self._lbl_tile = QLabel("Tamaño tablero: 150 px")
        self._slider_tile.valueChanged.connect(lambda _: self._on_tile_changed())

        fusion_layout.addWidget(QLabel("Vista de fusión:"))
        fusion_layout.addWidget(self._combo_fusion_view)
        fusion_layout.addWidget(QLabel("Modo:"))
        fusion_layout.addWidget(self._combo_mode)
        fusion_layout.addWidget(self._lbl_alpha)
        fusion_layout.addWidget(self._slider_alpha)
        fusion_layout.addWidget(self._lbl_tile)
        fusion_layout.addWidget(self._slider_tile)
        layout.addWidget(fusion_box)

        # --- Ventana (HU) -----------------------------------------------------
        window_box = QGroupBox("Ventana (HU)")
        window_layout = QVBoxLayout(window_box)

        preset_row = QHBoxLayout()
        self._combo_window = QComboBox()
        for label, _ in ip.WINDOW_PRESETS:
            self._combo_window.addItem(label)
        self._combo_window.addItem("Personalizada")
        self._combo_window.currentIndexChanged.connect(lambda _: self._on_window_preset_changed())
        self._btn_auto_window = QPushButton("Auto")
        self._btn_auto_window.clicked.connect(self._auto_window)
        preset_row.addWidget(self._combo_window, 1)
        preset_row.addWidget(self._btn_auto_window)

        center_row = QHBoxLayout()
        center_row.addWidget(QLabel("Centro:"))
        self._spin_center = QDoubleSpinBox()
        self._spin_center.setRange(-2000.0, 3000.0)
        self._spin_center.setDecimals(0)
        self._spin_center.setSingleStep(10)
        self._spin_center.valueChanged.connect(lambda _: self._on_window_center_changed())
        center_row.addWidget(self._spin_center, 1)
        width_row = QHBoxLayout()
        width_row.addWidget(QLabel("Ancho:"))
        self._spin_width = QDoubleSpinBox()
        self._spin_width.setRange(1.0, 8000.0)
        self._spin_width.setDecimals(0)
        self._spin_width.setSingleStep(10)
        self._spin_width.valueChanged.connect(lambda _: self._on_window_width_changed())
        width_row.addWidget(self._spin_width, 1)

        window_layout.addLayout(preset_row)
        window_layout.addLayout(center_row)
        window_layout.addLayout(width_row)
        layout.addWidget(window_box)

        # --- Dosis biológica -------------------------------------------------
        bio_box = QGroupBox("Dosis Biológica")
        bio_layout = QVBoxLayout(bio_box)
        self._radio_physical = QRadioButton("Dosis Física (Gy)")
        self._radio_physical.setChecked(True)
        self._radio_bed = QRadioButton("Dosis BED (Gy)")
        self._radio_bed.setEnabled(False)
        self._radio_bed.setToolTip(
            "Calcula primero la dosis biológica. BED = D·(1 + D/(N·α/β))"
        )
        self._radio_eqd2 = QRadioButton("Dosis EQD2 (Gy)")
        self._radio_eqd2.setEnabled(False)
        self._radio_eqd2.setToolTip(
            "Calcula primero la dosis biológica. EQD2 = BED/(1 + 2/α/β)"
        )
        self._dose_bio_group = QButtonGroup(self)
        self._dose_bio_group.addButton(self._radio_physical)
        self._dose_bio_group.addButton(self._radio_bed)
        self._dose_bio_group.addButton(self._radio_eqd2)
        self._dose_bio_group.buttonClicked.connect(self._on_bio_mode_selected)
        bio_layout.addWidget(self._radio_physical)
        bio_layout.addWidget(self._radio_bed)
        bio_layout.addWidget(self._radio_eqd2)

        self._btn_bio_compute = QPushButton("Calcular Dosis Biológica")
        self._btn_bio_compute.setObjectName("primaryBtn")
        self._btn_bio_compute.setToolTip(
            "Acumula BED/EQD2 a nivel de vóxel usando la α/β de cada estructura"
        )
        self._btn_bio_compute.clicked.connect(self._start_bio_compute)
        bio_layout.addWidget(self._btn_bio_compute)

        self._progress_bio = QProgressBar()
        self._progress_bio.setVisible(False)
        bio_layout.addWidget(self._progress_bio)
        self._lbl_bio_status = QLabel("Modo: Dosis Física (Gy)")
        self._lbl_bio_status.setWordWrap(True)
        bio_layout.addWidget(self._lbl_bio_status)

        self._chk_dose_probe = QCheckBox(
            "Puntero inspector de dosis (D, BED, EQD2)"
        )
        self._chk_dose_probe.setToolTip(
            "Muestra un cartel flotante con dosis física, BED y EQD2 "
            "del vóxel situado bajo el cursor."
        )
        bio_layout.addWidget(self._chk_dose_probe)
        layout.addWidget(bio_box)

        layout.addWidget(self._make_separator())

        self._btn_export_pdf = QPushButton("Exportar Informe PDF")
        self._btn_export_pdf.setObjectName("primaryBtn")
        self._btn_export_pdf.setToolTip(
            "Genera un informe clínico en PDF con filiación del paciente, "
            "vistas MPR con dosis, DVH y restricciones evaluadas."
        )
        self._btn_export_pdf.setEnabled(False)
        self._btn_export_pdf.clicked.connect(self._export_pdf)
        layout.addWidget(self._btn_export_pdf)

        self._btn_export_dvh = QPushButton("Exportar DVH (TXT)")
        self._btn_export_dvh.setToolTip(
            "Exporta las curvas DVH de todas las estructuras a un archivo "
            "de texto plano (.txt) en formato cGy, compatible con TPS."
        )
        self._btn_export_dvh.setEnabled(False)
        self._btn_export_dvh.clicked.connect(self._export_dvh_txt)
        layout.addWidget(self._btn_export_dvh)

        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(320)
        return scroll

    def _build_tabs(self):
        """Bloque inferior: pestañas a todo el ancho de la ventana.

        Estructuras, Isodosis / Colorwash, Matriz y Restricciones. Vive bajo
        las vistas, separado por el divisor vertical (`_view_splitter`).
        """
        self._tabs = QTabWidget()
        self._tabs.setObjectName("mainTabs")
        self._tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #D0D0D0;
                border-top: 2px solid #4E597A;
                background: #FFFFFF;
            }
            QTabBar::tab {
                background: #9AA4B8;
                color: white;
                padding: 6px 16px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                border: 1px solid #9AA4B8;
                border-bottom: none;
            }
            QTabBar::tab:selected {
                background: #4E597A;
                border: 1px solid #4E597A;
                border-bottom: none;
                font-weight: bold;
            }
            QTabBar::tab:hover:!selected {
                background: #7A86A1;
                border: 1px solid #7A86A1;
                border-bottom: none;
            }
        """)

        # Pestaña 1: Estructuras (selección, visibilidad, color y opacidad).
        self._structure_panel = StructurePanel()
        self._structure_panel.structures_changed.connect(self._on_structures_changed)
        self._structure_panel.bio_params_changed.connect(self._update_dose_labels)
        self._tabs.addTab(self._structure_panel, "Estructuras")

        # Pestaña 2: Plan / Fraccionamiento (N y prescripción editables).
        self._tabs.addTab(self._build_plan_tab(), "Plan / Fraccionamiento")

        # Pestaña 2: Isodosis / Colorwash (incluye visibilidad y opacidad).
        iso_box = QGroupBox("Modo de dosis")
        iso_layout = QVBoxLayout(iso_box)

        vis_group = QGroupBox("Visibilidad de dosis")
        vis_layout = QVBoxLayout(vis_group)
        self._chk_show_dose = QCheckBox("Mostrar dosis")
        self._chk_show_dose.setChecked(True)
        self._chk_show_dose.toggled.connect(lambda _: self._on_dose_toggled())
        self._combo_dose_view = QComboBox()
        self._combo_dose_view.currentIndexChanged.connect(
            lambda _: (self._refresh_all(), self._update_dvh())
        )
        self._lbl_dose_opacity = QLabel("Opacidad: 0.60")
        self._slider_dose = QSlider(Qt.Orientation.Horizontal)
        self._slider_dose.setRange(0, 100)
        self._slider_dose.setValue(60)
        self._slider_dose.valueChanged.connect(lambda _: self._on_dose_opacity_changed())
        vis_layout.addWidget(self._chk_show_dose)
        vis_layout.addWidget(QLabel("Visualizar:"))
        vis_layout.addWidget(self._combo_dose_view)
        vis_layout.addWidget(self._lbl_dose_opacity)
        vis_layout.addWidget(self._slider_dose)
        iso_layout.addWidget(vis_group)

        self._radio_colorwash = QRadioButton("Colorwash (relleno)")
        self._radio_colorwash.setChecked(True)
        self._radio_isodose = QRadioButton("Isodosis (líneas)")
        self._dose_mode_group = QButtonGroup(self)
        self._dose_mode_group.addButton(self._radio_colorwash)
        self._dose_mode_group.addButton(self._radio_isodose)
        self._radio_colorwash.toggled.connect(lambda _: self._on_dose_mode_changed())

        level_row = QHBoxLayout()
        level_row.addWidget(QLabel("Nº de líneas:"))
        self._spin_dose_levels = QDoubleSpinBox()
        self._spin_dose_levels.setRange(2, 25)
        self._spin_dose_levels.setDecimals(0)
        self._spin_dose_levels.setValue(self._dose_level_count)
        self._spin_dose_levels.valueChanged.connect(lambda _: self._on_dose_levels_changed())
        level_row.addWidget(self._spin_dose_levels, 1)

        ref_row = QHBoxLayout()
        ref_row.addWidget(QLabel("Referencia:"))
        self._combo_dose_ref = QComboBox()
        self._combo_dose_ref.addItems(["Relativo al máximo (%)", "Absoluto (Gy)"])
        self._combo_dose_ref.currentIndexChanged.connect(lambda _: self._on_dose_ref_changed())
        ref_row.addWidget(self._combo_dose_ref, 1)

        range_min_row = QHBoxLayout()
        range_min_row.addWidget(QLabel("Mínimo:"))
        self._spin_dose_min = QDoubleSpinBox()
        self._spin_dose_min.setRange(0.0, 500.0)
        self._spin_dose_min.setDecimals(1)
        self._spin_dose_min.setSuffix(" %")
        self._spin_dose_min.setValue(self._dose_min_val)
        self._spin_dose_min.valueChanged.connect(lambda _: self._on_dose_range_changed())
        range_min_row.addWidget(self._spin_dose_min, 1)

        range_max_row = QHBoxLayout()
        range_max_row.addWidget(QLabel("Máximo:"))
        self._spin_dose_max = QDoubleSpinBox()
        self._spin_dose_max.setRange(0.0, 500.0)
        self._spin_dose_max.setDecimals(1)
        self._spin_dose_max.setSuffix(" %")
        self._spin_dose_max.setValue(self._dose_max_val)
        self._spin_dose_max.valueChanged.connect(lambda _: self._on_dose_range_changed())
        range_max_row.addWidget(self._spin_dose_max, 1)

        iso_layout.addWidget(self._radio_colorwash)
        iso_layout.addWidget(self._radio_isodose)
        iso_layout.addLayout(level_row)
        iso_layout.addLayout(ref_row)
        iso_layout.addLayout(range_min_row)
        iso_layout.addLayout(range_max_row)
        hint = QLabel("Define el rango de la paleta. Los valores fuera del rango son transparentes.")
        hint.setWordWrap(True)
        iso_layout.addWidget(hint)

        self._tabs.addTab(iso_box, "Isodosis / Colorwash")

        # Pestaña 3: Restricciones del DVH.
        self._constraint_panel = ConstraintPanel()
        self._constraint_panel.request_evaluate.connect(self._evaluate_constraints)
        self._constraint_panel.request_uncertainty.connect(self._start_uncertainty)
        self._tabs.addTab(self._constraint_panel, "Restricciones")

        return self._tabs

    def _build_plan_tab(self):
        """Pestaña con los parámetros editables de cada plan (N y prescripción).

        Base en un QScrollArea cuyo contenido se construye dinámicamente en
        ``_populate_plan_tab`` según los roles presentes (primaria, Previo 1,
        Previo 2, ...). N entra en el cálculo de BED/EQD2; la prescripción es
        informativa y solo se usa en el informe.
        """
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._plan_tab = scroll
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self._plan_tab_layout = layout
        scroll.setWidget(container)
        self._populate_plan_tab()
        return scroll

    def _group_for_role(self, role):
        """Primer grupo de dosis asociado al rol ('primaria'|'Previo N')."""
        for group in self._plan_groups:
            if group.get("role") == role:
                return group
        return None

    def _populate_plan_tab(self):
        """Reconstruye la pestaña 'Plan / Fraccionamiento' con los roles actuales."""
        layout = self._plan_tab_layout
        # Limpiar todos los widgets previos (cajas y hint) para no duplicar.
        while layout.count() > 0:
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        hint = QLabel(
            "<b>Fracciones (N):</b> cambia la dosis por fracción de cada vóxel "
            "(d = D/N) y, con ella, la BED y la EQD2. La dosis física no se "
            "modifica.<br>"
            "<b>Dosis de prescripción:</b> dato informativo. Se recoge en el "
            "informe, pero no interviene en ningún cálculo ni altera el mapa de "
            "dosis.<br>"
            "Tras editar, pulsa <b>Calcular dosis biológica</b> para aplicar los "
            "cambios."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # Avisos de la carga (tipo de dosis, unidades, paciente, ignorados).
        # Los de "sin fracciones" van en la caja de cada plan, porque cambian
        # al editar N.
        load_warnings = list(getattr(self, "_load_warnings", []) or [])
        if load_warnings:
            warn_box = QGroupBox("⚠️ Avisos sobre los datos cargados")
            warn_box.setStyleSheet(
                "QGroupBox { border: 2px solid #f57c00; border-radius: 4px; "
                "margin-top: 8px; } QGroupBox::title { color: #e65100; }"
            )
            warn_layout = QVBoxLayout(warn_box)
            for text in load_warnings:
                lbl = QLabel("• " + text)
                lbl.setWordWrap(True)
                lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                lbl.setStyleSheet("color: #e65100;")
                warn_layout.addWidget(lbl)
            layout.addWidget(warn_box)

        roles = ["primaria"]
        if self._chk_single_ct.isChecked():
            for group in self._plan_groups:
                r = group.get("role", "primaria")
                if r not in roles:
                    roles.append(r)
        else:
            for entry in self._previous_inputs:
                roles.append(entry.get("name"))

        for role in roles:
            box = QGroupBox("Plan " + ip.role_label(role).capitalize())
            form = QGridLayout(box)
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(6)

            uid_label = QLabel("—")
            uid_label.setWordWrap(True)
            uid_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addWidget(QLabel("Plan (UID):"), 0, 0)
            form.addWidget(uid_label, 0, 1)

            rx_spin = QDoubleSpinBox()
            rx_spin.setRange(0.0, 500.0)
            rx_spin.setDecimals(2)
            rx_spin.setSuffix(" Gy")
            rx_spin.setToolTip(
                "Dosis total de prescripción leída del RTPLAN.\n"
                "Valor informativo: aparece en el informe pero no entra en el "
                "cálculo.\n"
                "Edítalo solo para corregir un dato mal leído del DICOM."
            )
            form.addWidget(QLabel("Dosis de prescripción (Gy):"), 1, 0)
            form.addWidget(rx_spin, 1, 1)

            n_spin = QSpinBox()
            n_spin.setRange(0, 200)
            n_spin.setToolTip(
                "Número de fracciones del plan.\n"
                "Cambia la dosis por fracción (d = D/N) y con ella la BED y la "
                "EQD2.\n"
                "No altera la dosis física.\n"
                "Con N = 0 el plan queda excluido del cálculo biológico."
            )
            form.addWidget(QLabel("Fracciones (N):"), 2, 0)
            form.addWidget(n_spin, 2, 1)

            layout.addWidget(box)

            group = self._group_for_role(role)
            warning_lbl = QLabel("⚠️ Modificado manualmente")
            warning_lbl.setStyleSheet("color: #d32f2f;")
            warning_lbl.hide()
            form.addWidget(warning_lbl, 3, 0, 1, 2)
            no_n_lbl = QLabel(
                "⚠️ Sin número de fracciones (N = 0): este plan no entra en la "
                "BED/EQD2 (sí en la dosis física)."
            )
            no_n_lbl.setWordWrap(True)
            no_n_lbl.setStyleSheet("color: #e65100; font-weight: bold;")
            no_n_lbl.hide()
            form.addWidget(no_n_lbl, 4, 0, 1, 2)

            if group is None:
                uid_label.setText("—")
                rx_spin.setValue(0.0)
                n_spin.setValue(0)
                rx_spin.setEnabled(False)
                n_spin.setEnabled(False)
                continue
            uid_label.setText(str(group.get("uid", "—")))
            # Referencia para marcar "modificado": los valores leídos del
            # RTPLAN (no los actuales, que pueden venir de un proyecto guardado).
            orig_n = int(group.get("dicom_n", group.get("n")) or 0)
            orig_rx = round(float(group.get("dicom_prescription", group.get("prescription")) or 0.0), 2)
            n_spin.setValue(int(group.get("n") or 0))
            rx_spin.setValue(float(group.get("prescription") or 0.0))

            def update_marks(n_spin=n_spin, rx_spin=rx_spin, warning_lbl=warning_lbl,
                             orig_n=orig_n, orig_rx=orig_rx, no_n_lbl=no_n_lbl,
                             has_dose=bool(group.get("images"))):
                no_n_lbl.setVisible(has_dose and n_spin.value() <= 0)
                n_mod = n_spin.value() != orig_n
                rx_mod = abs(rx_spin.value() - orig_rx) > 0.005
                n_spin.setStyleSheet(
                    "QSpinBox { background-color: #ffe082; border: 2px solid #f57c00; }"
                    if n_mod else ""
                )
                rx_spin.setStyleSheet(
                    "QDoubleSpinBox { background-color: #ffe082; border: 2px solid #f57c00; }"
                    if rx_mod else ""
                )
                warning_lbl.setText(
                    "⚠️ Modificado manualmente "
                    f"(RTPLAN: N = {orig_n}, prescripción = {orig_rx:.2f} Gy)"
                )
                warning_lbl.setVisible(n_mod or rx_mod)

            def on_n_changed(value, group=group, update_marks=update_marks):
                group["n"] = int(value)
                update_marks()
                self._update_dose_labels()

            def on_rx_changed(value, group=group, update_marks=update_marks):
                group["prescription"] = float(value)
                update_marks()

            n_spin.valueChanged.connect(on_n_changed)
            rx_spin.valueChanged.connect(on_rx_changed)
            # Marcar desde el principio los valores restaurados de un proyecto.
            update_marks()

        layout.addStretch(1)

    def _group_series(self, title, button, path_label, combo):
        """Grupo reutilizable para seleccionar carpeta y serie de un CT."""
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        btn_row = QHBoxLayout()
        btn_row.addWidget(button)
        btn_row.addWidget(path_label, 1)
        layout.addLayout(btn_row)
        layout.addWidget(combo)
        return box

    def _build_views(self):
        """Zona derecha: paneles axial, coronal y sagital + DVH en matriz 2x2.

        Las vistas ocupan tres celdas (arriba-izquierda, arriba-derecha y
        abajo-izquierda); la celda abajo-derecha aloja el histograma dosis-
        volumen (DVH). La matriz vive en una página de un QStackedWidget; la
        segunda página muestra una única vista maximizada. Encima de las dos va
        el aviso de dosis sin actualizar.
        """
        self._panels = {o: OrientationPanel(o.capitalize()) for o in ip.ORIENTATIONS}
        for orientation, panel in self._panels.items():
            # Sincronización bidireccional rueda <-> slider.
            panel.canvas.sliceScrolled.connect(
                lambda delta, o=orientation: self._on_canvas_scrolled(o, delta)
            )
            panel.slider.valueChanged.connect(
                lambda value, o=orientation: self._on_slice_changed(o, value)
            )
            panel.canvas.dividerMoved.connect(
                lambda mm, o=orientation: self._on_divider_moved(o, mm)
            )
            panel.canvas.checkerShifted.connect(
                lambda dx, dy, o=orientation: self._on_checker_shifted(o, dx, dy)
            )
            panel.canvas.windowLevelChanged.connect(self._on_window_level_drag)
            panel.canvas.mouseHovered.connect(
                lambda wx, wy, o=orientation: self._on_canvas_hovered(o, wx, wy)
            )
            panel.maximizeRequested.connect(
                lambda o=orientation: self._on_maximize_clicked(o)
            )

        grid_container = QWidget()
        grid = QGridLayout(grid_container)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setSpacing(4)
        grid.addWidget(self._panels["axial"], 0, 0)
        grid.addWidget(self._panels["coronal"], 0, 1)
        grid.addWidget(self._panels["sagittal"], 1, 0)
        # La celda (1,1) aloja el DVH.
        self._dvh_panel = DVHWidget()
        self._dvh_panel.maximizeRequested.connect(
            lambda: self._on_maximize_clicked("dvh")
        )
        grid.addWidget(self._dvh_panel, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        self._grid = grid
        self._maximized_container = QWidget()
        self._maximized_layout = QVBoxLayout(self._maximized_container)
        self._maximized_layout.setContentsMargins(4, 4, 4, 4)
        self._maximized_layout.setSpacing(4)

        stack = QStackedWidget()
        stack.addWidget(grid_container)
        stack.addWidget(self._maximized_container)
        self._view_stack = stack

        self._stale_banner = QFrame()
        self._stale_banner.setObjectName("staleBanner")
        self._stale_banner.setStyleSheet(
            f"QFrame#staleBanner {{ {_ALERT_STYLE} }}"
            " QFrame#staleBanner QLabel { color: #5D3A00; }"
        )
        banner_layout = QHBoxLayout(self._stale_banner)
        banner_layout.setContentsMargins(8, 4, 8, 4)
        self._lbl_stale = QLabel()
        self._lbl_stale.setWordWrap(True)
        banner_layout.addWidget(self._lbl_stale, 1)
        self._btn_stale = QPushButton("Recalcular")
        self._btn_stale.setObjectName("primaryBtn")
        self._btn_stale.setMinimumWidth(120)
        self._btn_stale.clicked.connect(self._start_bio_compute)
        banner_layout.addWidget(self._btn_stale)
        self._stale_banner.hide()

        views = QWidget()
        views_layout = QVBoxLayout(views)
        views_layout.setContentsMargins(0, 0, 0, 0)
        views_layout.setSpacing(0)
        views_layout.addWidget(self._stale_banner)
        views_layout.addWidget(stack, 1)
        return views

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.MouseButtonPress:
            if hasattr(self, "_dvh_panel"):
                pos = event.globalPosition().toPoint()
                widget_under = QApplication.widgetAt(pos)
                current = widget_under
                is_inside_dvh = False
                while current is not None:
                    if current is self._dvh_panel:
                        is_inside_dvh = True
                        break
                    current = current.parentWidget()
                if not is_inside_dvh:
                    self._dvh_panel._hide_crosshair()
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------- maximizar
    def _on_maximize_clicked(self, orientation):
        """Alterna entre maximizar la vista indicada y restaurar la matriz."""
        if self._maximized_orientation == orientation:
            self._restore_panels()
            return
        if self._maximized_orientation is not None:
            self._restore_panels()
        self._maximize_panel(orientation)

    def _maximize_panel(self, orientation):
        """Mueve el panel indicado a la página de vista única."""
        panel = self._panel_by_key(orientation)
        if panel is None:
            return
        self._grid.removeWidget(panel)
        panel.setParent(self._maximized_container)
        self._maximized_layout.addWidget(panel)
        self._maximized_orientation = orientation
        if hasattr(panel, "set_maximized"):
            panel.set_maximized(True)
        self._view_stack.setCurrentWidget(self._maximized_container)

    def _restore_panels(self):
        """Devuelve el panel maximizado a su celda original de la matriz."""
        if self._maximized_orientation is None:
            return
        orientation = self._maximized_orientation
        panel = self._panel_by_key(orientation)
        if panel is None:
            self._maximized_orientation = None
            return
        self._maximized_layout.removeWidget(panel)
        panel.setParent(self._grid.parentWidget())
        row, col = _PANEL_POSITIONS[orientation]
        self._grid.addWidget(panel, row, col)
        self._maximized_orientation = None
        if hasattr(panel, "set_maximized"):
            panel.set_maximized(False)
        self._view_stack.setCurrentIndex(0)

    def _panel_by_key(self, orientation):
        """Devuelve el widget asociado a una clave de `_PANEL_POSITIONS`."""
        if orientation == "dvh":
            return self._dvh_panel
        return self._panels.get(orientation)

    # ------------------------------------------------------- selección datos
    def _browse_ct_folder(self, role, index=None):
        """Diálogo de carpeta para un CT y relleno del desplegable de series.

        ``role`` puede ser "prim" (CT primario) o el índice de un plan previo.
        """
        folder = QFileDialog.getExistingDirectory(
            self, "Carpeta del CT", self._last_dir
        )
        if not folder:
            return
        self._last_dir = os.path.dirname(folder)
        self._fill_series_combo(role, folder, index=index)

    def _fill_series_combo(self, role, folder, index=None):
        """Llena el desplegable de series de una entrada (primaria o previa)."""
        if role == "prim":
            combo = self._combo_prim
            label = self._lbl_prim_path
        else:
            entry = self._previous_inputs[index]
            combo = entry["combo_series"]
            label = entry["ct_path"]
        try:
            infos = ip.list_series(folder)
        except Exception as exc:  # noqa: BLE001 - aviso al usuario
            QMessageBox.warning(self, "Error", f"No se pudo leer la carpeta:\n{exc}")
            return
        if not infos:
            QMessageBox.warning(self, "Aviso", "No se encontraron series CT en la carpeta.")
            return

        self._populate_combo(combo, infos)
        label.setText(folder)
        if role == "prim":
            self._prim_folder = folder
        else:
            self._previous_inputs[index]["folder"] = folder

    @staticmethod
    def _populate_combo(combo, infos):
        combo.blockSignals(True)
        combo.clear()
        for info in infos:
            combo.addItem(info.label(), info)
        # Preseleccionar la serie con más cortes (suele ser la principal).
        best = max(range(combo.count()), key=lambda i: combo.itemData(i).num_slices)
        combo.setCurrentIndex(best)
        combo.blockSignals(False)

    def _browse_registration(self, index):
        """Diálogo de archivo para el objeto de registro de un plan previo."""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Objeto de registro espacial", self._last_dir, "DICOM (*.dcm *.DCM);;Todos (*)"
        )
        if not file_name:
            return
        self._last_dir = os.path.dirname(file_name)
        entry = self._previous_inputs[index]
        try:
            entry["reg"] = ip.SpatialRegistration(file_name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Error", f"No se pudo leer el registro:\n{exc}")
            return
        entry["reg_file"] = file_name
        entry["reg_path"].setText(os.path.basename(file_name))

    def _add_previous_block(self):
        """Añade una entrada dinámica de "CT Previo" al panel izquierdo."""
        n = len(self._previous_inputs)
        name = f"Previo {n + 1}"
        box = QGroupBox(name)
        box_layout = QVBoxLayout(box)

        combo_series = QComboBox()
        combo_series.setToolTip("Serie del CT previo")

        ct_btn = QPushButton("Examinar CT...")
        ct_path = QLabel("(sin seleccionar)")
        ct_path.setWordWrap(True)

        reg_btn = QPushButton("Examinar Matriz...")
        reg_path = QLabel("(sin registro)")
        reg_path.setWordWrap(True)

        del_btn = QPushButton("Eliminar Previo")

        ct_row = QHBoxLayout()
        ct_row.addWidget(ct_btn)
        ct_row.addWidget(ct_path, 1)
        reg_row = QHBoxLayout()
        reg_row.addWidget(reg_btn)
        reg_row.addWidget(reg_path, 1)
        box_layout.addLayout(ct_row)
        box_layout.addWidget(combo_series)
        box_layout.addLayout(reg_row)
        box_layout.addWidget(del_btn)

        entry = {
            "name": name,
            "folder": None,
            "reg_file": None,
            "reg": None,
            "combo_series": combo_series,
            "ct_path": ct_path,
            "reg_path": reg_path,
            "box": box,
        }
        # El índice se resuelve al hacer clic (no al crear el bloque): si se
        # elimina un previo anterior, los botones de los demás siguen apuntando
        # a su propia entrada.
        ct_btn.clicked.connect(
            lambda _=False, e=entry: self._browse_ct_folder("prev", index=self._entry_index(e)))
        reg_btn.clicked.connect(
            lambda _=False, e=entry: self._browse_registration(self._entry_index(e)))
        del_btn.clicked.connect(
            lambda _=False, e=entry: self._remove_previous_block(self._entry_index(e)))
        self._previous_inputs.append(entry)
        # El botón "+" queda después de los bloques existentes.
        self._previous_container.insertWidget(self._previous_container.count() - 1, box)
        self._renumber_previous_blocks()

    def _entry_index(self, entry):
        """Posición actual de un bloque de CT previo (-1 si ya no existe)."""
        for i, e in enumerate(self._previous_inputs):
            if e is entry:
                return i
        return -1

    def _remove_previous_block(self, index):
        """Elimina una entrada de CT previo y renumeriza."""
        if not (0 <= index < len(self._previous_inputs)):
            return
        entry = self._previous_inputs.pop(index)
        entry["box"].setParent(None)
        entry["box"].deleteLater()
        self._renumber_previous_blocks()

    def _renumber_previous_blocks(self):
        """Mantiene los nombres correlativos de los CTs previos."""
        for i, entry in enumerate(self._previous_inputs):
            entry["name"] = f"Previo {i + 1}"
            entry["box"].setTitle(f"Previo {i + 1}")

    # --------------------------------------------------- proyecto (JSON)
    def _save_project(self):
        """Serializa el proyecto completo (entradas + estado clínico) a JSON."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Proyecto", self._last_dir,
            "Proyecto (*.json);;JSON (*.json)"
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        self._last_dir = os.path.dirname(path)

        prim_info = self._combo_prim.currentData()
        previous = []
        for entry in self._previous_inputs:
            combo = entry.get("combo_series")
            info = combo.currentData() if combo is not None else None
            previous.append({
                "folder": entry.get("folder"),
                "reg_file": entry.get("reg_file"),
                "series_uid": getattr(info, "series_uid", None)
                if info is not None else None,
            })

        project_data = {
            "single_ct": self._chk_single_ct.isChecked(),
            "primary": {
                "folder": getattr(self, "_prim_folder", None),
                "series_uid": getattr(prim_info, "series_uid", None)
                if prim_info is not None else None,
            },
            "previous": previous,
            "structures": self._structure_panel.get_state(),
            "constraints": [
                self._constraint_panel._constraint_to_dict(name, c)
                for name, c in self._constraint_panel._constraints
            ],
            "plans": self._plans_state(),
            "uncertainty_radius_mm": self._constraint_panel.uncertainty_radius(),
        }
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(project_data, fh, indent=2, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error al guardar", str(exc))
            return
        QMessageBox.information(
            self, "Proyecto guardado",
            f"Proyecto guardado correctamente:\n{path}"
        )

    @staticmethod
    def _safe_list_series(folder):
        """``ip.list_series`` tolerante a errores (devuelve [] si no se puede leer)."""
        try:
            return ip.list_series(folder)
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _find_series(infos, series_uid):
        """Busca en ``infos`` la serie con ese UID (o None)."""
        if not series_uid:
            return None
        for info in infos or []:
            if getattr(info, "series_uid", None) == series_uid:
                return info
        return None

    @staticmethod
    def _select_series(combo, series_uid):
        """Selecciona en el combo la serie con ese UID, si está presente."""
        if not series_uid:
            return
        combo.blockSignals(True)
        for i in range(combo.count()):
            info = combo.itemData(i)
            if getattr(info, "series_uid", None) == series_uid:
                combo.setCurrentIndex(i)
                break
        combo.blockSignals(False)

    def _plans_state(self):
        """Fracciones y prescripción de cada plan, en formato proyecto.

        Se guardan el valor en uso y el leído del RTPLAN (``dicom_*``): al
        cargar solo se reaplican los que el usuario modificó a mano.
        """
        def opt_float(v):
            return None if v is None else float(v)

        return [
            {
                "uid": str(g.get("uid", "")),
                "role": str(g.get("role", "primaria")),
                "n": int(g.get("n") or 0),
                "prescription": opt_float(g.get("prescription")),
                "dicom_n": int(g.get("dicom_n") or 0),
                "dicom_prescription": opt_float(g.get("dicom_prescription")),
            }
            for g in self._plan_groups
        ]

    @staticmethod
    def _plan_value_edited(entry, key, dicom_key):
        """True si en ``entry`` el valor ``key`` se modificó respecto al RTPLAN."""
        if key not in entry:
            return False
        if dicom_key not in entry:
            return True
        return abs(float(entry.get(key) or 0.0) - float(entry.get(dicom_key) or 0.0)) > 0.005

    def _restore_plans(self, saved_plans):
        """Reaplica las fracciones/prescripciones editadas a mano de un proyecto.

        Cada entrada se asocia a su plan por el UID del RTPLAN (y, si el mismo
        UID aparece en varios grupos, por el rol). Los valores que coincidían
        con el RTPLAN no se tocan: se usan los del RTPLAN actual.

        Devuelve una lista legible de los planes editados que ya no existen.
        """
        not_found = []
        for entry in saved_plans or []:
            if not isinstance(entry, dict):
                continue
            n_edited = self._plan_value_edited(entry, "n", "dicom_n")
            rx_edited = self._plan_value_edited(entry, "prescription", "dicom_prescription")
            if not (n_edited or rx_edited):
                continue
            uid = str(entry.get("uid", ""))
            targets = [g for g in self._plan_groups if str(g.get("uid", "")) == uid]
            if len(targets) > 1:
                targets = [g for g in targets if g.get("role") == entry.get("role")] or targets
            if not targets:
                not_found.append(f"{entry.get('role', '?')} (UID {uid})")
                continue
            for g in targets:
                if n_edited:
                    g["n"] = int(entry.get("n") or 0)
                if rx_edited:
                    rx = entry.get("prescription")
                    g["prescription"] = None if rx is None else float(rx)
        return not_found

    def _current_user_state(self):
        """Configuración actual (estructuras, restricciones y planes) en formato proyecto.

        Se usa para conservarla al volver a registrar. Devuelve None si aún no
        hay nada cargado.
        """
        if self._structures is None and not self._plan_groups:
            return None
        return {
            "structures": self._structure_panel.get_state(),
            "constraints": [
                self._constraint_panel._constraint_to_dict(name, c)
                for name, c in self._constraint_panel._constraints
            ],
            "plans": self._plans_state(),
            "uncertainty_radius_mm": self._constraint_panel.uncertainty_radius(),
        }

    def _apply_loaded_state(self, data):
        """Restaura el estado de estructuras y restricciones del proyecto.

        Debe llamarse DESPUÉS de registrar: necesita las filas del panel de
        estructuras ya creadas y los roles TRF del registro actual.

        ``set_state`` emite ``structures_changed``, lo que dispara el recálculo
        del DVH *antes* de que las restricciones estén cargadas (la evaluación
        correría contra una lista vacía). Al final se emite
        ``request_evaluate`` para que el panel evalúe las restricciones ya
        cargadas contra los DVH recién calculados.

        Las fracciones y prescripciones editadas a mano (``plans``) se
        reaplican a sus planes y se repuebla la pestaña "Plan / Fraccionamiento".

        Devuelve ``{"structures": [...], "plans": [...], "overridden": [...]}``:
        lo guardado que no existe en los datos actuales y las estructuras cuyos
        parámetros anulaba el contorno externo.
        """
        missing = []
        overridden = []
        structures = data.get("structures")
        if isinstance(structures, dict):
            missing = self._structure_panel.set_state(structures) or []
            overridden = self._structure_panel.overridden_by_external(structures)
        missing_plans = []
        if data.get("plans"):
            missing_plans = self._restore_plans(data.get("plans"))
            self._populate_plan_tab()
        panel = self._constraint_panel
        if data.get("uncertainty_radius_mm") is not None:
            panel.set_uncertainty_radius(data.get("uncertainty_radius_mm"))
        panel._constraints = []
        panel._results = {}
        for entry in (data.get("constraints") or []):
            try:
                c = panel._dict_to_constraint(entry)
            except Exception:  # noqa: BLE001
                continue
            panel._constraints.append((entry.get("structure", ""), c))
            panel._results[id(c)] = None
        panel._rebuild_list()
        # Forzar la evaluación de las restricciones recién cargadas.
        panel.request_evaluate.emit()
        return {"structures": missing, "plans": missing_plans, "overridden": overridden}

    def _load_project(self):
        """Carga un proyecto JSON y lo aplica con degradación elegante.

        Valida que cada carpeta, UID de serie y matriz de registro sigan
        existiendo antes de llamar a ``_register``. Si algo falta, no se
        registra (evita cuelgues/errores con rutas muertas) y se avisa para
        revincular manualmente. El estado de estructuras y restricciones se
        aplica DESPUÉS de ``_register`` (que recrea las filas), de modo que no
        queda sobrescrito: se deja en ``_pending_project_state`` y es
        ``_register`` quien lo aplica al terminar. Si faltan archivos, queda
        pendiente hasta que el usuario los revincule y pulse "Registrar".
        """
        path, _ = QFileDialog.getOpenFileName(
            self, "Cargar Proyecto", self._last_dir,
            "Proyecto (*.json);;JSON (*.json)"
        )
        if not path:
            return
        self._last_dir = os.path.dirname(path)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error al leer el proyecto", str(exc))
            return
        if not isinstance(data, dict):
            QMessageBox.critical(
                self, "Proyecto inválido",
                "El archivo no tiene el formato de proyecto esperado."
            )
            return

        warn_style = "color: #C62828; font-weight: bold;"
        auto_register = True

        self._chk_single_ct.blockSignals(True)
        self._combo_prim.blockSignals(True)
        try:
            # --- Modo un solo CT ---
            self._chk_single_ct.setChecked(bool(data.get("single_ct", False)))

            # --- CT primario ---
            self._combo_prim.clear()
            self._prim_folder = None
            prim = data.get("primary") or {}
            folder = prim.get("folder")
            uid = prim.get("series_uid")
            if not folder or not os.path.isdir(folder):
                self._lbl_prim_path.setStyleSheet(warn_style)
                self._lbl_prim_path.setText("⚠️ Carpeta no encontrada")
                auto_register = False
            else:
                infos = self._safe_list_series(folder)
                info = self._find_series(infos, uid)
                if infos:
                    self._populate_combo(self._combo_prim, infos)
                self._prim_folder = folder
                if info is None:
                    self._lbl_prim_path.setStyleSheet(warn_style)
                    self._lbl_prim_path.setText(
                        "⚠️ Serie original no encontrada en la carpeta"
                    )
                    auto_register = False
                else:
                    self._select_series(self._combo_prim, uid)
                    self._lbl_prim_path.setStyleSheet("")
                    self._lbl_prim_path.setText(folder)

            # --- CTs previos ---
            for i in range(len(self._previous_inputs) - 1, -1, -1):
                self._remove_previous_block(i)
            for item in (data.get("previous") or []):
                self._add_previous_block()
                entry = self._previous_inputs[-1]
                p_folder = item.get("folder")
                p_uid = item.get("series_uid")
                reg_file = item.get("reg_file")
                if not p_folder or not os.path.isdir(p_folder):
                    entry["ct_path"].setStyleSheet(warn_style)
                    entry["ct_path"].setText("⚠️ Carpeta no encontrada")
                    auto_register = False
                else:
                    infos = self._safe_list_series(p_folder)
                    info = self._find_series(infos, p_uid)
                    if infos:
                        self._populate_combo(entry["combo_series"], infos)
                    entry["folder"] = p_folder
                    if info is None:
                        entry["ct_path"].setStyleSheet(warn_style)
                        entry["ct_path"].setText(
                            "⚠️ Serie original no encontrada en la carpeta"
                        )
                        auto_register = False
                    else:
                        self._select_series(entry["combo_series"], p_uid)
                        entry["ct_path"].setStyleSheet("")
                        entry["ct_path"].setText(p_folder)
                if not reg_file or not os.path.isfile(reg_file):
                    entry["reg_path"].setStyleSheet(warn_style)
                    entry["reg_path"].setText("⚠️ Matriz de registro no encontrada")
                    auto_register = False
                else:
                    try:
                        entry["reg"] = ip.SpatialRegistration(reg_file)
                        entry["reg_file"] = reg_file
                        entry["reg_path"].setStyleSheet("")
                        entry["reg_path"].setText(os.path.basename(reg_file))
                    except Exception:  # noqa: BLE001
                        entry["reg_path"].setStyleSheet(warn_style)
                        entry["reg_path"].setText("⚠️ Matriz de registro ilegible")
                        auto_register = False
        finally:
            self._chk_single_ct.blockSignals(False)
            self._combo_prim.blockSignals(False)
        self._on_single_ct_toggled(self._chk_single_ct.isChecked())

        # --- Resolución final ---
        # La configuración guardada (α/β, TRF, orden, restricciones) se aplica
        # dentro de _register, una vez creadas las filas de estructuras.
        self._pending_project_state = data
        if auto_register:
            if self._register() and self._dose_sum is not None:
                self._start_bio_compute()
        else:
            QMessageBox.warning(
                self, "Proyecto cargado con incidencias",
                "Se ha cargado el proyecto pero algunos archivos o series DICOM "
                "ya no están en su ubicación original. Por favor, revincúlalos "
                "manualmente usando los botones 'Examinar...' antes de registrar.\n\n"
                "La configuración guardada (α/β, TRF, prioridad de estructuras, "
                "restricciones y fracciones/prescripción editadas) se aplicará "
                "al pulsar 'Registrar y visualizar'."
            )

    def _on_single_ct_toggled(self, checked):
        """Muestra/oculta los CTs previos según el modo un solo CT."""
        container_widget = self._previous_container.parentWidget()
        if container_widget is not None:
            container_widget.setVisible(not checked)

    # ------------------------------------------------------------ registro
    def _register(self):
        """Carga los volúmenes, aplica las matrices y (re)inicia las vistas.

        Al recargar las estructuras se conserva la configuración del usuario
        (α/β, TRF, orden, colores, visibilidad y restricciones), asignada por
        nombre de estructura: la de un proyecto recién cargado si lo hay o,
        si no, la que había antes de pulsar "Registrar".

        Devuelve True si el registro terminó correctamente.
        """
        prim_info = self._combo_prim.currentData()
        single_ct = self._chk_single_ct.isChecked()

        if prim_info is None:
            QMessageBox.warning(self, "Faltan datos", "Selecciona el CT primario.")
            return False
        if getattr(self, "_prim_folder", None) is None:
            QMessageBox.warning(self, "Faltan datos", "Selecciona la carpeta del CT primario.")
            return False

        incomplete = [
            e["name"] for e in self._previous_inputs
            if e.get("folder") is None or e.get("combo_series").count() == 0 or e.get("reg") is None
        ]
        if not single_ct and incomplete:
            QMessageBox.warning(
                self, "Faltan datos",
                "Cada CT previo necesita carpeta, serie y matriz de registro:\n"
                + "\n".join(f"- {n}" for n in incomplete),
            )
            return False

        if not single_ct:
            error = ip.repeated_treatment_error(
                [("CT primario", self._prim_folder)]
                + [(e["name"], e["folder"]) for e in self._previous_inputs]
            )
            if error:
                QMessageBox.critical(self, "Tratamientos repetidos", error)
                self.statusBar().showMessage("Registro cancelado: tratamientos repetidos.")
                return False

        from_project = self._pending_project_state is not None
        carry = self._pending_project_state if from_project else self._current_user_state()

        self.statusBar().showMessage("Cargando volúmenes...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        success = False
        try:
            prim = ip.load_volume(self._prim_folder, prim_info)
            self._prim = prim
            self._prev_vols = []
            if single_ct:
                self._sec = prim
                self._sec_reg = prim
                self._sec_orig = prim
            else:
                for i, entry in enumerate(self._previous_inputs):
                    pv = ip.load_volume(entry["folder"], entry["combo_series"].currentData())
                    matrix, _ = entry["reg"].mapping_secondary_to_primary(
                        prim.info.frame_of_reference, pv.info.frame_of_reference
                    )
                    self.statusBar().showMessage(
                        f"Remuestreando {entry['name']} al CT primario..."
                    )
                    reg_image, reg_mask = ip.rigid_resample_masked(pv.image, matrix, prim.image)
                    orig_image, orig_mask = ip.rigid_resample_masked(pv.image, np.eye(4), prim.image)
                    self._prev_vols.append({
                        "name": entry["name"],
                        "orig": ip.CTVolume(orig_image, pv.info, coverage=orig_mask),
                        "reg": ip.CTVolume(reg_image, pv.info, coverage=reg_mask),
                        "matrix": matrix,
                        "plan_uids": ip.plan_uids_for_rtdoses(entry["folder"]),
                    })
                # Compatibilidad: si no hay previos, la "secundaria" es el primario.
                self._sec = prim
                self._sec_reg = prim
                self._sec_orig = prim

            # Poblar el selector de vista de fusión.
            self._populate_fusion_view()

            self._vmin, self._vmax = ip.compute_window([prim, self._fusion_source()])
            self._window_preset = "Auto (percentiles)"
            self._window_center = (self._vmin + self._vmax) / 2.0
            self._window_width = self._vmax - self._vmin
            self._sync_window_widgets()

            self._dividers = {o: None for o in ip.ORIENTATIONS}
            self._checker_offset = {o: (0.0, 0.0) for o in ip.ORIENTATIONS}
            self._setup_panels()
            self._load_structures()
            # Configurar los roles TRF tras cargar las estructuras (por plan previo).
            roles = ["primaria"] + [v["name"] for v in self._prev_vols]
            self._structure_panel.set_roles(roles)
            self._load_doses()
            self._load_warnings = self._compute_load_warnings()
            self._populate_plan_tab()
            success = True
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error al registrar", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

        if success:
            self._pending_project_state = None
            missing = self._apply_loaded_state(carry) if carry is not None else {}
            self.statusBar().showMessage("Listo. Agradecemos que seas tan ético")
            self._refresh_all()
            parts = []
            if missing.get("structures"):
                parts.append(
                    "Estructuras que no están en el RTSTRUCT actual (su α/β y TRF "
                    "no se han aplicado):\n"
                    + "\n".join(f"- {n}" for n in missing["structures"])
                )
            if missing.get("plans"):
                parts.append(
                    "Planes con fracciones/prescripción editadas que ya no se "
                    "encuentran (se usan los valores del RTPLAN):\n"
                    + "\n".join(f"- {n}" for n in missing["plans"])
                )
            if missing.get("overridden"):
                parts.append(
                    "El proyecto se guardó con el contorno externo por encima de "
                    "estas estructuras, así que su α/β y su TRF no se aplicaban. "
                    "Ahora el contorno externo va siempre el último y su BED/EQD2 "
                    "puede cambiar respecto a los resultados anteriores:\n"
                    + "\n".join(f"- {n}" for n in missing["overridden"])
                )
            if from_project and parts:
                QMessageBox.warning(
                    self, "Cambios respecto al proyecto guardado", "\n\n".join(parts)
                )
            data_warnings = self._data_warnings()
            if data_warnings:
                QMessageBox.warning(
                    self, "Avisos sobre los datos",
                    "Se han detectado posibles problemas en los datos. La suma se ha "
                    "hecho igualmente; revísalos antes de dar el resultado por "
                    "bueno (también aparecen en la pestaña 'Plan / Fraccionamiento' "
                    "y en el informe PDF):\n\n"
                    + "\n\n".join(f"• {w}" for w in data_warnings),
                )
        else:
            self.statusBar().showMessage("Registro fallido. Revisa la selección.")
        return success

    def _populate_fusion_view(self):
        """Rellena el selector de vista de fusión con los CTs previos."""
        combo = self._combo_fusion_view
        combo.blockSignals(True)
        combo.clear()
        if not self._prev_vols:
            combo.addItem("Primario (sin secundaria)")
        else:
            for v in self._prev_vols:
                combo.addItem(v["name"])
        combo.blockSignals(False)

    def _setup_panels(self):
        """Configura los sliders de cada orientación y centra los cortes."""
        for orientation, panel in self._panels.items():
            count = self._prim.slice_count(orientation)
            panel.slider.setRange(0, count - 1)
            panel.slider.setValue(count // 2)
            panel.canvas.reset_view()

    def _load_structures(self):
        """Auto-detecta el RTSTRUCT del primario y actualiza el panel de estructuras."""
        self._structures = None
        self._invalidate_uncertainty()
        self._constraint_panel.clear()
        path = ip.find_structure_set(self._prim_folder, self._prim.info.frame_of_reference)
        self._struct_path = path
        if path is None:
            self._structure_panel.clear()
            self._constraint_panel.set_structures([])
            self.statusBar().showMessage("Registro listo. No se encontraron estructuras (RTSTRUCT).")
            return
        try:
            self._structures = ip.RTStructureSet(path, self._prim)
            self._structure_panel.set_structures(
                self._structures.names, self._structures.colors,
                external=self._structures.external_indices,
            )
            self._constraint_panel.set_structures(self._structures.names)
            self.statusBar().showMessage(
                f"Registro listo. Estructuras: {os.path.basename(path)} ({self._structures.count})."
            )
        except Exception as exc:  # noqa: BLE001 - el visor sigue funcionando sin estructuras
            self._structures = None
            self._structure_panel.clear(f"No se pudieron cargar las estructuras:\n{exc}")
            self._constraint_panel.set_structures([])
            self.statusBar().showMessage("Registro listo. Error al cargar las estructuras.")

    def _load_doses(self):
        """Auto-detecta los RTDOSE de todas las carpetas y calcula la suma voxelizada.

        Cada dosis se asigna a un rol ("primaria" o "Previo N") según la carpeta
        de origen (o el UID de plan en modo un solo CT). Todas se transforman con
        su matriz correspondiente (identidad para la primaria) y se acumulan sobre
        la rejilla del CT primario.
        """
        # Cualquier cálculo BED/EQD2 en curso pertenece a las dosis anteriores:
        # al cambiar la generación su resultado se descartará al llegar.
        self._bio_generation += 1
        self._invalidate_uncertainty()
        self._dose_sum = None
        self._dose_bed = None
        self._dose_eqd2 = None
        self._dose_sum_by_role = {}
        self._dose_bed_by_role = {}
        self._dose_eqd2_by_role = {}
        self._plan_groups = []
        self._dose_records = []
        self._rtplan_paths = []
        self._dose_skipped_lines = []
        self._bio_mode = "physical"
        self._bio_parameters = None
        self._set_bio_status_mode()
        for r in (getattr(self, "_radio_bed", None), getattr(self, "_radio_eqd2", None)):
            if r is not None:
                r.setEnabled(False)

        folders = [(self._prim_folder, np.eye(4))]
        folders += [(e["folder"], v["matrix"])
                    for e, v in zip(self._previous_inputs, self._prev_vols)
                    if e.get("folder") is not None]
        # En modo un solo CT, "carpeta previa" se asigna después por UID de plan.
        single_ct = self._chk_single_ct.isChecked()
        if single_ct:
            folders = [(self._prim_folder, np.eye(4))]

        paths = set()
        for folder, _ in folders:
            if folder:
                paths.update(ip.find_dose_files(folder))
        if not paths:
            self._populate_plan_tab()
            self._update_dvh()
            return

        # Fracciones y prescripción de cada RTPlan de las carpetas (una pasada).
        plan_info = {}
        for folder, _ in folders:
            if folder:
                plan_info.update(ip.plan_info_map(folder))

        # Metadatos de filiación del paciente (para informe PDF).
        rtplan_paths = []
        for folder, _ in folders:
            if folder:
                rtplan_paths.extend(ip.find_rtplans(folder))
        self._rtplan_paths = list(rtplan_paths)
        self._patient_metadata = ip.extract_patient_metadata(rtplan_paths)
        name = self._patient_metadata.get("patient_name", "Desconocido")
        nhc = self._patient_metadata.get("patient_id", "---")
        self._lbl_patient_banner.setText(f" PACIENTE: {name}  |  NHC: {nhc}")

        prim_for = self._prim.info.frame_of_reference
        dose_sum = ip.DoseSum(self._prim.image)
        dose_sum_by_role = {}
        assigned = []
        skipped = []
        groups = {}  # (uid del plan, matriz) -> {"images", "n", "matrix", ...}
        role_by_for = {prim_for: ("primaria", np.eye(4))}
        role_by_plan = {}
        for v in self._prev_vols:
            role_by_for[v["orig"].info.frame_of_reference] = (v["name"], v["matrix"])
            # Vínculo inequívoco por UID de plan: varios previos pueden compartir
            # el mismo FrameOfReferenceUID (CT duplicado) pero no el mismo plan.
            for puid in v.get("plan_uids") or []:
                role_by_plan[puid] = (v["name"], v["matrix"])

        if single_ct:
            # --- MODO UN SOLO CT: todas las dosis son sobre la misma imagen ---
            # Se agrupan por UID de plan; el primero → primaria, el resto → Previo k.
            uid_role = {}
            uid_list = []
            pending = []
            for path in sorted(paths):
                try:
                    dose = ip.DoseVolume(path)
                except Exception as exc:  # noqa: BLE001
                    skipped.append((os.path.basename(path), str(exc)))
                    continue
                if dose.frame_of_reference != prim_for:
                    skipped.append((
                        os.path.basename(path),
                        f"FrameOfReferenceUID no coincide con el CT: {dose.frame_of_reference}",
                    ))
                    continue
                uid = ip.referenced_plan_uid(path) or os.path.basename(path)
                if uid not in uid_list:
                    uid_list.append(uid)
                pending.append((path, dose, uid, np.eye(4)))
            for k, uidv in enumerate(uid_list):
                uid_role[uidv] = "primaria" if k == 0 else f"Previo {k}"
            for path, dose, uid, mat in pending:
                role = uid_role[uid]
                key = (uid, tuple(np.asarray(mat, dtype=float).ravel()))
                info_n, info_rx = plan_info.get(uid, (None, None))
                group = groups.setdefault(key, {
                    "images": [],
                    "n": int(info_n) if info_n else 0,
                    "matrix": mat,
                    "role": role,
                    "uid": uid,
                    "prescription": float(info_rx) if info_rx else None,
                    # Valores originales del RTPLAN (referencia de "modificado").
                    "dicom_n": int(info_n) if info_n else 0,
                    "dicom_prescription": float(info_rx) if info_rx else None,
                    "factor": 1.0,
                })
                group["images"].append(dose.image)
                self._dose_records.append(self._dose_record(path, dose, role, uid))
                dose_sum.add(dose, mat)
                dose_sum_by_role.setdefault(
                    role, ip.DoseSum(self._prim.image)).add(dose, mat)
                assigned.append((os.path.basename(path), role))
        else:
            # --- MODO MÚLTIPLE: asignación por UID de RTPLAN (con respaldo por FOR) ---
            # Se prefiere el UID del plan referenciado porque dos planes previos
            # pueden compartir FrameOfReferenceUID (CT duplicado) pero nunca el
            # mismo RTPLAN, garantizando el rol correcto para cada uno.
            for path in sorted(paths):
                try:
                    dose = ip.DoseVolume(path)
                except Exception as exc:  # noqa: BLE001
                    skipped.append((os.path.basename(path), str(exc)))
                    continue
                puid = ip.referenced_plan_uid(path)
                info = role_by_plan.get(puid)
                if info is None:
                    info = role_by_for.get(dose.frame_of_reference)
                if info is None:
                    skipped.append((
                        os.path.basename(path),
                        f"Sin plan ni FrameOfReferenceUID asociado (FOR: {dose.frame_of_reference})",
                    ))
                    continue
                role, mat = info
                dose_sum.add(dose, mat)
                dose_sum_by_role.setdefault(
                    role, ip.DoseSum(self._prim.image)).add(dose, mat)
                assigned.append((os.path.basename(path), role))

                uid = puid or os.path.basename(path)
                self._dose_records.append(self._dose_record(path, dose, role, uid))
                key = (uid, tuple(np.asarray(mat, dtype=float).ravel()))
                info_n, info_rx = plan_info.get(uid, (None, None))
                group = groups.setdefault(key, {
                    "images": [],
                    "n": int(info_n) if info_n else 0,
                    "matrix": mat,
                    "role": role,
                    "uid": uid,
                    "prescription": float(info_rx) if info_rx else None,
                    # Valores originales del RTPLAN (referencia de "modificado").
                    "dicom_n": int(info_n) if info_n else 0,
                    "dicom_prescription": float(info_rx) if info_rx else None,
                    "factor": 1.0,
                })
                group["images"].append(dose.image)

        self._plan_groups = [g for g in groups.values()]
        # Se guarda antes del posible retorno: si no se pudo sumar ninguna
        # dosis, los ignorados son justo lo que hay que avisar.
        self._dose_skipped_lines = [f"{n} ({r})" for n, r in skipped]
        roles = ["primaria"]
        for g in self._plan_groups:
            role = g.get("role")
            if role and role not in roles:
                roles.append(role)
        self._structure_panel.set_roles(roles)
        combo_view = self._combo_dose_view
        combo_view.blockSignals(True)
        combo_view.clear()
        combo_view.addItem("Suma total", "sum")
        for r in roles:
            combo_view.addItem(ip.plan_label(r), r)
        combo_view.blockSignals(False)
        if dose_sum.count == 0:
            self._populate_plan_tab()
            self._update_dvh()
            return

        self._dose_sum = dose_sum
        self._dose_sum_by_role = dose_sum_by_role
        self._dose_assign_lines = [f"{name}: dosis {role} (en Gy)" for name, role in assigned]
        self._populate_plan_tab()
        self.statusBar().showMessage(f"Dosis sumadas ({dose_sum.count}).")
        self._update_dvh()
        if hasattr(self, "_btn_export_pdf"):
            self._btn_export_pdf.setEnabled(True)
        if hasattr(self, "_btn_export_dvh"):
            self._btn_export_dvh.setEnabled(True)

    # ---------------------------------------------------- renderizado
    def _refresh_all(self):
        if self._prim is None:
            return
        for orientation in ip.ORIENTATIONS:
            self._render_panel(orientation)

    def _fusion_source(self):
        """Volumen remuestreado a fusionar contra el primario, según la vista elegida."""
        idx = self._combo_fusion_view.currentIndex()
        if self._prev_vols and 0 <= idx < len(self._prev_vols):
            vol = self._prev_vols[idx]
            return vol.get("orig") if self._mode == ip.MODE_ORIGINAL else vol.get("reg")
        return self._sec_orig if self._mode == ip.MODE_ORIGINAL else self._sec_reg

    def _render_panel(self, orientation):
        """Renderiza el corte actual de la orientación y lo envía a su lienzo."""
        panel = self._panels[orientation]
        index = panel.slider.value()

        prim_slice, width_mm, height_mm, flip_x = self._prim.slice_2d(orientation, index)
        source = self._fusion_source()
        sec_slice, _, _, _ = source.slice_2d(orientation, index)
        coverage = source.coverage_slice_2d(orientation, index)

        divider = self._dividers[orientation]
        if self._mode == ip.MODE_DIVIDER and divider is None:
            divider = 0.5 * width_mm
            self._dividers[orientation] = divider

        rgb = ip.render_fusion(
            prim_slice, sec_slice, self._mode,
            self._vmin, self._vmax,
            alpha=self._alpha, tile=self._tile,
            divider_mm=divider, phys_width_mm=width_mm, flip_x=flip_x,
            checker_offset=self._checker_offset[orientation],
            coverage_mask=coverage,
        )

        # Dosis (RTDOSE): colorwash o líneas de isodosis sobre el primario.
        dose = self._active_dose()
        if self._show_dose and dose is not None and dose.count > 0:
            dose_slice = dose.slice_2d(orientation, index)
            vmin, vmax = self._get_dose_range()
            if self._dose_mode == "isodose":
                overlay = ip.render_isodose_overlay(
                    dose_slice, self._isodose_levels_gy(), opacity=self._dose_opacity
                )
            else:
                overlay = ip.render_dose_overlay(
                    dose_slice, vmin, vmax, opacity=self._dose_opacity
                )
            if overlay is not None:
                a = overlay[..., 3:4].astype(np.float32) / 255.0
                rgb = (
                    rgb.astype(np.float32) * (1.0 - a)
                    + overlay[..., :3].astype(np.float32) * a
                ).astype(np.uint8)

        # Estructuras (RTSTRUCT): relleno semitransparente + contorno sobre el primario.
        if self._structures is not None:
            overlay = ip.render_structure_overlay(
                self._structures.masks,
                self._structure_panel.colors(),
                [o / 100.0 for o in self._structure_panel.opacities()],
                self._structure_panel.visibles(),
                orientation, index,
            )
            if overlay is not None:
                a = overlay[..., 3:4].astype(np.float32) / 255.0
                rgb = (
                    rgb.astype(np.float32) * (1.0 - a)
                    + overlay[..., :3].astype(np.float32) * a
                ).astype(np.uint8)

        panel.canvas.set_slice(
            rgb, width_mm, height_mm,
            divider if self._mode == ip.MODE_DIVIDER else None,
        )
        # El arrastre izquierdo depende del modo de fusión activo.
        if self._mode == ip.MODE_DIVIDER:
            panel.canvas.set_control_mode("divider")
        elif self._mode == ip.MODE_CHECKERBOARD:
            panel.canvas.set_control_mode("checker")
        else:
            panel.canvas.set_control_mode("pan")

        # Escala de dosis: solo en la vista axial.
        if orientation == "axial" and self._show_dose and dose is not None and dose.count > 0:
            vmin, vmax = self._get_dose_range()
            levels = self._isodose_levels_gy() if self._dose_mode == "isodose" else []
            panel.canvas.set_dose_scale(self._dose_mode, vmin, vmax, levels)
        elif orientation == "axial":
            panel.canvas.set_dose_scale(None, 0.0, 0.0, [])

    # --------------------------------------------------------- señales
    def _on_canvas_scrolled(self, orientation, delta):
        """Rueda sobre el lienzo -> mover el slider (que regenera la vista)."""
        panel = self._panels[orientation]
        panel.slider.setValue(panel.slider.value() + delta)

    def _on_slice_changed(self, orientation, _value):
        """Slider de cortes -> regenerar esa orientación."""
        if self._prim is not None:
            self._render_panel(orientation)

    def _on_divider_moved(self, orientation, divider_mm):
        """Arrastre del divisor en modo barrido -> actualizar solo esa vista."""
        self._dividers[orientation] = divider_mm
        if self._mode == ip.MODE_DIVIDER:
            self._render_panel(orientation)

    def _on_canvas_hovered(self, orientation, wx, wy):
        """Cartel flotante con dosis física/BED/EQD2 bajo el cursor."""
        if (
            not self._chk_dose_probe.isChecked()
            or self._prim is None
            or self._dose_sum is None
        ):
            QToolTip.hideText()
            return
        slice_index = self._panels[orientation].slider.value()
        z, y, x = ip.world_mm_to_voxel(
            orientation, wx, wy, slice_index, self._prim.image
        )
        if not (0 <= z < self._prim.shape[0]
                and 0 <= y < self._prim.shape[1]
                and 0 <= x < self._prim.shape[2]):
            QToolTip.hideText()
            return
        phys = float(self._dose_sum.array[z, y, x])
        if phys == 0:
            QToolTip.hideText()
            return
        bed = (
            float(self._dose_bed.array[z, y, x])
            if self._dose_bed is not None
            else 0.0
        )
        eqd2 = (
            float(self._dose_eqd2.array[z, y, x])
            if self._dose_eqd2 is not None
            else 0.0
        )
        bed_txt = f"{bed:.2f} Gy" if bed > 0 else "---"
        eqd2_txt = f"{eqd2:.2f} Gy" if eqd2 > 0 else "---"
        text = (
            f"Física: {phys:.2f} Gy\n"
            f"BED: {bed_txt}\n"
            f"EQD2: {eqd2_txt}"
        )
        QToolTip.showText(QCursor.pos(), text, self._panels[orientation].canvas)

    def _on_mode_changed(self):
        self._mode = self._combo_mode.currentData()
        self._refresh_all()

    def _on_alpha_changed(self):
        self._alpha = self._slider_alpha.value() / 100.0
        self._lbl_alpha.setText(f"Alpha: {self._alpha:.2f}")
        if self._mode == ip.MODE_BLEND:
            self._refresh_all()

    def _on_tile_changed(self):
        self._tile = self._slider_tile.value()
        self._lbl_tile.setText(f"Tamaño tablero: {self._tile} px")
        if self._mode == ip.MODE_CHECKERBOARD:
            self._refresh_all()

    def _on_checker_shifted(self, orientation, dx, dy):
        """Arrastre del tablero -> desplazar el patrón y regenerar esa vista."""
        ox, oy = self._checker_offset[orientation]
        self._checker_offset[orientation] = (ox - dx, oy - dy)
        if self._mode == ip.MODE_CHECKERBOARD:
            self._render_panel(orientation)

    def _on_window_level_drag(self, dx, dy):
        """Arrastre con el botón derecho -> acumula W/L y aplica en lote.

        Los eventos de ratón llegan a cientos por segundo; repintar las tres
        vistas en cada uno sería costoso. Se acumulan los desplazamientos y se
        aplican 30 ms después (single-shot), dando sensación de continuidad.
        """
        if self._prim is None:
            return
        self._wl_accum[0] += float(dx)
        self._wl_accum[1] += float(dy)
        if not self._wl_timer.isActive():
            self._wl_timer.start()

    def _apply_window_level_drag(self):
        """Aplica el W/L acumulado durante la ventana de 30 ms."""
        dx, dy = self._wl_accum
        self._wl_accum = [0.0, 0.0]
        if self._prim is None:
            return
        # Convención: arrastrar a la derecha ensancha la ventana; hacia abajo
        # sube el nivel (más brillo). Escala normalizada al rango del dato.
        span = max(self._vmax - self._vmin, 1.0)
        self._window_width = max(1.0, self._window_width + dx * span * 0.002)
        self._window_center = self._window_center - dy * span * 0.002
        self._window_preset = "Personalizada"
        self._sync_window_widgets()
        self._apply_window(*ip.window_from_level_width(
            self._window_center, self._window_width))

    def _on_dose_toggled(self):
        """Mostrar / ocultar el colorwash de la dosis sumada."""
        self._show_dose = self._chk_show_dose.isChecked()
        self._refresh_all()

    def _on_dose_opacity_changed(self):
        """Opacidad del colorwash de dosis -> redibujar las vistas."""
        self._dose_opacity = self._slider_dose.value() / 100.0
        self._lbl_dose_opacity.setText(f"Opacidad: {self._dose_opacity:.2f}")
        if self._show_dose:
            self._refresh_all()

    def _on_dose_mode_changed(self):
        """Alterna entre colorwash (relleno) e isodosis (líneas)."""
        self._dose_mode = "isodose" if self._radio_isodose.isChecked() else "colorwash"
        self._refresh_all()

    def _on_dose_levels_changed(self):
        self._dose_level_count = int(self._spin_dose_levels.value())
        if self._dose_mode == "isodose":
            self._refresh_all()

    def _on_dose_ref_changed(self):
        is_abs = self._combo_dose_ref.currentIndex() == 1
        self._dose_ref_mode = "absolute" if is_abs else "relative"
        suffix = " Gy" if is_abs else " %"
        self._spin_dose_min.setSuffix(suffix)
        self._spin_dose_max.setSuffix(suffix)
        if is_abs:
            dose = self._active_dose()
            if dose is not None and dose.count > 0:
                self._spin_dose_min.setValue(self._spin_dose_min.value() / 100.0 * dose.max_dose)
                self._spin_dose_max.setValue(self._spin_dose_max.value() / 100.0 * dose.max_dose)
        else:
            dose = self._active_dose()
            if dose is not None and dose.count > 0 and dose.max_dose > 0:
                self._spin_dose_min.setValue(self._spin_dose_min.value() / dose.max_dose * 100.0)
                self._spin_dose_max.setValue(self._spin_dose_max.value() / dose.max_dose * 100.0)
        self._refresh_all()

    def _on_dose_range_changed(self):
        self._dose_min_val = self._spin_dose_min.value()
        self._dose_max_val = self._spin_dose_max.value()
        self._refresh_all()

    def _get_dose_range(self):
        """Devuelve (min_gy, max_gy) según el modo y los spinboxes."""
        dose = self._active_dose()
        if dose is None or dose.count == 0:
            return 0.0, 1.0
        if self._dose_ref_mode == "relative":
            frac_min = self._spin_dose_min.value() / 100.0
            frac_max = self._spin_dose_max.value() / 100.0
            return frac_min * dose.max_dose, frac_max * dose.max_dose
        return self._spin_dose_min.value(), self._spin_dose_max.value()

    def _isodose_levels_gy(self):
        """Niveles de isodosis (Gy) equidistantes dentro del rango definido."""
        n = max(int(self._dose_level_count), 1)
        vmin, vmax = self._get_dose_range()
        if vmax <= vmin:
            return [vmin] * n
        return [float(vmin + (vmax - vmin) * (i + 1) / (n + 1)) for i in range(n)]

    # ---------------------------------------------------------------- DVH
    def _active_dose(self):
        """Dosis activa según el modo (física/BED/EQD2) y el plan seleccionado."""
        target = self._combo_dose_view.currentData()
        if target == "sum" or target is None:
            if self._bio_mode == "bed" and self._dose_bed is not None:
                return self._dose_bed
            if self._bio_mode == "eqd2" and self._dose_eqd2 is not None:
                return self._dose_eqd2
            return self._dose_sum
        if self._bio_mode == "bed":
            return self._dose_bed_by_role.get(target)
        if self._bio_mode == "eqd2":
            return self._dose_eqd2_by_role.get(target)
        return self._dose_sum_by_role.get(target)

    def _dose_scope(self):
        """(texto, ¿es toda la dosis acumulada?, detalle) de la dosis que se ve."""
        if self._dose_sum is None or self._dose_sum.count == 0:
            return "sin dosis", True, ""
        if self._bio_mode == "physical" or self._bio_parameters is None:
            plans = [(g.get("role", "primaria"), True) for g in self._plan_groups]
        else:
            # Con las fracciones del último cálculo, no con las que se estén editando.
            plans = [(role, n > 0) for _, role, n, _ in self._bio_parameters["plans"]]
        combo = self._combo_dose_view
        position = {combo.itemData(i): i for i in range(combo.count())}
        plans.sort(key=lambda p: position.get(p[0], len(position)))
        return ip.dose_scope(combo.currentData(), plans)

    def _mode_name(self):
        """Nombre corto del modo de dosis visible: física, BED o EQD2."""
        return {"bed": "BED", "eqd2": "EQD2"}.get(self._bio_mode, "física")

    def _dose_file_tag(self):
        """Dosis visible en forma de nombre de archivo ("suma_total", "Previo_1"...)."""
        view = self._combo_dose_view.currentData()
        if view in (None, "sum"):
            return "suma_total"
        return "plan_primario" if view == "primaria" else str(view).replace(" ", "_")

    def _current_bio_parameters(self):
        """α/β, TRF, N y orden actuales, comparables con los del último cálculo."""
        panel = self._structure_panel
        return ip.biological_parameters(
            self._plan_groups, panel.alpha_betas(), panel.background_ab(),
            panel.trfs_by_role(), panel.background_trfs_by_role(), panel.order(),
        )

    def _stale_changes(self):
        """Cambios que la BED/EQD2 que se está viendo todavía no recoge.

        Lista vacía si está al día o si se ve la dosis física, que no depende
        de ninguno de esos parámetros.
        """
        if self._bio_mode == "physical" or self._bio_parameters is None:
            return []
        names = self._structures.names if self._structures is not None else []
        return ip.biological_changes(
            self._bio_parameters, self._current_bio_parameters(), names
        )

    def _update_dose_labels(self):
        """Actualiza los textos que dicen qué dosis se ve y si está al día."""
        has_dose = self._dose_sum is not None and self._dose_sum.count > 0
        changes = self._stale_changes()
        mode = self._mode_name()
        scope, is_total, detail = self._dose_scope() if has_dose else ("", True, "")

        if changes:
            shown = "; ".join(changes[:3])
            if len(changes) > 3:
                shown += f"; y {len(changes) - 3} más"
            self._lbl_stale.setText(
                f"<b>⚠ Dosis sin actualizar.</b> La {mode} que se ve es anterior a "
                f"estos cambios: {html.escape(shown)}."
            )
            if self._stale_banner.isHidden():
                self.statusBar().clearMessage()   # decía "Dosis biológica recalculada"
        self._stale_banner.setVisible(bool(changes))
        self._btn_stale.setEnabled(not self._bio_running)
        self._set_bio_status_mode()

        label = f"{mode} · {scope}" if has_dose else ""
        title = f"dosis {label}" if label and self._bio_mode == "physical" else label
        self._dvh_panel.set_dose_label(
            f"{title} · SIN ACTUALIZAR" if changes else title
        )
        text = f"Dosis evaluada: <b>{label}</b>." if label else ""
        if label and detail:
            text += f" {detail}"
        if changes:
            text += (" <b>⚠ Sin actualizar:</b> los resultados son anteriores a los "
                     "últimos cambios. Recalcula antes de usarlos.")
        self._constraint_panel.set_dose_label(text, alert=bool(changes) or not is_total)

    def _require_current_dose(self, title, action):
        """True si la dosis visible está al día; si no, ofrece recalcularla.

        ``action`` completa la frase "No se puede ...".
        """
        changes = self._stale_changes()
        if not changes:
            return True
        text = (
            f"No se puede {action}: la {self._mode_name()} que se ve es anterior a "
            "estos cambios:\n" + "\n".join(f"- {c}" for c in changes)
        )
        if self._bio_running:
            QMessageBox.information(
                self, title, f"{text}\n\nSe está recalculando: espera a que termine."
            )
            return False
        if self._confirm(title, text, "Recalcular ahora"):
            self._start_bio_compute()
        return False

    def _confirm(self, title, text, accept):
        """Diálogo de aviso con los botones ``accept`` y "Cancelar"."""
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        yes = box.addButton(accept, QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(yes)
        box.exec()
        return box.clickedButton() is yes

    def _on_structures_changed(self):
        """Cualquier cambio del panel de estructuras redibuja las vistas."""
        if self._prim is not None:
            self._refresh_all()
        self._update_dvh()

    def _update_dvh(self):
        """Recalcula los DVH (widget, caché y restricciones).

        El `StructureDVH` de cada estructura (curva + D_min/D_max/D_mean +
        volumen) se calcula una sola vez y se comparte entre el widget del
        cuadrante y el evaluador de restricciones para garantizar consistencia.
        """
        self._dvh_data = {}
        dose = self._active_dose()
        if dose is None or dose.count == 0:
            self._dvh_panel.show_message(
                "No hay dosis para el modo activo. Carga RTDOSE o calcula BED/EQD2."
            )
            self._evaluate_constraints()
            return
        if self._structures is None:
            self._dvh_panel.show_message("Selecciona estructuras para calcular el DVH.")
            self._evaluate_constraints()
            return
        dose_arr = dose.array
        spacing_mm = self._prim.image.GetSpacing()
        names = self._structures.names
        masks = self._structures.masks
        for name, mask in zip(names, masks):
            self._dvh_data[name] = ip.build_structure_dvh(dose_arr, mask, spacing_mm)
        self._dvh_panel.update_curves(
            dose_arr, names, masks,
            self._structure_panel.colors(),
            self._structure_panel.visibles(),
        )
        self._evaluate_constraints()

    def _evaluate_constraints(self):
        """Re-evalúa las restricciones con los DVH en caché."""
        target = self._combo_dose_view.currentData()
        self._constraint_panel.set_dose_context(self._bio_mode, target in (None, "sum"))
        self._update_dose_labels()
        self._constraint_panel.evaluate(self._dvh_data)

    # --------------------------------------------------- dosis biológica
    def _set_bio_status_mode(self):
        """Muestra en la etiqueta de estado el modo de dosis activo."""
        labels = {
            "physical": "Dosis Física (Gy)",
            "bed": "Dosis BED (Gy)",
            "eqd2": "Dosis EQD2 (Gy)",
        }
        if self._bio_running:
            return   # la etiqueta muestra el progreso del cálculo
        text = f"Modo: {labels.get(self._bio_mode, '—')}"
        if self._stale_changes():
            text += " · sin actualizar"
        self._lbl_bio_status.setText(text)

    def _on_bio_mode_selected(self, button):
        """Cambia entre dosis Física / BED / EQD2 (vistas, DVH y restricciones)."""
        if button is self._radio_bed:
            self._bio_mode = "bed"
        elif button is self._radio_eqd2:
            self._bio_mode = "eqd2"
        else:
            self._bio_mode = "physical"
        self._set_bio_status_mode()
        if self._prim is not None:
            self._refresh_all()
        self._update_dvh()

    def _start_bio_compute(self):
        """Encarga el cálculo de BED/EQD2 al hilo de trabajo."""
        if self._prim is None:
            QMessageBox.warning(self, "Dosis biológica", "Registra primero los CT.")
            return
        if not self._plan_groups:
            QMessageBox.warning(
                self, "Dosis biológica",
                "No hay dosis agrupadas por plan.\n"
                "Carga RTDOSE con su RTPlan asociado.",
            )
            return
        if not any(g.get("n") for g in self._plan_groups):
            QMessageBox.warning(
                self, "Dosis biológica",
                "No se encontraron fracciones (N) en los RTPLAN.\n"
                "Edítalas en la pestaña 'Plan / Fraccionamiento'.",
            )
            return
        missing_n = ip.missing_fractions_warnings(self._plan_groups)
        if missing_n:
            QMessageBox.warning(
                self, "Dosis biológica",
                "Se calcula igualmente, pero:\n\n"
                + "\n\n".join(f"• {w}" for w in missing_n),
            )
        self._request_bio_compute(auto_switch=False)

    def _request_bio_compute(self, auto_switch=False):
        """Encola un recálculo (suma física + BED/EQD2) en el hilo de trabajo.

        Si ya hay un cálculo en curso, la petición queda pendiente y se relanza
        al terminar con el estado más reciente (así una edición rápida nunca se
        pierde ni deja el mapa desincronizado del valor mostrado).
        """
        if self._prim is None or not self._plan_groups:
            return
        self._bio_pending = True
        self._bio_pending_auto_switch = bool(auto_switch)
        if self._bio_running:
            return
        self._dispatch_bio_job()

    def _dispatch_bio_job(self):
        """Envía el snapshot actual al worker y marca el cálculo en curso."""
        self._bio_pending = False
        self._bio_running = True
        self._set_bio_busy(True)
        snapshot = self._prepare_bio_snapshot(auto_switch=self._bio_pending_auto_switch)
        if not self._bio_thread.isRunning():
            self._bio_thread.start()
        self._bio_job_requested.emit(snapshot)

    def _prepare_bio_snapshot(self, auto_switch=False):
        """Snapshot inmutable de los datos que necesita el worker.

        Copia los valores escalares (n, factor, matriz) en el momento del envío
        para que el hilo de cálculo no lea dicts que la GUI pueda modificar a
        mitad del trabajo (race). Las imágenes SimpleITK se pasan por referencia
        pero el worker solo las lee.
        """
        masks = list(self._structures.masks) if self._structures is not None else []
        alpha_betas = self._structure_panel.alpha_betas()
        alpha_betas = alpha_betas + [3.0] * (len(masks) - len(alpha_betas))
        trfs_by_role = self._structure_panel.trfs_by_role()
        bg_trfs_by_role = self._structure_panel.background_trfs_by_role()
        return {
            "plan_groups": [
                {
                    "images": list(group.get("images") or []),
                    "n": int(group.get("n") or 0),
                    "matrix": np.asarray(group.get("matrix", np.eye(4)), dtype=float),
                    "factor": float(group.get("factor") or 1.0),
                    "role": group.get("role", "primaria"),
                }
                for group in self._plan_groups
            ],
            "reference_image": self._prim.image,
            "masks": masks,
            "alpha_betas": alpha_betas,
            "trfs_by_role": trfs_by_role,
            "background_trf_by_role": bg_trfs_by_role,
            "order": self._structure_panel.order(),
            "background_ab": self._structure_panel.background_ab(),
            "auto_switch": bool(auto_switch),
            "generation": self._bio_generation,
            "parameters": self._current_bio_parameters(),
        }

    def _set_bio_busy(self, busy):
        """Deshabilita el botón de recálculo mientras se trabaja."""
        self._btn_bio_compute.setEnabled(not busy)
        self._btn_stale.setEnabled(not busy)
        self._progress_bio.setVisible(busy)
        if busy:
            self._progress_bio.setValue(0)
            self._lbl_bio_status.setText("Calculando BED/EQD2...")

    def _on_bio_finished(self, result):
        """Aplica el resultado del worker y refresca vistas, DVH y restricciones."""
        self._bio_running = False
        if self._bio_pending:
            # Hubo ediciones durante el cálculo: relanzar con el estado final.
            self._dispatch_bio_job()
            return
        self._set_bio_busy(False)
        if result.get("generation") != self._bio_generation:
            # Se volvió a registrar mientras se calculaba: este resultado
            # corresponde a otras dosis/planes y no debe mostrarse.
            self._set_bio_status_mode()
            self.statusBar().showMessage(
                "Cálculo biológico descartado: los datos cambiaron durante el "
                "cálculo. Pulsa 'Calcular Dosis Biológica' de nuevo."
            )
            return
        # α/β, TRF o fracciones pueden haber cambiado: el peor caso ya no vale.
        self._invalidate_uncertainty(
            "Dosis recalculada: vuelve a calcular el peor caso del registro."
        )
        self._dose_bed = ip.DoseArrayView(result["bed_total"])
        self._dose_eqd2 = ip.DoseArrayView(result["eqd2_total"])
        self._dose_sum = ip.DoseArrayView(result["physical_total"])
        self._dose_bed_by_role = {
            role: ip.DoseArrayView(arr)
            for role, arr in (result.get("bed_by_role") or {}).items()
        }
        self._dose_eqd2_by_role = {
            role: ip.DoseArrayView(arr)
            for role, arr in (result.get("eqd2_by_role") or {}).items()
        }
        self._dose_sum_by_role = {
            role: ip.DoseArrayView(arr)
            for role, arr in (result.get("phys_by_role") or {}).items()
        }
        # Con qué parámetros se ha calculado: si se editaron mientras tanto, el
        # resultado ya nace sin actualizar y el aviso sigue a la vista.
        self._bio_parameters = result.get("parameters")
        self._radio_bed.setEnabled(True)
        self._radio_eqd2.setEnabled(True)
        if result.get("auto_switch") and self._bio_mode != "eqd2":
            self._bio_mode = "bed"
        self._radio_physical.setChecked(self._bio_mode == "physical")
        self._radio_bed.setChecked(self._bio_mode == "bed")
        self._radio_eqd2.setChecked(self._bio_mode == "eqd2")
        self._set_bio_status_mode()
        self.statusBar().showMessage("Dosis biológica recalculada (BED/EQD2).")
        if self._prim is not None:
            self._refresh_all()
        self._update_dvh()

    def _on_bio_error(self, message):
        """Muestra el error producido en el hilo de cálculo."""
        self._bio_running = False
        if self._bio_pending:
            self._dispatch_bio_job()
            return
        self._set_bio_busy(False)
        self._lbl_bio_status.setText(f"Error en el cálculo: {message}")
        QMessageBox.critical(self, "Dosis biológica", str(message))

    # ------------------------------------------------------- Plan / edición
    def _on_bio_progress(self, frac, label):
        """Actualiza la barra de progreso durante el cálculo.

        ``compute_biological_dose`` informa en porcentaje (0..100).
        """
        self._progress_bio.setValue(int(max(0.0, min(100.0, float(frac)))))
        self._lbl_bio_status.setText(str(label))


    # ------------------------------------------ comprobaciones de los datos
    @staticmethod
    def _dose_record(path, dose, role, uid):
        """Datos de un RTDOSE sumado que usan las comprobaciones."""
        return {
            "file": os.path.basename(path),
            "role": role,
            "uid": uid,
            "summation_type": getattr(dose, "summation_type", ""),
            "units": getattr(dose, "units", ""),
            "patient_id": getattr(dose, "patient_id", ""),
        }

    def _compute_load_warnings(self):
        """Avisos fijos de los datos cargados (se calculan al registrar).

        Tipo de dosis de cada plan, unidades, RTDOSE ignorados e ID de
        paciente de CT, RTSTRUCT, RTPLAN y RTDOSE. Nunca bloquean la suma.
        """
        warnings = []
        warnings += ip.dose_summation_warnings(self._dose_records)
        warnings += ip.dose_units_warnings(self._dose_records)
        warnings += ip.external_contour_warnings(self._structures)
        skipped = getattr(self, "_dose_skipped_lines", None) or []
        if skipped:
            warnings.append(
                "RTDOSE ignorados (no se pudieron asociar a ningún plan ni CT, "
                "así que no están en la suma):\n    " + "\n    ".join(skipped)
            )
        sources = []
        try:
            if self._prim is not None and getattr(self, "_prim_folder", None):
                sources.append(("CT primario",
                                ip.series_patient_id(self._prim_folder, self._prim.info)))
            if not self._chk_single_ct.isChecked():
                for entry in self._previous_inputs:
                    info = entry["combo_series"].currentData()
                    if entry.get("folder") and info is not None:
                        sources.append((f"CT {entry['name']}",
                                        ip.series_patient_id(entry["folder"], info)))
            if self._struct_path:
                sources.append(("RTSTRUCT", ip.dicom_patient_id(self._struct_path)))
            for path in self._rtplan_paths:
                sources.append((f"RTPLAN {os.path.basename(path)}", ip.dicom_patient_id(path)))
            for rec in self._dose_records:
                sources.append((f"RTDOSE {rec['file']}", rec.get("patient_id", "")))
        except Exception:  # noqa: BLE001 - una comprobación nunca debe romper la carga
            pass
        warnings += ip.patient_id_warnings(sources)
        return warnings

    def _data_warnings(self):
        """Todos los avisos actuales: los de la carga más los planes sin N."""
        return list(self._load_warnings) + ip.missing_fractions_warnings(self._plan_groups)

    # ------------------------------------------- incertidumbre de registro
    def _invalidate_uncertainty(self, message=None):
        """Descarta el peor caso calculado (y el que esté en curso)."""
        self._unc_generation += 1
        if hasattr(self, "_constraint_panel"):
            self._constraint_panel.clear_uncertainty(message)

    def _start_uncertainty(self, radius):
        """Valida los datos y encarga el cálculo del peor caso al hilo."""
        title = "Incertidumbre del registro"
        if self._unc_running:
            return
        if self._prim is None:
            QMessageBox.warning(self, title, "Registra primero los CT.")
            return
        if self._chk_single_ct.isChecked():
            QMessageBox.information(
                self, title,
                "En modo un solo CT todas las dosis están sobre la misma imagen "
                "y no hay registro rígido entre CT: no se aplica esta incertidumbre.",
            )
            return
        if self._structures is None:
            QMessageBox.warning(self, title, "No hay estructuras cargadas (RTSTRUCT).")
            return
        if not any(g.get("role", "primaria") != "primaria" and g.get("images")
                   for g in self._plan_groups):
            QMessageBox.warning(
                self, title,
                "No hay dosis de planes previos registrados. El error de registro "
                "solo afecta a las dosis que se llevan al CT primario con la matriz "
                "del SRO.",
            )
            return
        names = list(self._structures.names)
        constraints = [
            (names.index(name), constraint, name)
            for name, constraint in self._constraint_panel.constraints()
            if name in names
        ]
        if not constraints:
            QMessageBox.warning(
                self, title,
                "Añade primero restricciones: el peor caso se busca para cada una.",
            )
            return
        if not self._require_current_dose(title, "calcular el peor caso"):
            return
        mode = self._bio_mode
        if (mode == "bed" and self._dose_bed is None) or (
                mode == "eqd2" and self._dose_eqd2 is None):
            mode = "physical"   # es la dosis que se está mostrando
        snapshot = self._prepare_bio_snapshot()
        snapshot.update({
            "constraints": constraints,
            "mode": mode,
            "radius": float(radius),
            "generation": self._unc_generation,
        })
        self._unc_running = True
        self._constraint_panel.set_uncertainty_busy(True)
        self._constraint_panel.set_uncertainty_status("Calculando el peor caso...")
        if not self._unc_thread.isRunning():
            self._unc_thread.start()
        self._unc_job_requested.emit(snapshot)

    def _on_uncertainty_finished(self, payload):
        """Muestra el peor caso en el panel de restricciones."""
        self._unc_running = False
        self._constraint_panel.set_uncertainty_busy(False)
        if payload.get("generation") != self._unc_generation:
            self._constraint_panel.set_uncertainty_status(
                "Resultado descartado: las dosis o las estructuras cambiaron durante "
                "el cálculo. Vuelve a pulsar 'Calcular peor caso'."
            )
            return
        pairs = list(zip(payload["constraints"], payload["results"]))
        self._constraint_panel.set_uncertainty_results(
            pairs, {"mode": payload["mode"], "radius": payload["radius"]}
        )
        self.statusBar().showMessage("Peor caso del registro calculado.")

    def _on_uncertainty_error(self, message):
        self._unc_running = False
        self._constraint_panel.set_uncertainty_busy(False)
        self._constraint_panel.set_uncertainty_status(f"Error en el cálculo: {message}")
        QMessageBox.critical(self, "Incertidumbre del registro", str(message))

    # ------------------------------------------------------------- ventana HU
    def _on_window_preset_changed(self):
        label = self._combo_window.currentText()
        self._window_preset = label
        if label == "Auto (percentiles)":
            self._spin_center.setEnabled(False)
            self._spin_width.setEnabled(False)
            self._auto_window()
            return
        if label == "Personalizada":
            self._spin_center.setEnabled(True)
            self._spin_width.setEnabled(True)
            return
        for name, level_width in ip.WINDOW_PRESETS:
            if name == label and level_width is not None:
                center, width = level_width
                self._window_center = float(center)
                self._window_width = float(width)
                self._sync_window_widgets()
                self._apply_window(*ip.window_from_level_width(center, width))
                return

    def _on_window_center_changed(self):
        if self._window_preset != "Personalizada":
            return
        self._window_center = self._spin_center.value()
        self._window_width = self._spin_width.value()
        self._apply_window(*ip.window_from_level_width(
            self._window_center, self._window_width))

    def _on_window_width_changed(self):
        if self._window_preset != "Personalizada":
            return
        self._window_center = self._spin_center.value()
        self._window_width = self._spin_width.value()
        self._apply_window(*ip.window_from_level_width(
            self._window_center, self._window_width))

    def _sync_window_widgets(self):
        """Sincroniza el combo y los spinboxes con el preset/ventana activos."""
        idx = self._combo_window.findText(self._window_preset)
        if idx >= 0:
            self._combo_window.blockSignals(True)
            self._combo_window.setCurrentIndex(idx)
            self._combo_window.blockSignals(False)
        self._spin_center.blockSignals(True)
        self._spin_width.blockSignals(True)
        self._spin_center.setValue(self._window_center)
        self._spin_width.setValue(self._window_width)
        self._spin_center.blockSignals(False)
        self._spin_width.blockSignals(False)
        custom = self._window_preset == "Personalizada"
        self._spin_center.setEnabled(custom)
        self._spin_width.setEnabled(custom)

    def _auto_window(self):
        """Recalcula la ventana por percentiles y la aplica."""
        if self._prim is None:
            return
        vmin, vmax = ip.compute_window([self._prim, self._fusion_source()])
        self._window_center = (vmin + vmax) / 2.0
        self._window_width = vmax - vmin
        self._sync_window_widgets()
        self._apply_window(vmin, vmax)

    def _apply_window(self, vmin, vmax):
        self._vmin = float(vmin)
        self._vmax = float(vmax)
        self._refresh_all()

    # ---------------------------------------------------- Exportar PDF
    @staticmethod
    def _make_separator():
        """Línea horizontal divisoria para layouts."""
        line = QWidget()
        line.setFixedHeight(2)
        line.setStyleSheet("background-color: #aaa;")
        return line

    def _capture_mpr_screenshots(self):
        """Captura los tres paneles MPR y devuelve {orientación: bytes PNG}."""
        result = {}
        for orientation in ("axial", "coronal", "sagittal"):
            pixmap = self._panels[orientation].canvas.grab()
            buf = QBuffer()
            buf.open(QBuffer.OpenModeFlag.WriteOnly)
            pixmap.save(buf, "PNG", 85)
            result[orientation] = bytes(buf.data())
        return result

    def _capture_dvh_screenshot(self):
        """Captura el gráfico DVH y devuelve bytes PNG."""
        pixmap = self._dvh_panel.grab()
        buf = QBuffer()
        buf.open(QBuffer.OpenModeFlag.WriteOnly)
        pixmap.save(buf, "PNG", 90)
        return bytes(buf.data())

    def _export_pdf(self):
        """Genera un informe clínico PDF (Reporte QA) con todo el estado actual."""
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm, cm
        from reportlab.lib import colors
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
            KeepTogether,
        )
        from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

        if not self._require_current_dose("Informe QA", "exportar el informe"):
            return
        # Qué dosis recoge el informe: la suma total o un plan suelto.
        scope, is_total, scope_detail = self._dose_scope()
        scope_text = f"{self._mode_name()} · {scope}"
        is_sum = self._combo_dose_view.currentData() in (None, "sum")

        # --- Archivo destino ---
        meta = self._patient_metadata or {}
        name = meta.get("patient_name") or "Paciente"
        nhc = meta.get("patient_id") or "NHC"
        prefix = "Suma_de_dosis" if is_sum else f"Dosis_{self._dose_file_tag()}"
        default_name = f"{prefix}_{name}_{nhc}.pdf".replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Informe QA", default_name, "PDF (*.pdf)"
        )
        if not path:
            return

        physicist_name, ok = QInputDialog.getText(
            self, "Responsable del Informe",
            "Nombre del Radiofísico que firma el informe:",
        )
        if not ok:
            return

        self.statusBar().showMessage("Generando informe PDF...")
        QApplication.processEvents()

        # --- Capturas en memoria ---
        mpr = self._capture_mpr_screenshots()
        dvh_bytes = self._capture_dvh_screenshot()

        # --- Estilos ---
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle", parent=styles["Title"], fontSize=16,
            spaceAfter=6 * mm, alignment=1,
        )
        section_style = ParagraphStyle(
            "Section", parent=styles["Heading2"], fontSize=12,
            spaceBefore=6 * mm, spaceAfter=3 * mm,
        )
        body_style = ParagraphStyle(
            "BodyText2", parent=styles["BodyText"], fontSize=9,
            leading=12, spaceAfter=2 * mm,
        )
        small_style = ParagraphStyle(
            "SmallText", parent=styles["BodyText"], fontSize=8, leading=10,
        )
        scope_style = ParagraphStyle(
            "DoseScope", parent=styles["BodyText"], fontSize=11, leading=14,
            alignment=1, spaceBefore=0, spaceAfter=0,
        )

        # --- Construcción del documento ---
        doc = SimpleDocTemplate(
            path, pagesize=A4,
            leftMargin=18 * mm, rightMargin=18 * mm,
            topMargin=20 * mm, bottomMargin=18 * mm,
        )
        story = []
        page_w = A4[0] - 36 * mm  # ancho usable

        # ---- 1. Encabezado ----
        story.append(Paragraph(
            "Informe de Suma de Dosis" if is_sum
            else "Informe de Dosis de un Solo Plan", title_style,
        ))
        scope_html = f"<b>Dosis evaluada: {scope_text}</b>"
        if scope_detail:
            scope_html += f"<br/>{scope_detail}"
        scope_box = Table([[Paragraph(scope_html, scope_style)]], colWidths=[page_w])
        scope_box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1),
             colors.HexColor("#e8eaf6" if is_total else "#ffe082")),
            ("BOX", (0, 0), (-1, -1), 1,
             colors.HexColor("#9aa4b8" if is_total else "#f57c00")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(scope_box)
        story.append(Spacer(1, 4 * mm))
        now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
        story.append(Paragraph(f"Fecha de generación: {now_str}", body_style))

        meta = self._patient_metadata or {}
        if meta.get("patient_name"):
            story.append(Paragraph(
                f"<b>Paciente:</b> {meta['patient_name']}", body_style
            ))
        if meta.get("patient_id"):
            story.append(Paragraph(
                f"<b>Historia Clínica:</b> {meta['patient_id']}", body_style
            ))
        if meta.get("plan_date"):
            story.append(Paragraph(
                f"<b>Fecha de planificación:</b> {meta['plan_date']}", body_style
            ))

        now_short = datetime.now().strftime("%d/%m/%Y")
        sig_text = (
            f"Evaluado y aprobado por (Radiofísico): <b>{physicist_name}</b>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
            f"Fecha: {now_short}"
        )
        story.append(Paragraph(sig_text, body_style))

        # ---- 2. Resumen de plan ----
        story.append(Paragraph("Resumen de Planes", section_style))
        uid_to_name = {
            p["uid"]: p["name"] for p in (meta.get("plans") or []) if p.get("uid")
        }
        plan_data = [["Rol", "Nombre / UID", "N fracc.", "Prescrip. (Gy)"]]
        for group in self._plan_groups:
            role = ip.role_label(group.get("role", "?")).capitalize()
            uid = str(group.get("uid", "—"))
            plan_name = uid_to_name.get(uid, "")
            if plan_name:
                uid_short = uid[:22] + "..." if len(uid) > 25 else uid
                uid_display = f"{plan_name} ({uid_short})"
            else:
                uid_display = uid[:28] + "..." if len(uid) > 31 else uid
            n = str(int(group.get("n") or 0))
            rx = group.get("prescription")
            rx_str = f"{rx:.1f}" if rx else "—"
            plan_data.append([role, uid_display, n, rx_str])
        if len(plan_data) > 1:
            t = Table(plan_data, colWidths=[55, page_w - 155, 45, 55])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#455a64")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (2, 0), (3, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]))
            story.append(t)

        # ---- 2b. Comprobaciones de los datos ----
        from xml.sax.saxutils import escape as _xml_escape
        data_warnings = self._data_warnings()
        story.append(Paragraph("Comprobaciones de los Datos", section_style))
        if data_warnings:
            story.append(Paragraph(
                "Se detectaron estos posibles problemas en los datos. La suma se "
                "realizó igualmente:", body_style,
            ))
            for text in data_warnings:
                story.append(Paragraph(
                    "• " + _xml_escape(text).replace("\n", "<br/>"), small_style,
                ))
                story.append(Spacer(1, 2))
        else:
            story.append(Paragraph(
                "Sin avisos: tipo de dosis, unidades, fracciones e identificación "
                "del paciente coherentes en todos los archivos.", body_style,
            ))

        # ---- 3. Tipo de dosis reportada ----
        mode_labels = {
            "physical": "Dosis Física (Gy)",
            "bed": "Dosis Biológica Equivalente (BED)",
            "eqd2": "Dosis Equivalente en 2 Gy (EQD2)",
        }
        mode_text = mode_labels.get(self._bio_mode, self._bio_mode)
        story.append(Paragraph("Tipo de Dosis Reportada", section_style))
        story.append(Paragraph(f"<b>Modo activo:</b> {mode_text}", body_style))
        story.append(Paragraph(f"<b>Dosis evaluada:</b> {scope}", body_style))

        # ---- 4. Galería MPR ----
        story.append(Paragraph("Vistas T/C/S/", section_style))
        orient_labels = {"axial": "Axial (Transversal)", "coronal": "Coronal", "sagittal": "Sagital"}
        for orient in ("axial", "coronal", "sagittal"):
            img_bytes = mpr.get(orient)
            if img_bytes:
                img_stream = io.BytesIO(img_bytes)
                img_obj = Image(img_stream)
                iw, ih = img_obj.drawWidth, img_obj.drawHeight
                scale = min(page_w / iw, 90 * mm / ih)
                block = [
                    Paragraph(f"<b>{orient_labels[orient]}</b>", small_style),
                    Image(img_stream, width=iw * scale, height=ih * scale),
                    Spacer(1, 3 * mm),
                ]
                story.append(KeepTogether(block))

        # ---- 5. DVH ----
        if dvh_bytes:
            dvh_stream = io.BytesIO(dvh_bytes)
            dvh_obj = Image(dvh_stream)
            dw, dh = dvh_obj.drawWidth, dvh_obj.drawHeight
            scale_dvh = min(page_w / dw, 100 * mm / dh)
            dvh_block = [
                Paragraph("Histograma Dosis-Volumen (DVH)", section_style),
                Paragraph(f"<b>Dosis evaluada:</b> {scope_text}", small_style),
                Spacer(1, 2 * mm),
                Image(dvh_stream, width=dw * scale_dvh, height=dh * scale_dvh),
            ]
            story.append(KeepTogether(dvh_block))

        # ---- 6. Parámetros Radiobiológicos ----
        structure_names = list(self._structures.names) if self._structures else []
        ab_values = self._structure_panel.alpha_betas()
        bg_ab = self._structure_panel.background_ab()
        if structure_names:
            trfs = self._structure_panel.trfs_by_role()
            bg_trfs = self._structure_panel.background_trfs_by_role()
            prev_roles = [r for r in trfs if r != "primaria"]
            ab_block = [Paragraph("Parámetros Radiobiológicos", section_style)]
            header = ['Estructura', 'α/β (Gy)'] + [f'TRF ({r})' for r in prev_roles]
            ab_data = [header]
            for i, (sname, ab_val) in enumerate(zip(structure_names, ab_values)):
                row = [sname, f"{ab_val:.1f}"]
                for r in prev_roles:
                    rtrfs = trfs.get(r, [])
                    row.append(f"{rtrfs[i]:.2f}" if i < len(rtrfs) else "1.00")
                ab_data.append(row)
            bg_row = ["Tejido no contorneado (Fondo)", f"{bg_ab:.1f}"]
            for r in prev_roles:
                bg_row.append(f"{float(bg_trfs.get(r, 1.0)):.2f}")
            ab_data.append(bg_row)
            num_cols = 1 + len(prev_roles)
            data_w = 50
            ab_cols = [page_w - (num_cols * data_w)] + [data_w] * num_cols
            t_ab = Table(ab_data, colWidths=ab_cols)
            t_ab.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#455a64")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Oblique"),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#eceff1")),
            ]))
            ab_block.append(t_ab)
            story.append(KeepTogether(ab_block))

        # ---- 7. Restricciones ----
        constraints = self._constraint_panel._constraints
        results = self._constraint_panel._results
        cpanel = self._constraint_panel
        # Incertidumbre del registro: solo si se calculó con la misma dosis
        # que recoge el informe (mismo modo y suma total).
        unc_state = cpanel.uncertainty_report()
        unc_info = unc_state[0] if unc_state is not None else None
        unc_on = unc_state is not None and unc_state[1]

        def status_icon(passed, warning):
            d = Drawing(15, 15)
            if passed:
                d.add(PolyLine([3, 7, 7, 3, 13, 11],
                               strokeColor=colors.HexColor("#2e7d32"),
                               strokeWidth=2))
            elif warning:
                d.add(Line(7.5, 6, 7.5, 13,
                           strokeColor=colors.HexColor("#f57c00"),
                           strokeWidth=2))
                d.add(Circle(7.5, 3, 1.5,
                             fillColor=colors.HexColor("#f57c00")))
            else:
                d.add(Line(4, 4, 11, 11,
                           strokeColor=colors.HexColor("#c62828"),
                           strokeWidth=2))
                d.add(Line(4, 11, 11, 4,
                           strokeColor=colors.HexColor("#c62828"),
                           strokeWidth=2))
            return d

        if constraints:
            cblock = [
                Paragraph("Evaluación de Restricciones", section_style),
                Paragraph(f"<b>Dosis evaluada:</b> {scope_text}", small_style),
                Spacer(1, 2 * mm),
            ]
            header = ["#", "Estructura", "Vol. (cc)", "Métrica", "Límite", "Real", "Resultado"]
            if unc_on:
                radius = unc_info.get("radius", 0.0)
                header += [f"Rango ±{radius:g} mm", "Dif. peor", "Peor caso"]
            cdata = [header]
            shift_lines = []
            for idx, (name, c) in enumerate(constraints, 1):
                r = results.get(id(c))
                passed = r is not None and r.passed
                warning = r is not None and getattr(r, "warning", False)
                dvh = self._dvh_data.get(name)
                vol_str = f"{dvh.volume_cc:.1f}" if dvh and dvh.volume_cc > 0 else "—"
                if r is not None and r.unit:
                    limit_str = f"{r.limit:.2f} {r.unit}"
                    tol = getattr(c, "tolerance", 0.0)
                    if tol:
                        limit_str += f" (+{tol:g} {r.unit})"
                    actual_str = f"{r.actual:.2f} {r.unit}"
                else:
                    limit_str = "—"
                    actual_str = r.formatted() if r else "—"
                metric = c.description.split(c.op_symbol)[0].strip()
                row = [str(idx), name, vol_str, metric, limit_str, actual_str,
                       status_icon(passed, warning)]
                if unc_on:
                    unc = cpanel.uncertainty_for(c)
                    if unc is not None and "error" not in unc:
                        worst = unc["worst"]
                        low, high, _, _, _ = cpanel.uncertainty_range(unc)
                        row += [
                            f"{low:.2f} – {high:.2f} {worst.unit}",
                            f"{unc['delta']:+.2f} {worst.unit}",
                            status_icon(worst.passed, worst.warning),
                        ]
                        shift_lines.append(
                            f"#{idx} {name} {metric}: {cpanel.format_shifts(unc['shifts'])}"
                        )
                    else:
                        row += ["—", "—", "—"]
                cdata.append(row)
            if unc_on:
                fixed = [16, 64, 36, 50, 64, 46, 40, 82, 44]
                cw = fixed + [page_w - sum(fixed)]
            else:
                cw = [20, 75, 45, 60, 90, 60, page_w - 350]
            t2 = Table(cdata, colWidths=cw)
            style_cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#455a64")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (2, -1), "CENTER"),
                ("ALIGN", (6, 0), (6, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]
            if unc_on:
                style_cmds += [
                    ("ALIGN", (7, 0), (9, -1), "CENTER"),
                    ("BACKGROUND", (7, 0), (9, 0), colors.HexColor("#37474f")),
                ]
            t2.setStyle(TableStyle(style_cmds))
            cblock.append(t2)
            story.append(KeepTogether(cblock))

            # Nota de método de la incertidumbre del registro rígido.
            if unc_on:
                mode_txt = cpanel.mode_label(unc_info.get("mode"))
                story.append(Spacer(1, 4))
                story.append(Paragraph(
                    "<b>Incertidumbre del registro rígido.</b> Se ha supuesto un "
                    f"error de traslación de hasta {radius:g} mm en el registro "
                    "(matriz del SRO) de cada CT previo. La dosis primaria y las "
                    "estructuras no se desplazan; la dosis de cada plan previo se "
                    "desplaza dentro de esa esfera y, para cada restricción, se "
                    "buscan la posición más desfavorable y la más favorable "
                    f"(dosis {mode_txt}, suma total). <i>Rango</i>: intervalo de "
                    "valores obtenido. <i>Dif. peor</i>: diferencia del caso más "
                    "desfavorable respecto al valor real. <i>Peor caso</i>: "
                    "cumplimiento de la restricción en ese caso.",
                    small_style,
                ))
                if shift_lines:
                    story.append(Paragraph(
                        "Desplazamiento más desfavorable de la dosis previa "
                        "(coordenadas DICOM del paciente; x: + izquierda, "
                        "y: + posterior, z: + craneal):<br/>"
                        + "<br/>".join(shift_lines),
                        small_style,
                    ))
            elif unc_state is not None:
                story.append(Spacer(1, 4))
                story.append(Paragraph(
                    "<b>Incertidumbre del registro rígido:</b> se calculó en "
                    f"dosis {cpanel.mode_label(unc_info.get('mode'))} (suma total) "
                    "y no corresponde a la dosis de este informe, por lo que no "
                    "se incluye.",
                    small_style,
                ))
            elif self._prev_vols and not self._chk_single_ct.isChecked():
                story.append(Spacer(1, 4))
                story.append(Paragraph(
                    "<b>Incertidumbre del registro rígido:</b> no calculada.",
                    small_style,
                ))

        # ---- Generar ----
        try:
            doc.build(story)
            self.statusBar().showMessage(f"Informe QA guardado: {path}")
            QMessageBox.information(
                self, "Informe QA",
                f"Informe generado correctamente:\n{path}"
            )
        except Exception as exc:
            self.statusBar().showMessage("Error al generar el informe PDF.")
            QMessageBox.critical(self, "Error al exportar PDF", str(exc))

    def _export_dvh_txt(self):
        """Exporta las curvas DVH a un archivo de texto plano (.txt)."""
        if not self._dvh_data:
            QMessageBox.warning(
                self, "Sin datos DVH",
                "No hay datos DVH disponibles. Carga dosis y estructuras primero."
            )
            return
        if not self._require_current_dose("Exportar DVH", "exportar el DVH"):
            return
        # El nombre del plan dice qué dosis es: modo y suma total o plan suelto.
        mode = self._mode_name()
        scope, _, _ = self._dose_scope()
        plan_text = f"{scope} - {'dosis ' if self._bio_mode == 'physical' else ''}{mode}"

        default_name = f"DVH_{self._dose_file_tag()}_{mode.replace('í', 'i')}.txt"
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar DVH a TXT", default_name, "Texto (*.txt)"
        )
        if not path:
            return

        meta = self._patient_metadata or {}
        patient_id = meta.get("patient_id", "—")
        spacing = self._prim.image.GetSpacing() if self._prim is not None else (1.0, 1.0, 1.0)
        res_cm = spacing[0] / 10.0

        # Ancho del intervalo a partir de la primera estructura con datos.
        first_dvh = next(iter(self._dvh_data.values()))
        x_cgy = np.asarray(first_dvh.x, dtype=np.float32) * 100.0
        ancho = float(x_cgy[1] - x_cgy[0]) if len(x_cgy) > 1 else 1.0

        def _f(val):
            """Formatea un float a cGy con coma como separador decimal."""
            return f"{val:.2f}".replace(".", ",")

        lines = []
        lines.append(
            f"ID del paciente: {patient_id}"
            f" | Nombre del plan: {plan_text}"
            f" | Resolución: {_f(res_cm)}(cm)"
            f" | Ancho del intervalo: {_f(ancho)}(cGy)"
            f" | Unidades de dosis: cGy"
            f" | Unidades de volumen: %"
        )
        lines.append("español (España) Formato en uso")
        lines.append("")
        lines.append(
            f"Nombre de estructura"
            f"{'':>43s}Dosis"
            f"{'':>12s}Volumen"
        )

        for name, dvh in self._dvh_data.items():
            x = np.asarray(dvh.x, dtype=np.float32)
            y = np.asarray(dvh.y, dtype=np.float32)
            x_cgy = x * 100.0
            for dose_val, vol_val in zip(x_cgy, y):
                lines.append(
                    f"{name:<25s}    {_f(dose_val):>10s}    {_f(vol_val):>10s}"
                )

        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            self.statusBar().showMessage(f"DVH exportado: {path}")
            QMessageBox.information(
                self, "Exportar DVH",
                f"DVH exportado correctamente:\n{path}"
            )
        except Exception as exc:
            self.statusBar().showMessage("Error al exportar DVH.")
            QMessageBox.critical(self, "Error al exportar DVH", str(exc))

    def closeEvent(self, event):
        """Detiene el hilo de cálculo antes de cerrar la ventana."""
        self._bio_thread.requestInterruption()
        self._bio_thread.quit()
        if not self._bio_thread.wait(8000):
            self._bio_thread.terminate()
            self._bio_thread.wait(2000)
        self._unc_thread.requestInterruption()
        self._unc_thread.quit()
        if not self._unc_thread.wait(8000):
            self._unc_thread.terminate()
            self._unc_thread.wait(2000)
        super().closeEvent(event)
