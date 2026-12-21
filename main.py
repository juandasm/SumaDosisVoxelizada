# -*- coding: utf-8 -*-
"""
main.py — Punto de entrada de la aplicación de registro rígido de TC.

Arranca la ventana principal (gui.MainWindow). No hay entrada por terminal:
todo se configura desde la interfaz gráfica.

Ejecución:
    python main.py
"""

import sys

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QApplication

from gui import MainWindow


def main():
    """Crea la aplicación Qt, muestra la ventana principal y lanza el bucle."""
    QLocale.setDefault(QLocale.c())
    app = QApplication(sys.argv)
    app.setApplicationName("Registro rígido de TC")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
